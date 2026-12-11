"""Dynamic cache-hit context optimizer.

The optimizer treats byte/token-exact prefix preservation as a first-order cost
model. It never assumes that a globally cleaner ordering is worth paying for an
immediate cache rebuild: every candidate is scored by immediate miss plus expected
future misses over a finite edit horizon.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from typing import Iterable, Mapping, Sequence

from .models import CandidateEvaluation, DeltaEntry, FileRecord, OptimizationDecision, StrategyName
from .tokenizer import CACHE_BLOCK_SIZE, DEFAULT_SOFT_BUDGET, MAX_CONTEXT_TOKENS, align_down, count_tokens

DEFAULT_HORIZON = 8
DEFAULT_MAX_DELTA_RATIO = 0.15
DEFAULT_MAX_DELTA_COUNT = 12
EPSILON = 1e-6


@dataclass(slots=True, frozen=True)
class FileSlot:
    """One positioned context payload segment used by cache calculations."""

    path: str
    code_sha256: str
    tokens: int
    volatility: float = 0.0
    content: str = ""
    language: str = ""

    def with_content(self, content: str) -> "FileSlot":
        return replace(self, content=content)


@dataclass(slots=True, frozen=True)
class PrefixPreservation:
    preserved_tokens: int
    immediate_miss_tokens: int
    matching_file_count: int
    prefix_token_sum: int

    def __iter__(self):
        # Convenient tuple unpacking: ``preserved, miss = calculation``.
        yield self.preserved_tokens
        yield self.immediate_miss_tokens


def slot_key(slot: FileSlot) -> tuple[str, str]:
    return slot.path, slot.code_sha256


def slot_from_content(
    path: str,
    content: str,
    *,
    language: str = "",
    volatility: float = 0.0,
    include_header: bool = True,
) -> FileSlot:
    """Create a slot whose token count matches the deterministic payload segment."""

    header = file_header(path, language) if include_header else ""
    rendered = header + ensure_trailing_newline(content)
    return FileSlot(
        path=path,
        code_sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
        tokens=count_tokens(rendered),
        volatility=volatility,
        content=content,
        language=language,
    )


def slot_from_record(record: FileRecord, content: str = "") -> FileSlot:
    if content:
        tokens = count_tokens(file_header(record.path, record.language) + ensure_trailing_newline(content))
    else:
        # Without the blob we cannot account for cross-boundary BPE merges, but
        # header tokens plus the stored stripped-content count is the exact
        # additive model used by the optimizer and a close deterministic estimate.
        tokens = count_tokens(file_header(record.path, record.language)) + record.stripped_tokens
    return FileSlot(
        path=record.path,
        code_sha256=record.code_sha256,
        tokens=tokens,
        volatility=record.volatility_score,
        content=content,
        language=record.language,
    )


def coerce_slots(files: Mapping[str, FileSlot | FileRecord] | Iterable[FileSlot]) -> dict[str, FileSlot]:
    """Accept either a path mapping or iterable and return slots keyed by path."""

    values = files.values() if isinstance(files, Mapping) else files
    result: dict[str, FileSlot] = {}
    for value in values:
        slot = value if isinstance(value, FileSlot) else slot_from_record(value)
        result[slot.path] = slot
    return result


def ideal_static_order(files: Mapping[str, FileSlot] | Iterable[FileSlot]) -> list[str]:
    """Cold-to-hot ideal order: ascending volatility, then stable path tie-break."""

    slots = coerce_slots(files)
    return sorted(slots, key=lambda path: (slots[path].volatility, path))


def order_slots(files: Mapping[str, FileSlot] | Iterable[FileSlot], ordered_paths: Sequence[str]) -> list[FileSlot]:
    slots = coerce_slots(files)
    return [slots[path] for path in ordered_paths if path in slots]


def calculate_prefix_preservation(
    old_layout: Sequence[FileSlot],
    new_layout: Sequence[FileSlot],
    *,
    block_size: int = CACHE_BLOCK_SIZE,
) -> PrefixPreservation:
    """Exact 64-token block preservation between two ordered layouts.

    Files only contribute to the surviving prefix while both their position/path
    and content digest are identical. The final partial 64-token block is never
    counted as cached.
    """

    prefix_sum = 0
    matching = 0
    for old, new in zip(old_layout, new_layout):
        if old.path != new.path or old.code_sha256 != new.code_sha256:
            break
        prefix_sum += max(0, old.tokens)
        matching += 1
    preserved = align_down(prefix_sum, block_size)
    total_new = sum(max(0, slot.tokens) for slot in new_layout)
    return PrefixPreservation(
        preserved_tokens=min(preserved, total_new),
        immediate_miss_tokens=max(0, total_new - min(preserved, total_new)),
        matching_file_count=matching,
        prefix_token_sum=prefix_sum,
    )


def expected_future_miss_per_edit(
    layout: Sequence[FileSlot],
    *,
    block_size: int = CACHE_BLOCK_SIZE,
    epsilon: float = EPSILON,
) -> float:
    """Probability-weighted tail miss for one future edit in ``layout``."""

    if not layout:
        return 0.0
    total = sum(max(0, slot.tokens) for slot in layout)
    weights = [max(0.0, slot.volatility) + epsilon for slot in layout]
    weight_total = sum(weights)
    if weight_total <= 0:
        probabilities = [1.0 / len(layout)] * len(layout)
    else:
        probabilities = [weight / weight_total for weight in weights]
    expected = 0.0
    prefix_before = 0
    for slot, probability in zip(layout, probabilities):
        cached_before = align_down(prefix_before, block_size)
        expected += probability * max(0, total - cached_before)
        prefix_before += max(0, slot.tokens)
    return expected


def total_layout_tokens(layout: Sequence[FileSlot]) -> int:
    return sum(max(0, slot.tokens) for slot in layout)


def file_header(path: str, language: str = "") -> str:
    lang = language or "text"
    return f"=== FILE: {path} [{lang}] ===\n"


def ensure_trailing_newline(text: str) -> str:
    return text if not text or text.endswith("\n") else text + "\n"


def delta_entry_for_slot(slot: FileSlot, action: str, sequence: int) -> DeltaEntry:
    if action == "deleted":
        tokens = count_tokens(f"[DELTA UPDATE #{sequence}] {slot.path} DELETED — superseded; ignore prior version above.\n")
    else:
        # Include deterministic delta/file headers in addition to the file payload;
        # these bytes are real prompt tokens and therefore count toward bloat caps.
        # slot.tokens already represents the full deterministic file block
        # (including its ``=== FILE`` header), so only the delta prelude is added.
        header = f"[DELTA UPDATE #{sequence}] {slot.path} {action.upper()} — supersedes prior version above.\n"
        tokens = count_tokens(header) + max(0, slot.tokens)
    return DeltaEntry(
        path=slot.path,
        action=action,  # type: ignore[arg-type]
        sequence=sequence,
        code_sha256=slot.code_sha256 if action != "deleted" else None,
        language=slot.language or None,
        tokens=tokens,
        content=slot.content if action != "deleted" else None,
    )


def _candidate(
    strategy: StrategyName,
    preserved: int,
    total: int,
    future: float,
    horizon: int,
    *,
    eligible: bool = True,
    reason: str = "",
) -> CandidateEvaluation:
    immediate = max(0, total - preserved)
    hit_rate = preserved / total if total > 0 else 0.0
    return CandidateEvaluation(
        strategy=strategy,
        immediate_miss_tokens=immediate,
        future_miss_per_edit=future,
        total_miss_cost=immediate + horizon * future,
        preserved_tokens=preserved,
        total_tokens=total,
        predicted_cache_hit_rate=max(0.0, min(1.0, hit_rate)),
        eligible=eligible,
        reason=reason,
    )


def evaluate_candidates(
    old_layout: Sequence[FileSlot],
    desired_files: Mapping[str, FileSlot] | Iterable[FileSlot],
    *,
    previous_delta_entries: Sequence[DeltaEntry] | None = None,
    horizon: int = DEFAULT_HORIZON,
    max_delta_ratio: float = DEFAULT_MAX_DELTA_RATIO,
    max_delta_count: int = DEFAULT_MAX_DELTA_COUNT,
    block_size: int = CACHE_BLOCK_SIZE,
) -> tuple[list[CandidateEvaluation], dict[str, list[FileSlot]], dict[str, list[DeltaEntry]]]:
    """Evaluate NO_CHANGE, KEEP_ORDER, APPEND_DELTA, and REORDER.

    ``old_layout`` is the byte-exact context previously sent (including frozen base
    files). ``desired_files`` is the current working-tree state. The returned layout
    and delta-entry mappings correspond by strategy name and are used to construct
    the actual payload after selection.
    """

    desired = coerce_slots(desired_files)
    old_order = [slot.path for slot in old_layout]
    old_by_path = {slot.path: slot for slot in old_layout}
    added = sorted(path for path in desired if path not in old_by_path)
    deleted = sorted(path for path in old_by_path if path not in desired)
    modified = sorted(
        path for path in desired
        if path in old_by_path and desired[path].code_sha256 != old_by_path[path].code_sha256
    )
    changed = bool(added or modified or deleted)

    # KEEP_ORDER preserves positions, updates content in-place, drops deletions,
    # and appends additions cold-to-hot at the tail.
    existing_order = [path for path in old_order if path in desired]
    additions_ordered = sorted(added, key=lambda path: (desired[path].volatility, path))
    keep_order = existing_order + additions_ordered
    keep_layout = [desired[path] for path in keep_order]

    ideal_order = ideal_static_order(desired)
    reorder_layout = [desired[path] for path in ideal_order]

    old_base_layout = list(old_layout)
    previous_deltas = list(previous_delta_entries or [])
    sequence_start = max((entry.sequence for entry in previous_deltas), default=0) + 1
    new_delta_entries: list[DeltaEntry] = []
    sequence = sequence_start
    for path in sorted(deleted):
        shell = FileSlot(path=path, code_sha256="", tokens=0, language=old_by_path[path].language)
        new_delta_entries.append(delta_entry_for_slot(shell, "deleted", sequence))
        sequence += 1
    for path in sorted(modified + added, key=lambda p: (desired[p].volatility, p)):
        new_delta_entries.append(delta_entry_for_slot(desired[path], "added" if path in added else "modified", sequence))
        sequence += 1
    append_entries = previous_deltas + new_delta_entries
    delta_tokens = sum(entry.tokens for entry in append_entries)
    base_tokens = total_layout_tokens(old_base_layout)
    delta_ratio = delta_tokens / base_tokens if base_tokens else (1.0 if delta_tokens else 0.0)
    append_eligible = changed and delta_ratio <= max_delta_ratio and len(append_entries) <= max_delta_count
    if not changed:
        append_reason = "no changed files"
    elif len(append_entries) > max_delta_count:
        append_reason = f"delta count {len(append_entries)} exceeds cap {max_delta_count}; compaction required"
    elif delta_ratio > max_delta_ratio:
        append_reason = f"delta ratio {delta_ratio:.3f} exceeds cap {max_delta_ratio:.3f}; compaction required"
    else:
        append_reason = "frozen base remains byte-exact; compact superseding changes append at tail"

    candidates: list[CandidateEvaluation] = []
    layouts: dict[str, list[FileSlot]] = {}
    deltas: dict[str, list[DeltaEntry]] = {"NO_CHANGE": previous_deltas, "KEEP_ORDER": [], "APPEND_DELTA": append_entries, "REORDER": []}

    if not changed:
        total = base_tokens + delta_tokens
        candidates.append(
            _candidate(
                "NO_CHANGE",
                align_down(total, block_size),
                total,
                0.0,
                horizon,
                reason="working tree unchanged; exact prior context and session can be reused",
            )
        )
        layouts["NO_CHANGE"] = old_base_layout
    else:
        candidates.append(
            _candidate(
                "NO_CHANGE",
                0,
                base_tokens + delta_tokens,
                0.0,
                horizon,
                eligible=False,
                reason="working tree changed; exact reuse is not valid",
            )
        )
        layouts["NO_CHANGE"] = old_base_layout

    keep_preservation = calculate_prefix_preservation(old_base_layout, keep_layout, block_size=block_size)
    candidates.append(
        _candidate(
            "KEEP_ORDER",
            keep_preservation.preserved_tokens,
            total_layout_tokens(keep_layout),
            expected_future_miss_per_edit(keep_layout, block_size=block_size),
            horizon,
            reason="update changed files in-place and append additions at tail",
        )
    )
    layouts["KEEP_ORDER"] = keep_layout

    # APPEND_DELTA preserves every token of the frozen base. Delta entries are the
    # only immediate cache miss. Future edits affect only the tail, so the expected
    # miss is the probability-weighted size of an appended file update rather than
    # a positional invalidation through stable base files.
    append_total = base_tokens + delta_tokens
    previous_delta_tokens = sum(entry.tokens for entry in previous_deltas)
    # Previously emitted delta blocks are themselves byte-stable prefix content;
    # only newly appended entries miss immediately. Block alignment is computed
    # over the concatenated base+old-delta byte stream.
    append_preserved = align_down(base_tokens + previous_delta_tokens, block_size)
    if append_entries:
        weights = []
        for entry in append_entries:
            slot = desired.get(entry.path)
            weights.append((slot.volatility if slot else 0.0) + EPSILON)
        weight_sum = sum(weights)
        append_future = sum((weight / weight_sum) * max(1, entry.tokens) for entry, weight in zip(append_entries, weights))
    else:
        append_future = 0.0
    candidates.append(
        _candidate(
            "APPEND_DELTA",
            append_preserved if append_eligible else 0,
            append_total,
            append_future,
            horizon,
            eligible=append_eligible,
            reason=append_reason,
        )
    )
    layouts["APPEND_DELTA"] = old_base_layout

    reorder_preservation = calculate_prefix_preservation(old_base_layout, reorder_layout, block_size=block_size)
    candidates.append(
        _candidate(
            "REORDER",
            reorder_preservation.preserved_tokens,
            total_layout_tokens(reorder_layout),
            expected_future_miss_per_edit(reorder_layout, block_size=block_size),
            horizon,
            reason="compact deltas and apply ideal cold-to-hot volatility ordering",
        )
    )
    layouts["REORDER"] = reorder_layout
    return candidates, layouts, deltas


def optimize_layout(
    old_layout: Sequence[FileSlot],
    desired_files: Mapping[str, FileSlot] | Iterable[FileSlot],
    *,
    previous_delta_entries: Sequence[DeltaEntry] | None = None,
    horizon: int = DEFAULT_HORIZON,
    max_delta_ratio: float = DEFAULT_MAX_DELTA_RATIO,
    max_delta_count: int = DEFAULT_MAX_DELTA_COUNT,
    forced_strategy: StrategyName | str | None = None,
    block_size: int = CACHE_BLOCK_SIZE,
) -> OptimizationDecision:
    """Choose the lowest-cost cache strategy with an explicit anti-reorder guarantee."""

    candidates, layouts, deltas = evaluate_candidates(
        old_layout,
        desired_files,
        previous_delta_entries=previous_delta_entries,
        horizon=horizon,
        max_delta_ratio=max_delta_ratio,
        max_delta_count=max_delta_count,
        block_size=block_size,
    )
    preference: dict[str, int] = {"NO_CHANGE": 0, "APPEND_DELTA": 1, "KEEP_ORDER": 2, "REORDER": 3}
    eligible = [candidate for candidate in candidates if candidate.eligible]
    if not eligible:
        # Defensive fallback: KEEP_ORDER is always constructible.
        eligible = [candidate for candidate in candidates if candidate.strategy == "KEEP_ORDER"]

    if forced_strategy:
        normalized = str(forced_strategy).upper()
        selected = next((candidate for candidate in candidates if candidate.strategy == normalized), None)
        if selected is None or not selected.eligible:
            allowed = ", ".join(candidate.strategy for candidate in eligible)
            raise ValueError(f"requested strategy {forced_strategy!r} is not eligible; eligible: {allowed}")
    else:
        selected = min(eligible, key=lambda candidate: (candidate.total_miss_cost, preference[candidate.strategy]))

    # Core guarantee made explicit even if future scoring changes: never choose a
    # reorder whose total predicted miss is worse than compaction-free candidates.
    reorder = next(candidate for candidate in candidates if candidate.strategy == "REORDER")
    if selected.strategy == "REORDER" and not forced_strategy:
        better = [
            candidate for candidate in eligible
            if candidate.strategy in {"KEEP_ORDER", "APPEND_DELTA"} and candidate.total_miss_cost < reorder.total_miss_cost
        ]
        if better:
            selected = min(better, key=lambda candidate: (candidate.total_miss_cost, preference[candidate.strategy]))

    chosen_layout = layouts[selected.strategy]
    chosen_deltas = deltas[selected.strategy]
    if selected.strategy == "NO_CHANGE":
        reason = selected.reason
    else:
        alternative_summary = "; ".join(
            f"{candidate.strategy}={candidate.total_miss_cost:.0f} miss-tokens"
            for candidate in candidates
        )
        reason = f"{selected.reason}. Candidate costs: {alternative_summary}"
    if forced_strategy:
        override_note = f"[FORCED_STRATEGY_OVERRIDE {selected.strategy}] manual strategy selection bypassed automatic cost-benefit selection"
        if selected.strategy == "REORDER":
            override_note += ", including the anti-reorder cache-preservation guard"
        reason = f"{override_note}. {reason}"
    return OptimizationDecision(
        strategy=selected.strategy,
        candidates=candidates,
        predicted_cache_hit_rate=selected.predicted_cache_hit_rate,
        immediate_miss_tokens=selected.immediate_miss_tokens,
        future_miss_per_edit=selected.future_miss_per_edit,
        total_miss_cost=selected.total_miss_cost,
        reason=reason,
        horizon=horizon,
        ordered_paths=[slot.path for slot in chosen_layout],
        delta_entries=chosen_deltas,
    )


# Intuitive aliases.
choose_strategy = optimize_layout
optimize_context_layout = optimize_layout


class ContextBudgetExceeded(ValueError):
    """Raised when even a minimally useful context cannot fit the budget."""


def render_file_block(slot: FileSlot) -> str:
    return file_header(slot.path, slot.language) + ensure_trailing_newline(slot.content)


def render_delta_block(entry: DeltaEntry) -> str:
    if entry.action == "deleted":
        return f"[DELTA UPDATE #{entry.sequence}] {entry.path} DELETED — superseded; ignore prior version above.\n"
    language = entry.language or "text"
    content = entry.content or ""
    return (
        f"[DELTA UPDATE #{entry.sequence}] {entry.path} {entry.action.upper()} — supersedes prior version above.\n"
        f"=== FILE: {entry.path} [{language}] ===\n"
        f"{ensure_trailing_newline(content)}"
    )


def build_context_payload(
    files: Mapping[str, FileSlot | FileRecord] | Iterable[FileSlot],
    ordered_paths: Sequence[str],
    *,
    delta_entries: Sequence[DeltaEntry] | None = None,
    max_tokens: int = DEFAULT_SOFT_BUDGET,
    include_file_content: bool = True,
) -> str:
    """Build the deterministic context payload within the soft token budget.

    Files are emitted cold-to-hot in the selected order. If the repository exceeds
    the budget, hot tail files are omitted first because omitting them preserves the
    longest stable prefix. A deterministic omission notice is appended at the tail,
    where it cannot invalidate cached stable content.
    """

    slots = coerce_slots(files)
    file_pieces: list[tuple[str, str, int]] = []
    delta_pieces: list[tuple[str, str, int]] = []
    omitted: list[str] = []
    used = 0

    for index, path in enumerate(ordered_paths):
        if path not in slots:
            continue
        slot = slots[path]
        rendered = render_file_block(slot) if include_file_content else file_header(slot.path, slot.language)
        cost = count_tokens(rendered)
        if used + cost > max_tokens:
            # Context is prefix-ordered. Skipping a too-large middle file but
            # retaining a later smaller file would still move that later file's
            # bytes backward and invalidate the very prefix this budget logic is
            # meant to protect. Truncate strictly at the first non-fitting file.
            omitted.append(path)
            omitted.extend(candidate for candidate in ordered_paths[index + 1 :] if candidate in slots)
            break
        file_pieces.append((path, rendered, cost))
        used += cost

    if not file_pieces and ordered_paths:
        first = slots.get(ordered_paths[0])
        if first is not None:
            raise ContextBudgetExceeded(
                f"first context file {first.path!r} requires {count_tokens(render_file_block(first))} tokens, "
                f"exceeding budget {max_tokens}"
            )

    for entry in delta_entries or []:
        rendered = render_delta_block(entry)
        cost = count_tokens(rendered)
        if used + cost <= max_tokens:
            delta_pieces.append((f"delta:{entry.path}", rendered, cost))
            used += cost
        else:
            omitted.append(f"delta:{entry.path}")

    if omitted:
        # The notice itself consumes prompt tokens. If needed, drop hot tail
        # pieces until the payload can honestly disclose every omission without
        # crossing the hard budget.
        while True:
            preview_paths = list(dict.fromkeys(omitted))
            preview = ", ".join(preview_paths[:10])
            if len(preview_paths) > 10:
                preview += f", … +{len(preview_paths) - 10} more"
            notice = f"=== CONTEXT OMITTED: {len(preview_paths)} files exceeded token budget; paths: {preview} ===\n"
            notice_cost = count_tokens(notice)
            if used + notice_cost <= max_tokens:
                pieces = [rendered for _key, rendered, _cost in file_pieces]
                pieces.extend(rendered for _key, rendered, _cost in delta_pieces)
                pieces.append(notice)
                payload = "".join(pieces)
                break
            if delta_pieces:
                key, _rendered, cost = delta_pieces.pop()
                used -= cost
                omitted.append(key)
                continue
            if file_pieces:
                key, _rendered, cost = file_pieces.pop()
                used -= cost
                omitted.append(key)
                continue
            raise ContextBudgetExceeded(f"token budget {max_tokens} is too small for context omission metadata")
    else:
        pieces = [rendered for _key, rendered, _cost in file_pieces]
        pieces.extend(rendered for _key, rendered, _cost in delta_pieces)
        payload = "".join(pieces)

    if count_tokens(payload) > max_tokens or count_tokens(payload) > MAX_CONTEXT_TOKENS:
        # This should be unreachable because pieces are budgeted incrementally, but
        # keep a hard invariant rather than risking an invalid API request.
        raise ContextBudgetExceeded(f"rendered context exceeds token budget {max_tokens}")
    return payload


def layout_hash(ordered_paths: Sequence[str], files: Mapping[str, FileSlot | FileRecord] | Iterable[FileSlot]) -> str:
    """Stable digest of context ordering and file content hashes."""

    slots = coerce_slots(files)
    digest = hashlib.sha256()
    for path in ordered_paths:
        slot = slots.get(path)
        if slot is not None:
            digest.update(path.encode("utf-8"))
            digest.update(b"\0")
            digest.update(slot.code_sha256.encode("ascii"))
            digest.update(b"\n")
    return digest.hexdigest()


# Compatibility aliases for the mathematical primitives.
compute_prefix_preservation = calculate_prefix_preservation
expected_future_miss = expected_future_miss_per_edit
