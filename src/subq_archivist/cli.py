"""Typer command line interface for subq-code-archivist."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import typer
from rich.console import Console
from rich.table import Table

from .benchmark import BM25_RAG_METHOD, FULL_CONTEXT_METHOD, run_benchmark, write_benchmark_report
from .cache_optimizer import DEFAULT_HORIZON, FileSlot, build_context_payload, file_header, ideal_static_order, layout_hash, optimize_layout, render_delta_block
from .indexer import atomic_write_json, build_or_sync_index_with_state, index_summary, load_index, materialize_file_slots, read_blob, save_index
from .metrics import aggregate_metrics, append_metric, load_metrics
from .models import QueryMetric, StrategyName
from .simulator import simulate_git_history
from .subq_client import DEFAULT_MODEL, SubQAPIError, SubQClient, SubQResponse
from .tokenizer import DEFAULT_SOFT_BUDGET, cache_hit_rate, count_tokens, savings_vs_no_cache_usd

app = typer.Typer(
    name="archivist",
    help="AST-stripped, cache-aware whole-repository context archivist for SubQ Savant 1.4.",
    no_args_is_help=True,
)
console = Console()
err_console = Console(stderr=True)


def _echo_json(data: object) -> None:
    if hasattr(data, "model_dump"):
        data = data.model_dump(mode="json")  # type: ignore[assignment,union-attr]
    typer.echo(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False))


def _sync(repo: Path, strip_docstrings: bool = False, max_tokens: int = DEFAULT_SOFT_BUDGET):
    try:
        return build_or_sync_index_with_state(repo, strip_docstrings=strip_docstrings, max_tokens=max_tokens)
    except Exception as exc:
        err_console.print(f"[red]index sync failed:[/red] {exc}")
        raise typer.Exit(2) from exc


@app.command("index")
def index_command(
    path: Path = typer.Argument(Path("."), help="Repository path to index."),
    strip_docstrings: bool = typer.Option(False, "--strip-docstrings", help="Also strip Python docstrings."),
    max_tokens: int = typer.Option(DEFAULT_SOFT_BUDGET, "--max-tokens", help="Soft context token budget."),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
) -> None:
    """Build or incrementally synchronize the source index."""

    state, diff = _sync(path.resolve(), strip_docstrings, max_tokens)
    result = {"summary": index_summary(state), "diff": diff.model_dump(mode="json")}
    if json_output:
        _echo_json(result)
        return
    console.print(f"[green]Indexed[/green] {state.repo_path}")
    console.print(
        f"files={len(state.files)} tokens={result['summary']['tokens']} "
        f"added={len(diff.added)} modified={len(diff.modified)} deleted={len(diff.deleted)} unchanged={len(diff.unchanged)}"
    )


def _question_prompt(context: str, question: str) -> str:
    # The repository payload intentionally begins at token zero. Even a short
    # fixed instruction preamble would shift every 64-token file-block boundary
    # and make the optimizer's exact prefix math less accurate. Instructions and
    # the mutable question live at the tail instead.
    return (
        context
        + "=== END REPOSITORY CONTEXT ===\n\n"
        "You are SubQ Savant acting as a precise whole-repository code archivist. "
        "Use only the AST-stripped source context above as the source of truth; "
        "when files are superseded by DELTA UPDATE blocks, trust the newest delta.\n\n"
        "=== QUESTION ===\n"
        f"{question}\n"
    )


def _continued_question_prompt(question: str) -> str:
    return (
        "Using the repository context already established in this session, answer the question.\n\n"
        "=== QUESTION ===\n"
        f"{question}\n"
    )


def _delta_question_prompt(delta_payload: str, question: str) -> str:
    return (
        "Apply these superseding repository updates to the context already established in this session, "
        "then answer the question. Trust the newest delta over earlier file contents.\n\n"
        f"{delta_payload}"
        "=== QUESTION ===\n"
        f"{question}\n"
    )


def materialize_sent_slots(state, repo: Path) -> dict[str, FileSlot]:
    """Reconstruct the exact base file contents from the last successful send.

    ``archivist index`` may run between asks and overwrite current file records.
    The session snapshot is therefore the only trustworthy representation of the
    frozen prefix previously visible to the model. Blobs are content-addressed and
    retained, so exact old contents remain available.
    """

    session = state.session
    hashes = session.base_file_hashes
    if not hashes:
        return {}
    ordered = session.base_ordered_paths or list(hashes)
    slots: dict[str, FileSlot] = {}
    for path in ordered:
        sha = hashes.get(path)
        if not sha:
            continue
        content = read_blob(repo, sha)
        if content is None:
            continue
        current = state.files.get(path)
        language = session.base_file_languages.get(path) or (current.language if current else "")
        rendered = file_header(path, language) + (content if content.endswith(chr(10)) or not content else content + chr(10))
        slots[path] = FileSlot(
            path=path,
            code_sha256=sha,
            tokens=count_tokens(rendered),
            volatility=current.volatility_score if current else 0.0,
            content=content,
            language=language,
        )
    return slots


def _strategy_forced(value: str) -> StrategyName | None:
    mapping = {"auto": None, "keep": "KEEP_ORDER", "delta": "APPEND_DELTA", "reorder": "REORDER"}
    return mapping[value.lower()]  # type: ignore[return-value]


def _is_stale_session_error(exc: BaseException) -> bool:
    """Whether a stateful Responses failure plausibly references expired state."""

    text = str(exc).lower()
    return "http 400" in text or "http 404" in text or "previous_response_id" in text or "conversation" in text


def _dry_response() -> SubQResponse:
    return SubQResponse(text="")


def _read_diff_text(root: Path, include_diff: bool, diff_file: Path | None) -> str:
    """Load a git diff from the working tree, a file, or stdin ('-') for code review."""
    parts: list[str] = []
    if include_diff:
        proc = subprocess.run(
            ["git", "-C", str(root), "diff", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        diff_out = proc.stdout.strip()
        if not diff_out:
            proc2 = subprocess.run(["git", "-C", str(root), "diff"], capture_output=True, text=True, check=False)
            diff_out = proc2.stdout.strip()
        if diff_out:
            parts.append(diff_out)
    if diff_file is not None:
        if str(diff_file) == "-":
            stdin_text = sys.stdin.read().strip()
            if stdin_text:
                parts.append(stdin_text)
        else:
            file_text = diff_file.read_text(encoding="utf-8", errors="replace").strip()
            if file_text:
                parts.append(file_text)
    return "\n\n".join(parts)


def _read_draft_text(draft_file: Path | None) -> str:
    """Load an agent's draft answer from a file path (or '-' for stdin) for full-AST gap auditing."""
    if draft_file is None:
        return ""
    if str(draft_file) == "-":
        return sys.stdin.read().strip()
    return draft_file.read_text(encoding="utf-8", errors="replace").strip()


def _format_mode_question(
    question: str,
    mode: Literal["answer", "map", "audit"],
    diff_text: str,
    draft_text: str,
) -> str:
    """Apply tight, agent-optimized formatting instructions so replies never exceed 8K tool caps."""
    if mode == "map":
        return (
            "MODE: FULL-AST SYMBOL & CALL-PATH MAP (for a coding agent that will open local files next).\n"
            "Rules: Plain text only (no markdown tables, no long prose essays, no full code blocks). "
            "HARD LIMIT: <= 450 words (< 3,500 chars) so output is never truncated.\n"
            "Output these exact 4 compact sections:\n"
            "1. FILES & SYMBOLS: bullet list of `path:SymbolName` -> 1-line role (cover EVERY relevant file across the repo).\n"
            "2. CALL PATH: concise `A -> B -> C` execution/dataflow chain.\n"
            "3. KEY CONSTANTS & DEFAULTS: exact literals, flags, fields, encoding/wire keys, counts seen in code.\n"
            "4. EDGE CASES & TRAPS: non-obvious branches, warnings/log strings, fallback paths, platform quirks, sibling callers.\n\n"
            f"Target task/question:\n{question}"
        )
    if mode == "audit":
        artifact_block = ""
        if diff_text:
            artifact_block += (
                "\n\n=== PROPOSED GIT DIFF ===\n"
                f"{diff_text}\n"
                "=== END PROPOSED GIT DIFF ==="
            )
        if draft_text:
            artifact_block += (
                "\n\n=== AGENT DRAFT ANSWER ===\n"
                f"{draft_text}\n"
                "=== END AGENT DRAFT ANSWER ==="
            )
        return (
            "MODE: FULL-AST GAP & ACCURACY AUDIT.\n"
            "Compare the agent's draft/diff below against the ENTIRE repository AST.\n"
            "Rules: Plain text only, surgical, HARD LIMIT <= 450 words (< 3,500 chars). Do NOT rewrite or summarize what is already right.\n"
            "Output ONLY:\n"
            "- MISSING: concrete facts, branches, warning/error strings, wire/encoding details, callers, defaults, or edge cases in the AST that the draft/diff omitted (each with exact `path:symbol`).\n"
            "- INCORRECT: any wrong constant, symbol, default, or control-flow claim contradicted by the AST (with exact `path:symbol`).\n"
            "- If nothing is missing or wrong, reply `PASS` + 1 sentence.\n\n"
            f"Original question/task:\n{question}{artifact_block}"
        )
    if diff_text:
        return (
            f"{question}\n\n"
            "Review instructions: Be concise and surgical (under 350 words, plain text, no markdown tables). "
            "Report ONLY concrete bugs, edge cases, regressions, or missed call sites with exact `path:symbol` citations. "
            "If the diff is sound, reply `PASS` plus a 2-sentence confirmation.\n\n"
            "=== PROPOSED GIT DIFF FOR CODE REVIEW ===\n"
            f"{diff_text}\n"
            "=== END PROPOSED GIT DIFF ==="
        )
    return question


@app.command("warm")
def warm_command(
    path: Path = typer.Argument(Path("."), help="Repository path to keep warm."),
    model: str = typer.Option(DEFAULT_MODEL, "--model", help="SubQ model."),
    force: bool = typer.Option(False, "--force", help="Force a fresh cold base warm even if a session exists."),
    strip_docstrings: bool = typer.Option(False, "--strip-docstrings", help="Also strip Python docstrings."),
    max_tokens: int = typer.Option(DEFAULT_SOFT_BUDGET, "--max-tokens", help="Soft context token budget."),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
) -> None:
    """Sync the index and warm/keepalive the pinned SubQ KV prefix session."""
    root = path.resolve()
    previous_state = load_index(root)
    state, diff = _sync(root, strip_docstrings, max_tokens)
    new_slots = materialize_file_slots(state, root)
    base_rid = None if force else (
        (previous_state.session.base_response_id or previous_state.session.last_response_id)
        if previous_state and previous_state.session.endpoint == "responses" and not diff.changed
        else None
    )
    with SubQClient(model=model) as client:
        if base_rid:
            try:
                response = client.create_response(
                    "Keepalive: reply READY.",
                    effort="low",
                    use_session=True,
                    previous_response_id=base_rid,
                )
                hit_pct = cache_hit_rate(response.input_tokens or response.prompt_tokens, response.cached_tokens) * 100.0
                if hit_pct >= 50.0:
                    state.session.last_warm_at = datetime.now(timezone.utc).isoformat()
                    save_index(state, root)
                    out = {
                        "action": "keepalive",
                        "base_response_id": base_rid,
                        "prompt_tokens": response.input_tokens,
                        "cached_tokens": response.cached_tokens,
                        "cache_hit_pct": hit_pct,
                        "latency_ms": response.latency_ms,
                        "cost_usd": response.cost_usd,
                    }
                    if json_output:
                        _echo_json(out)
                    else:
                        sys.stdout.write(f"READY keepalive base={base_rid} hit={hit_pct:.2f}% lat={response.latency_ms:.0f}ms\n")
                    return
            except SubQAPIError:
                pass
        order = ideal_static_order(new_slots)
        context = build_context_payload(new_slots, order, max_tokens=max_tokens)
        prompt = _question_prompt(context, "Confirm repository index is loaded. Reply READY.")
        response = client.create_response(prompt, effort="low", use_session=False)
        state.session.endpoint = "responses"
        state.session.last_response_id = response.response_id
        state.session.base_response_id = response.response_id
        state.session.conversation_id = response.conversation_id
        state.session.last_warm_at = datetime.now(timezone.utc).isoformat()
        state.session.turn_count = max(1, state.session.turn_count + 1)
        state.session.base_sent_hash = layout_hash(order, new_slots)
        state.session.base_ordered_paths = list(order)
        state.session.base_file_hashes = {p: new_slots[p].code_sha256 for p in order if p in new_slots}
        state.session.base_file_languages = {p: new_slots[p].language for p in order if p in new_slots}
        state.ordered_paths = list(order)
        state.delta_queue = []
        save_index(state, root)
        hit_pct = cache_hit_rate(response.input_tokens or response.prompt_tokens, response.cached_tokens) * 100.0
        out = {
            "action": "cold_warm",
            "base_response_id": response.response_id,
            "prompt_tokens": response.input_tokens,
            "cached_tokens": response.cached_tokens,
            "cache_hit_pct": hit_pct,
            "latency_ms": response.latency_ms,
            "cost_usd": response.cost_usd,
        }
        if json_output:
            _echo_json(out)
        else:
            sys.stdout.write(f"READY cold_warm base={response.response_id} tokens={response.input_tokens} lat={response.latency_ms:.0f}ms\n")


@app.command("ask")
def ask_command(
    question: str = typer.Argument(..., help="Question to ask about the repository."),
    repo: Path = typer.Option(Path("."), "--repo", help="Repository path."),
    endpoint: Literal["responses", "chat"] = typer.Option("responses", "--endpoint", help="SubQ endpoint family."),
    effort: Literal["low", "high", "max"] = typer.Option("low", "--effort", help="Reasoning effort."),
    mode: Literal["answer", "map", "audit"] = typer.Option(
        "answer",
        "--mode",
        help="Response shape: 'map' (compact <=450w symbol/call-path map), 'audit' (gap/error check of --draft or --diff), or 'answer'.",
    ),
    strategy: Literal["auto", "keep", "delta", "reorder"] = typer.Option("auto", "--strategy", help="Context layout strategy."),
    model: str = typer.Option(DEFAULT_MODEL, "--model", help="SubQ model."),
    diff: bool = typer.Option(False, "--diff", help="Attach current `git diff` from --repo for full-AST code review."),
    diff_file: Path | None = typer.Option(None, "--diff-file", help="Attach a diff from file path (or '-' for stdin) for code review."),
    draft: Path | None = typer.Option(None, "--draft", help="Attach an agent draft answer from file path (or '-' for stdin) for --mode audit."),
    chain: bool = typer.Option(False, "--chain", help="Chain onto previous answer turn instead of forking cleanly from base_response_id."),
    raw: bool = typer.Option(False, "--raw", help="Emit plain unwrapped text (auto-enabled when stdout is piped/non-TTY)."),
    max_output_tokens: int | None = typer.Option(None, "--max-output-tokens", help="Optional output token cap (SubQ requires omitted or >=16384)."),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Sync and score context without calling the API."),
    strip_docstrings: bool = typer.Option(False, "--strip-docstrings", help="Also strip Python docstrings."),
    max_tokens: int = typer.Option(DEFAULT_SOFT_BUDGET, "--max-tokens", help="Soft context token budget."),
) -> None:
    """Synchronize the index, optimize cache layout, and ask SubQ Savant."""

    root = repo.resolve()
    diff_text = _read_diff_text(root, diff, diff_file)
    draft_text = _read_draft_text(draft)
    effective_mode: Literal["answer", "map", "audit"] = "audit" if (draft_text and mode == "answer") else mode
    effective_question = _format_mode_question(question, effective_mode, diff_text, draft_text)
    effective_max_out = max_output_tokens
    previous_state = load_index(root)
    # An index alone is not a sent model context: first-use must pay for the full
    # prompt rather than incorrectly classifying it as NO_CHANGE cache reuse.
    session_was_sent = bool(
        previous_state
        and (previous_state.session.turn_count > 0 or previous_state.session.last_response_id or previous_state.session.base_sent_hash)
    )
    old_slots = materialize_sent_slots(previous_state, root) if previous_state and session_was_sent else {}
    old_order = (
        previous_state.session.base_ordered_paths
        if previous_state and previous_state.session.base_ordered_paths
        else (previous_state.ordered_paths if previous_state else [])
    )
    old_layout = [old_slots[path] for path in old_order if path in old_slots]
    previous_deltas = previous_state.delta_queue if previous_state and session_was_sent else []

    state, diff = _sync(root, strip_docstrings, max_tokens)
    new_slots = materialize_file_slots(state, root)
    try:
        decision = optimize_layout(
            old_layout,
            new_slots,
            previous_delta_entries=previous_deltas,
            horizon=DEFAULT_HORIZON,
            forced_strategy=_strategy_forced(strategy),
        )
        # On stateful Responses API sessions, KEEP_ORDER breaks previous_response_id
        # and forces a full cold re-upload. When auto-selecting and APPEND_DELTA is
        # eligible (within bloat cap), prefer APPEND_DELTA to preserve the live KV session.
        if (
            strategy == "auto"
            and endpoint == "responses"
            and previous_state is not None
            and previous_state.session.endpoint == "responses"
            and previous_state.session.last_response_id
            and decision.strategy == "KEEP_ORDER"
            and any(c.strategy == "APPEND_DELTA" and c.eligible for c in decision.candidates)
        ):
            decision = optimize_layout(
                old_layout,
                new_slots,
                previous_delta_entries=previous_deltas,
                horizon=DEFAULT_HORIZON,
                forced_strategy="APPEND_DELTA",
            )
        if session_was_sent:
            logical_changed = (
                sum(1 for path in new_slots if path not in old_slots)
                + sum(1 for path in old_slots if path not in new_slots)
                + sum(
                    1
                    for path, slot in new_slots.items()
                    if path in old_slots and slot.code_sha256 != old_slots[path].code_sha256
                )
            )
        else:
            logical_changed = 0
        if decision.strategy in {"APPEND_DELTA", "NO_CHANGE"} and previous_state is not None:
            payload_slots = old_slots
        else:
            payload_slots = new_slots
        context = build_context_payload(
            payload_slots,
            decision.ordered_paths,
            delta_entries=decision.delta_entries,
            max_tokens=max_tokens,
        )
    except Exception as exc:
        err_console.print(f"[red]context optimization failed:[/red] {exc}")
        raise typer.Exit(2) from exc

    full_prompt = _question_prompt(context, effective_question)
    prompt = full_prompt
    can_continue_responses = bool(
        endpoint == "responses"
        and previous_state
        and previous_state.session.endpoint == "responses"
        and previous_state.session.last_response_id
    )
    if can_continue_responses:
        if decision.strategy == "NO_CHANGE":
            prompt = _continued_question_prompt(effective_question)
        elif decision.strategy == "APPEND_DELTA":
            previous_delta_count = len(previous_deltas)
            new_entries = list(decision.delta_entries[previous_delta_count:]) or list(decision.delta_entries)
            prompt = _delta_question_prompt("".join(render_delta_block(entry) for entry in new_entries), effective_question)
    response = _dry_response()
    error: str | None = None
    use_session = can_continue_responses and decision.strategy in {"NO_CHANGE", "APPEND_DELTA"}
    sent_payload_slots = payload_slots
    sent_ordered_paths = list(decision.ordered_paths)
    sent_delta_entries = list(decision.delta_entries)
    session_recovered = False
    if not dry_run:
        try:
            with SubQClient(model=model) as client:
                parent_response_id = state.session.last_response_id
                if use_session and decision.strategy == "NO_CHANGE" and not chain:
                    # Fork cleanly from the pinned base AST prefix to keep ~100% KV
                    # cache hit while preventing prior Q&A essays from bloating context.
                    parent_response_id = state.session.base_response_id or state.session.last_response_id
                if use_session and parent_response_id:
                    client.last_response_id = parent_response_id
                    client.conversation_id = state.session.conversation_id
                try:
                    if endpoint == "responses":
                        if use_session:
                            response = client.create_response(
                                prompt,
                                effort=effort,
                                use_session=True,
                                previous_response_id=parent_response_id,
                                max_output_tokens=effective_max_out,
                            )
                        else:
                            response = client.create_response(
                                prompt,
                                effort=effort,
                                use_session=False,
                                max_output_tokens=effective_max_out,
                            )
                    else:
                        chat_extra = {"max_tokens": effective_max_out} if effective_max_out is not None else None
                        response = client.create_chat_completion(
                            [{"role": "user", "content": prompt}],
                            effort=effort,
                            extra=chat_extra,
                        )
                except SubQAPIError as exc:
                    # Stateful response ids can expire or become invalid when a
                    # conversation is evicted server-side. Clear the poisoned local
                    # session immediately, then retry exactly once with a complete
                    # self-contained prompt rather than failing the user's turn.
                    if not (endpoint == "responses" and use_session and _is_stale_session_error(exc)):
                        raise
                    client.reset_session()
                    state.session.last_response_id = None
                    state.session.base_response_id = None
                    state.session.conversation_id = None
                    state.session.turn_count = 0
                    state.session.base_sent_hash = None
                    state.session.base_ordered_paths = []
                    state.session.base_file_hashes = {}
                    state.session.base_file_languages = {}
                    state.delta_queue = []
                    save_index(state, root)
                    if not json_output:
                        err_console.print("[yellow]stale SubQ session detected; retrying once with a compacted full prompt[/yellow]")
                    recovery_order = ideal_static_order(new_slots)
                    recovery_context = build_context_payload(new_slots, recovery_order, max_tokens=max_tokens)
                    recovery_prompt = _question_prompt(recovery_context, effective_question)
                    prompt = recovery_prompt
                    use_session = False
                    response = client.create_response(
                        recovery_prompt,
                        effort=effort,
                        use_session=False,
                        max_output_tokens=effective_max_out,
                    )
                    sent_payload_slots = new_slots
                    sent_ordered_paths = list(recovery_order)
                    sent_delta_entries = []
                    session_recovered = True
        except Exception as exc:
            error = str(exc)
            if not json_output:
                err_console.print(f"[red]SubQ request failed:[/red] {exc}")

    estimated_prompt_tokens = count_tokens(prompt)
    input_tokens = response.input_tokens or response.prompt_tokens
    output_tokens = response.output_tokens or response.completion_tokens
    response_incomplete = response.incomplete or response.finish_reason == "length" or response.status == "incomplete"
    hit_pct = cache_hit_rate(input_tokens, response.cached_tokens) * 100.0
    cost = response.cost_usd if input_tokens or output_tokens else 0.0
    saved = savings_vs_no_cache_usd(input_tokens, response.cached_tokens)
    metric = QueryMetric(
        repo_path=str(root),
        question=question,
        endpoint=endpoint,
        model=model,
        strategy=decision.strategy,
        changed_files=max(len(diff.added) + len(diff.modified) + len(diff.deleted), logical_changed),
        prompt_tokens=response.prompt_tokens,
        input_tokens=input_tokens,
        cached_tokens=response.cached_tokens,
        cache_hit_pct=hit_pct,
        predicted_hit_pct=decision.predicted_cache_hit_rate * 100.0,
        completion_tokens=response.completion_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=response.reasoning_tokens,
        latency_ms=response.latency_ms,
        cost_usd=cost,
        saved_usd=saved,
        response_id=response.response_id,
        conversation_id=response.conversation_id,
        incomplete=response_incomplete,
        finish_reason=response.finish_reason,
        status=response.status,
        error=error,
        extra={"dry_run": dry_run, "estimated_prompt_tokens": estimated_prompt_tokens, "session_recovered": session_recovered},
    )
    append_metric(root, metric)

    if not dry_run and error is None:
        if response.response_id:
            state.session.last_response_id = response.response_id
            # Pin base_response_id on cold base sends or APPEND_DELTA updates;
            # keep it pinned on stateless NO_CHANGE forks so answers never pile up.
            if not use_session or decision.strategy == "APPEND_DELTA" or not state.session.base_response_id:
                state.session.base_response_id = response.response_id
        elif not use_session:
            state.session.last_response_id = None
            state.session.base_response_id = None
        if response.conversation_id:
            state.session.conversation_id = response.conversation_id
        elif not use_session:
            state.session.conversation_id = None
        state.session.last_warm_at = datetime.now(timezone.utc).isoformat()
        state.session.endpoint = endpoint
        state.session.turn_count += 1
        state.session.base_sent_hash = layout_hash(sent_ordered_paths, sent_payload_slots)
        state.session.base_ordered_paths = list(sent_ordered_paths)
        state.session.base_file_hashes = {
            path: sent_payload_slots[path].code_sha256 for path in sent_ordered_paths if path in sent_payload_slots
        }
        state.session.base_file_languages = {
            path: sent_payload_slots[path].language for path in sent_ordered_paths if path in sent_payload_slots
        }
        state.ordered_paths = list(sent_ordered_paths)
        state.delta_queue = list(sent_delta_entries)
        save_index(state, root)

    result = {
        "answer": response.text,
        "strategy": decision.strategy,
        "reason": decision.reason,
        "changed_files": metric.changed_files,
        "diff": diff.model_dump(mode="json"),
        "prompt_tokens": input_tokens,
        "cached_tokens": response.cached_tokens,
        "cache_hit_pct": hit_pct,
        "predicted_hit_pct": metric.predicted_hit_pct,
        "completion_tokens": output_tokens,
        "reasoning_tokens": response.reasoning_tokens,
        "latency_ms": response.latency_ms,
        "cost_usd": cost,
        "saved_usd": saved,
        "dry_run": dry_run,
        "estimated_prompt_tokens": estimated_prompt_tokens,
        "incomplete": response_incomplete,
        "finish_reason": response.finish_reason,
        "status": response.status,
        "session_recovered": session_recovered,
        "error": error,
    }
    if response_incomplete and response.text:
        err_console.print(
            "[yellow]warning:[/yellow] SubQ response was truncated "
            f"(status={response.status or 'unknown'}, finish_reason={response.finish_reason or 'unknown'}); "
            "the visible answer may be incomplete"
        )

    if json_output:
        _echo_json(result)
    elif raw or not sys.stdout.isatty():
        # Plain unwrapped output for coding agents & pipes (prevents 80-col Rich wrapping
        # and keeps paths/symbols clean inside 8K tool stdout limits).
        if response.text:
            sys.stdout.write(response.text.rstrip() + "\n")
        elif dry_run:
            sys.stdout.write("Dry run: context prepared; no API request sent.\n")
        sys.stdout.write(
            "\ntelemetry "
            f"mode={effective_mode} strategy={decision.strategy} changed_files={metric.changed_files} "
            f"prompt_tokens={input_tokens} cached_tokens={response.cached_tokens} "
            f"cache_hit_pct={hit_pct:.2f}% predicted_hit_pct={metric.predicted_hit_pct:.2f}% "
            f"reasoning_tokens={response.reasoning_tokens} latency_ms={response.latency_ms:.1f} "
            f"cost_usd={cost:.6f} saved_usd={saved:.6f}\n"
        )
        sys.stdout.flush()
    else:
        if response.text:
            console.print(response.text, markup=False)
        elif dry_run:
            console.print("[yellow]Dry run:[/yellow] context prepared; no API request sent.")
        console.print(
            "\n[dim]telemetry[/dim] "
            f"mode={effective_mode} strategy={decision.strategy} changed_files={metric.changed_files} "
            f"prompt_tokens={input_tokens} cached_tokens={response.cached_tokens} "
            f"cache_hit_pct={hit_pct:.2f}% predicted_hit_pct={metric.predicted_hit_pct:.2f}% "
            f"reasoning_tokens={response.reasoning_tokens} latency_ms={response.latency_ms:.1f} "
            f"cost_usd={cost:.6f} saved_usd={saved:.6f}"
        )
    if error:
        raise typer.Exit(2)


@app.command("status")
def status_command(
    path: Path = typer.Argument(Path("."), help="Repository path."),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
) -> None:
    """Show persistent index status."""

    root = path.resolve()
    state = load_index(root)
    if state is None:
        if json_output:
            _echo_json({"indexed": False, "repo_path": str(root)})
        else:
            console.print(f"[yellow]No index found for[/yellow] {root}")
        raise typer.Exit(1)
    summary = {"indexed": True, **index_summary(state)}
    if json_output:
        _echo_json(summary)
        return
    console.print(f"[green]Index[/green] {summary['repo_path']}")
    console.print(
        f"files={summary['files']} tokens={summary['tokens']} raw_tokens={summary['raw_tokens']} "
        f"symbols={summary['symbols']} languages={', '.join(summary['languages'])}"
    )


@app.command("metrics")
def metrics_command(
    path: Path = typer.Argument(Path("."), help="Repository path."),
    limit: int = typer.Option(20, "--limit", help="Number of newest records to inspect."),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
) -> None:
    """Show aggregate cache-hit and cost telemetry."""

    root = path.resolve()
    all_records = load_metrics(root)
    records = all_records[-limit:] if limit > 0 else ([] if limit == 0 else all_records)
    aggregate = aggregate_metrics(all_records)
    output = {"aggregate": aggregate, "records": [record.model_dump(mode="json") for record in records]}
    if json_output:
        _echo_json(output)
        return
    console.print(
        f"queries={aggregate['total_queries']} weighted_cache_hit={aggregate['weighted_cache_hit_pct']:.2f}% "
        f"cached_tokens={aggregate['total_cached_tokens']} cost_usd={aggregate['total_cost_usd']:.6f} "
        f"saved_usd={aggregate['total_saved_usd']:.6f}"
    )
    if records:
        table = Table(title="Recent queries")
        for column in ("time", "strategy", "hit %", "cached", "cost"):
            table.add_column(column)
        for row in records:
            table.add_row(row.timestamp[:19], str(row.strategy), f"{row.cache_hit_pct:.1f}", str(row.cached_tokens), f"{row.cost_usd:.6f}")
        console.print(table)


@app.command("simulate")
def simulate_command(
    path: Path = typer.Argument(Path("."), help="Repository path."),
    commits: int = typer.Option(50, "--commits", help="Number of commits to replay."),
    horizon: int = typer.Option(DEFAULT_HORIZON, "--horizon", help="Expected future edit horizon."),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
    out: Path | None = typer.Option(None, "--out", help="Write full report JSON to a file."),
) -> None:
    """Replay git history and compare four context-ordering cache policies."""

    try:
        report = simulate_git_history(path.resolve(), commits=commits, horizon=horizon)
    except Exception as exc:
        err_console.print(f"[red]simulation failed:[/red] {exc}")
        raise typer.Exit(2) from exc
    data = report.model_dump(mode="json")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(out, data)
    if json_output:
        _echo_json(data)
        return
    table = Table(title=f"Cache simulation ({report.commits_replayed} commits)")
    for column in ("policy", "hit rate", "miss tokens", "cost", "saved", "reorders", "deltas"):
        table.add_column(column)
    for name, result in sorted(report.policies.items()):
        table.add_row(
            name,
            f"{result.cache_hit_rate * 100:.2f}%",
            str(result.miss_tokens),
            f"${result.estimated_cost_usd:.6f}",
            f"${result.cost_saved_vs_alphabetical:.6f}",
            str(result.reorder_count),
            str(result.delta_count),
        )
    console.print(table)
    if out is not None:
        console.print(f"[dim]wrote[/dim] {out}")


@app.command("benchmark")
def benchmark_command(
    path: Path = typer.Argument(Path("."), help="Repository path to benchmark."),
    dataset: Path = typer.Option(..., "--dataset", "--cases", help="JSON file containing CodeRAG/RepoQA-style cases."),
    strip_docstrings: bool = typer.Option(False, "--strip-docstrings", help="Also strip Python docstrings."),
    max_tokens: int = typer.Option(DEFAULT_SOFT_BUDGET, "--max-tokens", help="Soft full-context token budget."),
    chunk_tokens: int = typer.Option(512, "--chunk-tokens", help="Maximum tokens per BM25 retrieval chunk."),
    overlap_tokens: int = typer.Option(64, "--overlap-tokens", help="Token overlap between neighboring chunks."),
    top_k: int = typer.Option(5, "--top-k", help="Number of BM25 chunks supplied to the RAG baseline."),
    endpoint: Literal["responses", "chat"] = typer.Option("responses", "--endpoint", help="SubQ endpoint family."),
    effort: Literal["low", "high", "max"] = typer.Option("low", "--effort", help="Reasoning effort."),
    model: str = typer.Option(DEFAULT_MODEL, "--model", help="SubQ model."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Run retrieval/prompt accounting without API calls."),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
    out: Path | None = typer.Option(None, "--out", help="Write full benchmark report JSON to a file."),
) -> None:
    """Compare Full-Context AST Archivist with a chunked BM25 RAG baseline."""

    try:
        report = run_benchmark(
            path.resolve(),
            dataset_path=dataset,
            strip_docstrings=strip_docstrings,
            max_tokens=max_tokens,
            chunk_tokens=chunk_tokens,
            overlap_tokens=overlap_tokens,
            top_k=top_k,
            endpoint=endpoint,
            effort=effort,
            model=model,
            dry_run=dry_run,
        )
    except Exception as exc:
        err_console.print(f"[red]benchmark failed:[/red] {exc}")
        raise typer.Exit(2) from exc

    data = report.model_dump(mode="json")
    if out is not None:
        write_benchmark_report(report, out)
    if json_output:
        _echo_json(data)
        return

    console.print(
        f"[green]Benchmark[/green] cases={report.case_count} dry_run={report.dry_run} "
        f"compression={report.compression_savings_pct:.1f}% context_tokens={report.context_tokens}"
    )
    table = Table(title="Full-context AST vs BM25 chunked RAG")
    for column in ("method", "accuracy", "correct", "cached", "output", "cost", "errors"):
        table.add_column(column)
    for name in (FULL_CONTEXT_METHOD, BM25_RAG_METHOD):
        result = report.methods[name]
        accuracy = "n/a" if result.accuracy is None else f"{result.accuracy * 100:.1f}%"
        table.add_row(
            name,
            accuracy,
            f"{result.correct}/{result.evaluated_questions}",
            str(result.cached_tokens),
            str(result.output_tokens),
            f"${result.cost_usd:.6f}",
            str(result.errors),
        )
    console.print(table)
    if report.retrieval_hit_rate is not None:
        console.print(f"BM25 retrieval hit rate: {report.retrieval_hit_rate * 100:.1f}%")
    if out is not None:
        console.print(f"[dim]wrote[/dim] {out}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
