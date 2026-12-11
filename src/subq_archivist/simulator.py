"""Git-history replay simulator for cache-aware context ordering policies."""

from __future__ import annotations

import hashlib
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from .ast_parser import is_source_file, language_for_path, parse_source
from .cache_optimizer import FileSlot, calculate_prefix_preservation, file_header, ideal_static_order, optimize_layout, total_layout_tokens
from .git_churn import is_git_repo
from .models import SimulationPolicyResult, SimulationReport, SimulationTimelineEntry
from .tokenizer import CACHED_INPUT_PRICE_PER_M, UNCACHED_INPUT_PRICE_PER_M, count_tokens

POLICIES = ("alphabetical", "naive_recency_reorder", "static_churn", "dynamic_cache_aware")


@dataclass(slots=True, frozen=True)
class FileVersion:
    path: str
    sha256: str
    tokens: int
    volatility: float
    last_change_index: int


@dataclass(slots=True)
class CommitSnapshot:
    commit: str
    changed: list[str]
    files: dict[str, FileVersion]


def _git_text(repo: Path, args: list[str], timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
        check=False,
    )


def _git_bytes(repo: Path, args: list[str], timeout: float = 20.0) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
    )


def _list_commits(repo: Path, count: int) -> list[str]:
    if count < 1:
        raise ValueError("commits must be >= 1")
    result = _git_text(repo, ["rev-list", "-n", str(count), "HEAD"])
    if result.returncode != 0:
        raise ValueError(f"unable to read git history: {result.stderr.strip()}")
    commits = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return list(reversed(commits))


def _changed_paths(repo: Path, commit: str, is_root: bool) -> list[tuple[str, str]]:
    result = _git_text(repo, ["diff-tree", "--root", "--no-commit-id", "--no-renames", "--name-status", "-r", commit])
    rows: list[tuple[str, str]] = []
    if result.returncode == 0:
        for line in result.stdout.splitlines():
            parts = line.split("\t")
            if len(parts) >= 2:
                status = parts[0]
                # Rename lines include old and new path; the new path is last.
                rows.append((status, parts[-1]))
    if is_root and not rows:
        listed = _git_text(repo, ["ls-tree", "-r", "--name-only", commit])
        if listed.returncode == 0:
            rows = [("A", line.strip()) for line in listed.stdout.splitlines() if line.strip()]
    return rows


def _file_content_at_commit(repo: Path, commit: str, path: str) -> bytes | None:
    result = _git_bytes(repo, ["show", f"{commit}:{path}"])
    if result.returncode != 0:
        return None
    return result.stdout


def _source_rows(rows: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    return [(status, path) for status, path in rows if is_source_file(Path(path))]


def collect_commit_snapshots(repo_path: str | Path, commits: int = 50) -> list[CommitSnapshot]:
    """Reconstruct source-file state after each of the last N commits."""

    repo = Path(repo_path).resolve()
    if not is_git_repo(repo):
        raise ValueError(f"{repo} is not a git repository")
    commit_ids = _list_commits(repo, commits)
    if not commit_ids:
        raise ValueError("git repository has no commits")

    # First pass gathers full replay-window frequency so static cold-to-hot order
    # represents long-lived historical churn rather than noisy order of discovery.
    rows_by_commit: list[list[tuple[str, str]]] = []
    frequency: dict[str, int] = {}
    for index, commit in enumerate(commit_ids):
        rows = _source_rows(_changed_paths(repo, commit, index == 0))
        rows_by_commit.append(rows)
        for _, path in rows:
            frequency[path] = frequency.get(path, 0) + 1
    max_frequency = max(frequency.values(), default=1)

    parse_cache: dict[tuple[str, str], tuple[str, int]] = {}
    current: dict[str, FileVersion] = {}

    # When replaying only the last N commits, the first selected commit usually
    # has a parent. Seed the working state with every source file already present
    # at that parent; otherwise long-lived cold files incorrectly disappear merely
    # because they were created before the replay window.
    first_parent = _git_text(repo, ["rev-parse", "--verify", "--quiet", f"{commit_ids[0]}^"])
    if first_parent.returncode == 0 and first_parent.stdout.strip():
        parent = first_parent.stdout.strip().splitlines()[0]
        listed = _git_text(repo, ["ls-tree", "-r", "--name-only", parent])
        if listed.returncode == 0:
            for path in [line.strip() for line in listed.stdout.splitlines() if line.strip()]:
                if not is_source_file(Path(path)):
                    continue
                content = _file_content_at_commit(repo, parent, path)
                if content is None:
                    continue
                sha = hashlib.sha256(content).hexdigest()
                cache_key = (sha, path)
                if cache_key not in parse_cache:
                    language = language_for_path(path)
                    if language is None:
                        continue
                    try:
                        parsed = parse_source(content, language)
                        parse_cache[cache_key] = (
                            hashlib.sha256(parsed.stripped_code.encode()).hexdigest(),
                            count_tokens(file_header(path, language) + parsed.stripped_code),
                        )
                    except Exception:
                        parse_cache[cache_key] = (sha, max(1, len(content) // 4))
                code_sha, tokens = parse_cache[cache_key]
                frequency_score = math.log1p(frequency.get(path, 0)) / math.log1p(max_frequency)
                current[path] = FileVersion(
                    path=path,
                    sha256=code_sha,
                    tokens=tokens,
                    volatility=max(0.0, min(1.0, frequency_score)),
                    last_change_index=-1,
                )

    snapshots: list[CommitSnapshot] = []
    for commit_index, (commit, rows) in enumerate(zip(commit_ids, rows_by_commit)):
        changed: list[str] = []
        for status, path in rows:
            changed.append(path)
            if status.startswith("D"):
                current.pop(path, None)
                continue
            content = _file_content_at_commit(repo, commit, path)
            if content is None:
                current.pop(path, None)
                continue
            sha = hashlib.sha256(content).hexdigest()
            cache_key = (sha, path)
            if cache_key not in parse_cache:
                language = language_for_path(path)
                if language is None:
                    continue
                try:
                    parsed = parse_source(content, language)
                    parse_cache[cache_key] = (
                        hashlib.sha256(parsed.stripped_code.encode()).hexdigest(),
                        count_tokens(file_header(path, language) + parsed.stripped_code),
                    )
                except Exception:
                    # A transiently invalid historical revision should not stop the
                    # whole replay; raw size is a useful approximation in that case.
                    parse_cache[cache_key] = (sha, max(1, len(content) // 4))
            code_sha, tokens = parse_cache[cache_key]
            frequency_score = math.log1p(frequency.get(path, 0)) / math.log1p(max_frequency)
            current[path] = FileVersion(
                path=path,
                sha256=code_sha,
                tokens=tokens,
                volatility=max(0.0, min(1.0, frequency_score)),
                last_change_index=commit_index,
            )
        snapshots.append(CommitSnapshot(commit=commit, changed=sorted(set(changed)), files=dict(current)))
    return snapshots


def versions_to_slots(files: dict[str, FileVersion]) -> dict[str, FileSlot]:
    return {
        path: FileSlot(path=path, code_sha256=version.sha256, tokens=version.tokens, volatility=version.volatility)
        for path, version in files.items()
    }


def _cost(hit_tokens: int, miss_tokens: int) -> float:
    return (hit_tokens * CACHED_INPUT_PRICE_PER_M + miss_tokens * UNCACHED_INPUT_PRICE_PER_M) / 1_000_000


def _layout_slots(order: list[str], files: dict[str, FileVersion]) -> list[FileSlot]:
    return [
        FileSlot(path=path, code_sha256=files[path].sha256, tokens=files[path].tokens, volatility=files[path].volatility)
        for path in order
        if path in files
    ]


def _simulate_ordered_policy(
    snapshots: list[CommitSnapshot],
    policy: str,
    orderer: Callable[[dict[str, FileVersion], list[str]], list[str]],
) -> SimulationPolicyResult:
    previous_layout: list[FileSlot] = []
    current_order: list[str] = []
    total = hit = miss = 0
    reorder_count = 0
    timeline: list[SimulationTimelineEntry] = []

    for snapshot in snapshots:
        prior_order = list(current_order)
        if policy == "static_churn":
            # Existing paths retain positions; truly new paths append at tail.
            retained = [path for path in current_order if path in snapshot.files]
            additions = sorted(
                (path for path in snapshot.files if path not in set(retained)),
                key=lambda path: (snapshot.files[path].volatility, path),
            )
            current_order = retained + additions
        else:
            current_order = orderer(snapshot.files, current_order)
        retained_before = set(prior_order)
        if policy == "naive_recency_reorder" and previous_layout:
            prior_projection = [path for path in current_order if path in retained_before]
            if prior_projection != prior_order:
                reorder_count += 1
        layout = _layout_slots(current_order, snapshot.files)
        preservation = calculate_prefix_preservation(previous_layout, layout)
        turn_total = total_layout_tokens(layout)
        turn_hit = preservation.preserved_tokens
        turn_miss = preservation.immediate_miss_tokens
        total += turn_total
        hit += turn_hit
        miss += turn_miss
        timeline.append(
            SimulationTimelineEntry(
                commit=snapshot.commit,
                policy=policy,
                total_tokens=turn_total,
                hit_tokens=turn_hit,
                miss_tokens=turn_miss,
                cache_hit_rate=(turn_hit / turn_total if turn_total else 0.0),
                changed_files=snapshot.changed,
                action="initial" if not previous_layout else "update",
            )
        )
        previous_layout = layout

    return SimulationPolicyResult(
        policy=policy,
        cache_hit_rate=(hit / total if total else 0.0),
        total_tokens=total,
        hit_tokens=hit,
        miss_tokens=miss,
        estimated_cost_usd=_cost(hit, miss),
        reorder_count=reorder_count,
        timeline=timeline,
    )


def _simulate_dynamic(snapshots: list[CommitSnapshot], horizon: int = 8) -> SimulationPolicyResult:
    base_layout: list[FileSlot] = []
    delta_entries = []
    total = hit = miss = 0
    reorder_count = 0
    delta_count = 0
    timeline: list[SimulationTimelineEntry] = []

    for snapshot in snapshots:
        desired = versions_to_slots(snapshot.files)
        decision = optimize_layout(
            base_layout,
            desired,
            previous_delta_entries=delta_entries,
            horizon=horizon,
        )
        selected = next(candidate for candidate in decision.candidates if candidate.strategy == decision.strategy)
        turn_total = selected.total_tokens
        turn_hit = selected.preserved_tokens
        turn_miss = selected.immediate_miss_tokens

        if decision.strategy == "APPEND_DELTA":
            previous_count = len(delta_entries)
            delta_entries = decision.delta_entries
            delta_count += max(0, len(delta_entries) - previous_count)
            # base layout intentionally remains frozen
        elif decision.strategy == "NO_CHANGE":
            pass
        else:
            had_prior_base = bool(base_layout)
            desired_order = decision.ordered_paths
            base_layout = [desired[path] for path in desired_order if path in desired]
            delta_entries = []
            if decision.strategy == "REORDER" and had_prior_base:
                reorder_count += 1

        total += turn_total
        hit += turn_hit
        miss += turn_miss
        timeline.append(
            SimulationTimelineEntry(
                commit=snapshot.commit,
                policy="dynamic_cache_aware",
                total_tokens=turn_total,
                hit_tokens=turn_hit,
                miss_tokens=turn_miss,
                cache_hit_rate=(turn_hit / turn_total if turn_total else 0.0),
                changed_files=snapshot.changed,
                action=decision.strategy,
            )
        )

    return SimulationPolicyResult(
        policy="dynamic_cache_aware",
        cache_hit_rate=(hit / total if total else 0.0),
        total_tokens=total,
        hit_tokens=hit,
        miss_tokens=miss,
        estimated_cost_usd=_cost(hit, miss),
        reorder_count=reorder_count,
        delta_count=delta_count,
        timeline=timeline,
    )


def simulate_git_history(repo_path: str | Path = ".", commits: int = 50, horizon: int = 8) -> SimulationReport:
    """Replay real git history and compare all four cache-ordering policies."""

    repo = Path(repo_path).resolve()
    snapshots = collect_commit_snapshots(repo, commits)
    if not snapshots:
        raise ValueError("no source-file commits found in replay window")

    results: dict[str, SimulationPolicyResult] = {}
    results["alphabetical"] = _simulate_ordered_policy(
        snapshots,
        "alphabetical",
        lambda files, _order: sorted(files),
    )
    results["naive_recency_reorder"] = _simulate_ordered_policy(
        snapshots,
        "naive_recency_reorder",
        lambda files, _order: sorted(files, key=lambda path: (files[path].last_change_index, path)),
    )

    # Static churn uses the initial snapshot's cold-to-hot order and then mutates
    # in-place, appending newly born files at the tail.
    initial_slots = versions_to_slots(snapshots[0].files)
    initial_ideal = ideal_static_order(initial_slots)

    def static_orderer(files: dict[str, FileVersion], order: list[str]) -> list[str]:
        if not order:
            return [path for path in initial_ideal if path in files]
        return order

    # The policy implementation itself handles retention/appending; orderer only
    # supplies the ideal initial order.
    results["static_churn"] = _simulate_ordered_policy(snapshots, "static_churn", static_orderer)
    results["dynamic_cache_aware"] = _simulate_dynamic(snapshots, horizon=horizon)

    alphabetical_cost = results["alphabetical"].estimated_cost_usd
    for result in results.values():
        result.cost_saved_vs_alphabetical = alphabetical_cost - result.estimated_cost_usd

    ordered_results = [
        results[policy]
        for policy in ("alphabetical", "naive_recency_reorder", "static_churn", "dynamic_cache_aware")
    ]
    combined_timeline = [
        entry
        for per_commit_entries in zip(*(result.timeline for result in ordered_results))
        for entry in per_commit_entries
    ]
    return SimulationReport(
        repo_path=str(repo),
        commits_replayed=len(snapshots),
        horizon=horizon,
        policies=results,
        timeline=combined_timeline,
    )


# Alias used by the CLI and downstream notebooks.
simulate = simulate_git_history
