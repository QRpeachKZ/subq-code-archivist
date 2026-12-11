"""Git history collection and file-volatility scoring."""

from __future__ import annotations

import math
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True, frozen=True)
class FileChurn:
    commit_count: int = 0
    last_commit_ts: float | None = None


def _run_git(repo_path: str | Path, args: list[str], timeout: float = 20.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-c", "core.quotePath=false", "-C", str(repo_path), *args],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
    )


def is_git_repo(repo_path: str | Path) -> bool:
    try:
        result = _run_git(repo_path, ["rev-parse", "--is-inside-work-tree"], timeout=5)
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0 and result.stdout.strip() == "true"


def is_shallow_repo(repo_path: str | Path) -> bool:
    try:
        result = _run_git(repo_path, ["rev-parse", "--is-shallow-repository"], timeout=5)
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0 and result.stdout.strip() == "true"


def collect_git_churn(repo_path: str | Path) -> dict[str, FileChurn]:
    """Collect per-file commit count and newest commit timestamp in one git log pass.

    Repositories that are not git repositories, have no commits, or are shallow are
    handled gracefully. Shallow clones deliberately fall back to file mtimes because
    truncated commit frequency would create misleading volatility ordering.
    """

    root = Path(repo_path).resolve()
    if not is_git_repo(root) or is_shallow_repo(root):
        return {}
    try:
        result = _run_git(root, ["log", "-n", "2000", "--format=--ARCHIVIST-COMMIT--%ct", "--name-only", "--no-renames"], timeout=30)
    except (OSError, subprocess.SubprocessError):
        return {}
    if result.returncode != 0:
        return {}

    counts: dict[str, int] = {}
    newest: dict[str, float] = {}
    current_ts: float | None = None
    seen_in_commit: set[str] = set()
    for raw_line in result.stdout.splitlines():
        line = raw_line.strip()
        if line.startswith("--ARCHIVIST-COMMIT--"):
            try:
                current_ts = float(line.rsplit("--", 1)[-1])
            except ValueError:
                current_ts = None
            seen_in_commit = set()
            continue
        if not line or current_ts is None or line in seen_in_commit:
            continue
        seen_in_commit.add(line)
        counts[line] = counts.get(line, 0) + 1
        newest[line] = max(newest.get(line, 0.0), current_ts)

    return {
        path: FileChurn(counts[path], newest[path] if newest[path] > 0 else None)
        for path in counts
    }


def churn_for_file(repo_path: str | Path, relative_path: str) -> FileChurn:
    """Collect git churn for one file, falling back to filesystem mtime."""

    root = Path(repo_path).resolve()
    try:
        if is_shallow_repo(root):
            result = None
        else:
            result = _run_git(
                root,
                ["log", "--format=%ct", "--", relative_path],
                timeout=8,
            )
        if result is not None and result.returncode == 0:
            timestamps = [float(line) for line in result.stdout.splitlines() if line.strip().isdigit()]
            if timestamps:
                return FileChurn(len(timestamps), max(timestamps))
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        stat = (root / relative_path).stat()
        return FileChurn(0, stat.st_mtime)
    except OSError:
        return FileChurn()


def normalize_component(value: float, scale: float) -> float:
    """Monotonically normalize a positive component into [0, 1)."""

    if scale <= 0:
        return 0.0
    return max(0.0, min(1.0, value / scale))


def compute_volatility(
    commit_count: int,
    last_commit_ts: float | None,
    local_edit_ema: float = 0.0,
    *,
    now: float | None = None,
    max_commit_count: int | None = None,
    w_freq: float = 0.45,
    w_recency: float = 0.35,
    w_local: float = 0.20,
) -> float:
    """Compute normalized volatility.

    The formula follows the specification's weighted components while scaling the
    logarithmic commit-frequency term by the repository's hottest file (or a stable
    fallback scale). Recency decays exponentially with a 30-day half-life-like time
    constant. ``local_edit_ema`` is already a normalized exponential moving average.
    """

    now = time.time() if now is None else now
    if max_commit_count:
        scale = math.log1p(max(1, max_commit_count))
        freq = math.log1p(max(0, commit_count)) / scale if scale else 0.0
    else:
        # Direct calls follow the specification's exact weighted formula. The
        # indexer optionally supplies the repository maximum when it wants a
        # display-friendly normalized frequency component.
        freq = math.log1p(max(0, commit_count))
    if last_commit_ts is None:
        recency = 0.0
    else:
        age_days = max(0.0, (now - last_commit_ts) / 86_400.0)
        recency = math.exp(-age_days / 30.0)
    local = max(0.0, min(1.0, local_edit_ema))
    score = w_freq * freq + w_recency * recency + w_local * local
    return max(0.0, score) if max_commit_count is None else max(0.0, min(1.0, score))


def update_local_edit_ema(previous: float, edited: bool, alpha: float = 0.35) -> float:
    """Update the local edit exponential moving average in [0, 1]."""

    alpha = max(0.0, min(1.0, alpha))
    target = 1.0 if edited else 0.0
    return max(0.0, min(1.0, (1.0 - alpha) * previous + alpha * target))


def fallback_mtime_ts(path: str | Path) -> float | None:
    try:
        return os.stat(path).st_mtime
    except OSError:
        return None


# Intuitive aliases for downstream callers.
get_git_churn = collect_git_churn
get_file_churn = churn_for_file
