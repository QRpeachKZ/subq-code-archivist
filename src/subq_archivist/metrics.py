"""Append-only JSONL telemetry and aggregate cache/cost analytics."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable

from .indexer import metrics_path
from .models import QueryMetric
from .tokenizer import savings_vs_no_cache_usd, total_cost_usd


def append_metric(repo_path: str | Path, metric: QueryMetric) -> None:
    """Append one telemetry record to ``.archivist/metrics.jsonl``."""

    path = metrics_path(repo_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(metric.model_dump(mode="json"), sort_keys=True, ensure_ascii=False) + "\n"
    # O_APPEND makes small single-line writes atomic on POSIX for common local-use
    # cases; the file is never rewritten or truncated.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    payload = line.encode("utf-8")
    try:
        written = 0
        while written < len(payload):
            written += os.write(fd, payload[written:])
    finally:
        os.close(fd)


def load_metrics(repo_path: str | Path, limit: int | None = None) -> list[QueryMetric]:
    """Load valid JSONL metrics, newest-last; optionally keep only the tail."""

    path = metrics_path(repo_path)
    if not path.exists():
        return []
    records: list[QueryMetric] = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    for line in lines:
        if not line.strip():
            continue
        try:
            records.append(QueryMetric.model_validate_json(line))
        except Exception:
            # Telemetry must never make the product unusable. Corrupt trailing or
            # interleaved lines are ignored rather than destructive repaired.
            continue
    if limit is not None and limit >= 0:
        return records[-limit:] if limit else []
    return records


def aggregate_metrics(records: Iterable[QueryMetric] | str | Path) -> dict[str, Any]:
    """Aggregate query count, weighted hit rate, cost, savings, and strategies."""

    if isinstance(records, (str, Path)):
        rows = load_metrics(records)
    else:
        rows = list(records)
    total_queries = len(rows)
    total_input = sum(row.input_tokens or row.prompt_tokens for row in rows)
    total_cached = sum(row.cached_tokens for row in rows)
    total_output = sum(row.output_tokens or row.completion_tokens for row in rows)
    def effective_cost(row: QueryMetric) -> float:
        tokens = (row.input_tokens or row.prompt_tokens) + (row.output_tokens or row.completion_tokens)
        if row.cost_usd or not tokens:
            return row.cost_usd
        return total_cost_usd(row.input_tokens or row.prompt_tokens, row.cached_tokens, row.output_tokens or row.completion_tokens)

    def effective_saved(row: QueryMetric) -> float:
        if row.saved_usd or not row.cached_tokens:
            return row.saved_usd
        return savings_vs_no_cache_usd(row.input_tokens or row.prompt_tokens, row.cached_tokens)

    total_cost = sum(effective_cost(row) for row in rows)
    total_saved = sum(effective_saved(row) for row in rows)
    weighted_hit = total_cached / total_input if total_input else 0.0
    def effective_hit_pct(row: QueryMetric) -> float:
        input_tokens = row.input_tokens or row.prompt_tokens
        if row.cache_hit_pct or not input_tokens:
            return row.cache_hit_pct
        return 100.0 * row.cached_tokens / input_tokens

    average_hit = sum(effective_hit_pct(row) for row in rows) / total_queries if total_queries else 0.0

    breakdown: dict[str, dict[str, Any]] = {}
    for row in rows:
        bucket = breakdown.setdefault(
            str(row.strategy),
            {"queries": 0, "input_tokens": 0, "cached_tokens": 0, "cost_usd": 0.0, "saved_usd": 0.0},
        )
        bucket["queries"] += 1
        bucket["input_tokens"] += row.input_tokens or row.prompt_tokens
        bucket["cached_tokens"] += row.cached_tokens
        bucket["cost_usd"] += effective_cost(row)
        bucket["saved_usd"] += effective_saved(row)
    for bucket in breakdown.values():
        bucket["cache_hit_pct"] = (
            100.0 * bucket["cached_tokens"] / bucket["input_tokens"] if bucket["input_tokens"] else 0.0
        )

    return {
        "total_queries": total_queries,
        "avg_cache_hit_pct": average_hit,
        "weighted_cache_hit_pct": weighted_hit * 100.0,
        "total_input_tokens": total_input,
        "total_cached_tokens": total_cached,
        "total_output_tokens": total_output,
        "total_cost_usd": total_cost,
        "total_saved_usd": total_saved,
        "baseline_no_cache_cost_usd": total_cost + total_saved,
        "by_strategy": dict(sorted(breakdown.items())),
    }


def summarize_metrics(repo_path: str | Path, limit: int | None = None) -> dict[str, Any]:
    """Load and aggregate metrics for a repository."""

    return aggregate_metrics(load_metrics(repo_path, limit=limit))


class MetricsStore:
    """Small repository-scoped convenience wrapper around the JSONL store."""

    def __init__(self, repo_path: str | Path) -> None:
        self.repo_path = Path(repo_path).resolve()

    def append(self, metric: QueryMetric) -> None:
        append_metric(self.repo_path, metric)

    def load(self, limit: int | None = None) -> list[QueryMetric]:
        return load_metrics(self.repo_path, limit=limit)

    def aggregate(self, limit: int | None = None) -> dict[str, Any]:
        return aggregate_metrics(self.load(limit=limit))
