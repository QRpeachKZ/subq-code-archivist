from pathlib import Path

from subq_archivist.metrics import MetricsStore, aggregate_metrics, load_metrics
from subq_archivist.models import QueryMetric


def test_metrics_append_load_and_aggregate(tmp_path: Path):
    store = MetricsStore(tmp_path)
    store.append(QueryMetric(repo_path=str(tmp_path), strategy="NO_CHANGE", input_tokens=1000, cached_tokens=640, output_tokens=20))
    store.append(QueryMetric(repo_path=str(tmp_path), strategy="APPEND_DELTA", input_tokens=2000, cached_tokens=1280, output_tokens=40))

    rows = load_metrics(tmp_path)
    assert len(rows) == 2
    aggregate = aggregate_metrics(rows)
    assert aggregate["total_queries"] == 2
    assert aggregate["total_cached_tokens"] == 1920
    assert aggregate["weighted_cache_hit_pct"] == 64.0
    assert aggregate["total_cost_usd"] > 0
    assert aggregate["total_saved_usd"] > 0
    assert set(aggregate["by_strategy"]) == {"NO_CHANGE", "APPEND_DELTA"}


def test_load_metrics_limit(tmp_path: Path):
    store = MetricsStore(tmp_path)
    for index in range(3):
        store.append(QueryMetric(repo_path=str(tmp_path), input_tokens=index + 1))
    assert [row.input_tokens for row in store.load(limit=2)] == [2, 3]
    assert store.load(limit=0) == []
