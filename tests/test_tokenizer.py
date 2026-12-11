import pytest

from subq_archivist.tokenizer import (
    CACHE_BLOCK_SIZE,
    align_down,
    align_up,
    cache_hit_rate,
    count_tokens,
    pricing_breakdown,
    savings_vs_no_cache_usd,
    total_cost_usd,
)


def test_token_count_and_block_helpers():
    assert count_tokens("") == 0
    assert count_tokens("hello world") > 0
    assert CACHE_BLOCK_SIZE == 64
    assert align_down(65) == 64
    assert align_up(65) == 128


def test_subq_pricing():
    assert total_cost_usd(1_000_000, 500_000, 1_000_000) == 0.555
    assert savings_vs_no_cache_usd(1_000_000, 500_000) == pytest.approx(0.045)
    breakdown = pricing_breakdown(1_000_000, 500_000, 1_000_000)
    assert breakdown["total_cost_usd"] == 0.555
    assert cache_hit_rate(100, 64) == 0.64
    assert cache_hit_rate(0, 64) == 0.0
