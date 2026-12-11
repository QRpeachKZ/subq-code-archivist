"""Token counting, KV-cache block arithmetic, and SubQ Savant pricing."""

from __future__ import annotations

import re
from functools import lru_cache

CACHE_BLOCK_SIZE = 64
UNCACHED_INPUT_PRICE_PER_M = 0.10
CACHED_INPUT_PRICE_PER_M = 0.01
OUTPUT_PRICE_PER_M = 0.50
MAX_CONTEXT_TOKENS = 4_000_000
DEFAULT_SOFT_BUDGET = 3_850_000


@lru_cache(maxsize=1)
def get_encoding():
    """Return tiktoken's ``o200k_base`` encoding, or ``None`` when unavailable."""

    try:
        import tiktoken

        return tiktoken.get_encoding("o200k_base")
    except Exception:
        return None


def count_tokens(text: str | bytes) -> int:
    """Count tokens using ``o200k_base`` with a deterministic fallback.

    The fallback is intentionally conservative and deterministic; it is only used
    when tiktoken or its vocabulary cannot be loaded in the runtime environment.
    """

    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    encoding = get_encoding()
    if encoding is not None:
        return len(encoding.encode(text, disallowed_special=()))
    # Approximation: words/punctuation plus whitespace transitions. This is close
    # enough for tests and budget enforcement if tiktoken is unavailable.
    return max(1 if text else 0, len(re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)) + text.count("\n"))


def token_count(text: str | bytes) -> int:
    """Alias kept for callers that prefer a noun-like name."""

    return count_tokens(text)


def align_down(tokens: int, block_size: int = CACHE_BLOCK_SIZE) -> int:
    """Largest complete cache block no larger than ``tokens``."""

    if tokens <= 0:
        return 0
    return (tokens // block_size) * block_size


def align_up(tokens: int, block_size: int = CACHE_BLOCK_SIZE) -> int:
    """Smallest complete cache block greater than or equal to ``tokens``."""

    if tokens <= 0:
        return 0
    return ((tokens + block_size - 1) // block_size) * block_size


def preserved_prefix_tokens(prefix_token_sum: int, block_size: int = CACHE_BLOCK_SIZE) -> int:
    """Convert a byte-exact matching prefix length into cacheable KV blocks."""

    return align_down(prefix_token_sum, block_size)


def input_cost_usd(total_tokens: int, cached_tokens: int = 0) -> float:
    """Calculate input cost in USD for SubQ Savant 1.4."""

    cached_tokens = max(0, min(cached_tokens, total_tokens))
    uncached = max(0, total_tokens - cached_tokens)
    return (uncached * UNCACHED_INPUT_PRICE_PER_M + cached_tokens * CACHED_INPUT_PRICE_PER_M) / 1_000_000


def output_cost_usd(output_tokens: int) -> float:
    """Calculate output/reasoning cost in USD."""

    return max(0, output_tokens) * OUTPUT_PRICE_PER_M / 1_000_000


def total_cost_usd(input_tokens: int, cached_tokens: int = 0, output_tokens: int = 0) -> float:
    """Calculate total SubQ Savant 1.4 request cost."""

    return input_cost_usd(input_tokens, cached_tokens) + output_cost_usd(output_tokens)


def savings_vs_no_cache_usd(input_tokens: int, cached_tokens: int = 0) -> float:
    """Input savings relative to a hypothetical 0%-cache baseline."""

    cached_tokens = max(0, min(cached_tokens, input_tokens))
    return cached_tokens * (UNCACHED_INPUT_PRICE_PER_M - CACHED_INPUT_PRICE_PER_M) / 1_000_000


def calculate_cost_usd(input_tokens: int, cached_tokens: int = 0, output_tokens: int = 0) -> float:
    """Compatibility-named total pricing calculator."""

    return total_cost_usd(input_tokens, cached_tokens, output_tokens)


def pricing_breakdown(input_tokens: int, cached_tokens: int = 0, output_tokens: int = 0) -> dict[str, float]:
    """Detailed SubQ Savant 1.4 pricing breakdown in USD."""

    cached_tokens = max(0, min(cached_tokens, input_tokens))
    uncached_tokens = max(0, input_tokens - cached_tokens)
    uncached_cost = uncached_tokens * UNCACHED_INPUT_PRICE_PER_M / 1_000_000
    cached_cost = cached_tokens * CACHED_INPUT_PRICE_PER_M / 1_000_000
    output_cost = output_cost_usd(output_tokens)
    return {
        "uncached_input_cost_usd": uncached_cost,
        "cached_input_cost_usd": cached_cost,
        "output_cost_usd": output_cost,
        "total_cost_usd": uncached_cost + cached_cost + output_cost,
        "saved_vs_no_cache_usd": savings_vs_no_cache_usd(input_tokens, cached_tokens),
    }


def cache_hit_rate(total_tokens: int, cached_tokens: int) -> float:
    """Safe cache-hit ratio in the inclusive range [0, 1]."""

    if total_tokens <= 0:
        return 0.0
    return max(0.0, min(1.0, cached_tokens / total_tokens))
