from subq_archivist.cache_optimizer import (
    FileSlot,
    calculate_prefix_preservation,
    expected_future_miss_per_edit,
    ideal_static_order,
    optimize_layout,
)
from subq_archivist.tokenizer import CACHE_BLOCK_SIZE, align_down


def test_64_token_block_alignment():
    assert align_down(0) == 0
    assert align_down(63) == 0
    assert align_down(64) == 64
    assert align_down(127) == 64
    assert align_down(128) == 128

    old = [FileSlot("a", "1", 64), FileSlot("b", "2", 63), FileSlot("c", "3", 64)]
    new = [FileSlot("a", "1", 64), FileSlot("b", "2", 63), FileSlot("c", "changed", 64)]
    preservation = calculate_prefix_preservation(old, new)
    # The first two files survive byte-positionally, but the final partial block
    # (63 tokens) cannot count as a KV cache block.
    assert preservation.prefix_token_sum == 127
    assert preservation.preserved_tokens == 64
    assert preservation.immediate_miss_tokens == sum(slot.tokens for slot in new) - 64


def test_ideal_order_is_cold_to_hot():
    files = {
        "hot.py": FileSlot("hot.py", "h", 10, volatility=0.9),
        "cold.py": FileSlot("cold.py", "c", 10, volatility=0.1),
        "mid.py": FileSlot("mid.py", "m", 10, volatility=0.5),
    }
    assert ideal_static_order(files) == ["cold.py", "mid.py", "hot.py"]


def test_reorder_rejected_when_cache_rebuild_costs_more_than_it_saves():
    # a/b have almost equal volatility, so swapping them has negligible future
    # benefit. A reorder begins with a different first file and destroys the whole
    # otherwise-stable prefix, while KEEP_ORDER only pays for the edited tail file.
    old = [
        FileSlot("a.py", "a1", 1024, volatility=0.51),
        FileSlot("b.py", "b1", 1024, volatility=0.50),
        FileSlot("hot.py", "h1", 64, volatility=0.90),
    ]
    desired = {
        "a.py": FileSlot("a.py", "a1", 1024, volatility=0.51),
        "b.py": FileSlot("b.py", "b1", 1024, volatility=0.50),
        "hot.py": FileSlot("hot.py", "h2", 64, volatility=0.90),
    }
    decision = optimize_layout(old, desired, horizon=8)
    costs = {candidate.strategy: candidate for candidate in decision.candidates}
    assert costs["REORDER"].total_miss_cost > costs["KEEP_ORDER"].total_miss_cost
    assert decision.strategy != "REORDER"


def test_reorder_accepted_when_future_savings_outweigh_rebuild_cost():
    # The old layout accidentally places the extremely hot file at HEAD. Moving it
    # to TAIL costs one rebuild, but every future hot edit then misses only the hot
    # tail instead of the entire large cold suffix. APPEND_DELTA is ineligible here
    # because the huge cold file changed and would exceed the 15% bloat budget.
    old = [
        FileSlot("hot.py", "h1", 64, volatility=0.99),
        FileSlot("cold.py", "c1", 6400, volatility=0.01),
    ]
    desired = {
        "hot.py": FileSlot("hot.py", "h1", 64, volatility=0.99),
        "cold.py": FileSlot("cold.py", "c2", 6400, volatility=0.01),
    }
    decision = optimize_layout(old, desired, horizon=8)
    costs = {candidate.strategy: candidate for candidate in decision.candidates}
    assert not costs["APPEND_DELTA"].eligible
    assert costs["REORDER"].total_miss_cost < costs["KEEP_ORDER"].total_miss_cost
    assert decision.strategy == "REORDER"
    assert decision.ordered_paths == ["cold.py", "hot.py"]


def test_append_delta_preserves_full_base_with_zero_invalidation():
    base = [
        FileSlot("cold.py", "c1", 6400, volatility=0.01),
        FileSlot("hot.py", "h1", 64, volatility=0.99),
    ]
    desired = {
        "cold.py": base[0],
        "hot.py": FileSlot("hot.py", "h2", 64, volatility=0.99),
    }
    decision = optimize_layout(base, desired, horizon=8, forced_strategy="APPEND_DELTA")
    append = next(candidate for candidate in decision.candidates if candidate.strategy == "APPEND_DELTA")
    base_total = sum(slot.tokens for slot in base)
    assert append.eligible
    assert append.preserved_tokens == align_down(base_total)
    assert append.immediate_miss_tokens == append.total_tokens - append.preserved_tokens
    assert append.immediate_miss_tokens > 0  # only the newly appended delta is missed
    assert decision.ordered_paths == ["cold.py", "hot.py"]
    assert len(decision.delta_entries) == 1
    assert decision.delta_entries[0].path == "hot.py"


def test_append_delta_bloat_cap_triggers_compaction_decision():
    base = [FileSlot("small.py", "s1", 128, volatility=0.2)]
    desired = {"small.py": FileSlot("small.py", "s2", 128, volatility=0.2)}
    decision = optimize_layout(base, desired, horizon=8)
    append = next(candidate for candidate in decision.candidates if candidate.strategy == "APPEND_DELTA")
    assert not append.eligible
    assert "compaction required" in append.reason
    assert decision.strategy != "APPEND_DELTA"


def test_expected_future_miss_is_position_weighted():
    layout = [
        FileSlot("cold", "c", 6400, volatility=0.01),
        FileSlot("hot", "h", 64, volatility=0.99),
    ]
    miss = expected_future_miss_per_edit(layout)
    # Almost all probability is on the hot tail, so expected miss is far closer to
    # 64 than to the whole 6464-token context.
    assert miss < 200


def test_cache_block_size_constant():
    assert CACHE_BLOCK_SIZE == 64


def test_forced_strategy_reason_marks_explicit_override():
    base = [FileSlot("a.py", "a1", 128, volatility=0.1)]
    desired = {"a.py": FileSlot("a.py", "a1", 128, volatility=0.1)}
    decision = optimize_layout(base, desired, forced_strategy="REORDER")
    assert decision.strategy == "REORDER"
    assert "FORCED_STRATEGY_OVERRIDE" in decision.reason
    assert "anti-reorder" in decision.reason


def test_auto_selects_append_delta_for_small_head_edit():
    base = [
        FileSlot("hot_head.py", "h1", 64, volatility=0.9),
        FileSlot("large_tail.py", "c1", 6400, volatility=0.01),
    ]
    desired = {
        "hot_head.py": FileSlot("hot_head.py", "h2", 64, volatility=0.9),
        "large_tail.py": base[1],
    }
    decision = optimize_layout(base, desired, horizon=8)
    assert decision.strategy == "APPEND_DELTA"
    assert len(decision.delta_entries) == 1


def test_randomized_auto_mode_never_applies_worse_reorder():
    import random

    rng = random.Random(20261212)
    for trial in range(200):
        count = rng.randint(2, 7)
        old = []
        desired = {}
        for index in range(count):
            path = f"f{index}.py"
            tokens = 64 * rng.randint(1, 30)
            volatility = rng.random()
            old_slot = FileSlot(path, f"old-{index}", tokens, volatility=volatility)
            old.append(old_slot)
            changed = rng.random() < 0.35
            desired_slot = FileSlot(
                path,
                f"new-{trial}-{index}" if changed else old_slot.code_sha256,
                tokens,
                volatility=volatility,
            )
            desired[path] = desired_slot
        rng.shuffle(old)
        decision = optimize_layout(old, desired, horizon=rng.randint(1, 12))
        costs = {candidate.strategy: candidate for candidate in decision.candidates}
        reorder = costs["REORDER"]
        if decision.strategy == "REORDER":
            assert reorder.total_miss_cost <= costs["KEEP_ORDER"].total_miss_cost + 1e-6, trial
            if costs["APPEND_DELTA"].eligible:
                assert reorder.total_miss_cost <= costs["APPEND_DELTA"].total_miss_cost + 1e-6, trial
