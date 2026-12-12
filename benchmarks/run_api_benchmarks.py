"""End-to-end API Benchmarks reproducing the lightonai/next-plaid methodology
for AST-in-context CodeRAG on SubQ Savant 1.4 (>1M AST mega-repos + <1M cost extrapolation).

Methodology (adapted from lightonai/next-plaid API Benchmarks):
- Standard IR ranking metrics per dataset: MAP, NDCG@10, Recall@1, Recall@5, Recall@10.
- End-to-end API systems metrics: AST Indexing (files/s), Concurrent QPS (workers=4),
  P50 / P95 latency (ms), Real Cache-Hit %, and Cost / 1 ask ($).
- >1M AST repositories (exceeding 1.0M-1.05M frontier windows so Astra 6.2 / Fable 5.2 /
  Opus 5.5 / Sol 6.2 MUST use targeted grep instead of holding the full AST):
    1) django/django (django/ lib: 963 files, ~1.27M tokens) — 10 SWE-bench_Lite issues
    2) scikit-learn/scikit-learn (sklearn/ lib: 770 files, ~2.3M tokens) — 10 SWE-bench_Lite issues
- Compares on identical queries:
    A) SubQ Full-Context AST (4M window, single warm prefix + 4 concurrent workers)
    B) Local Targeted Grep / BM25 (raw lexical retrieval)
    C) Targeted Grep Agent (2-step LLM grep-query generation -> local grep -> LLM rerank over
       retrieved snippets; measures real accuracy + real tokens to extrapolate grep-agent cost
       for Sol 6.2 / Opus 5.5 / Fable 5.2 / Astra 6.2).
- Also extrapolates apples-to-apples Full-AST cost per 1 ask on our measured <1M RepoQA runs
  using exact SubQ token counts and published Nov/Dec 2026 vendor list rates.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from subq_archivist.benchmark import BM25Index, chunks_from_file_slots, render_rag_context
from subq_archivist.cache_optimizer import build_context_payload
from subq_archivist.indexer import atomic_write_json, load_index, materialize_file_slots
from subq_archivist.subq_client import DEFAULT_MODEL, SubQClient


def load_subq_key() -> str:
    if os.environ.get("SUBQ_API_KEY"):
        return os.environ["SUBQ_API_KEY"]
    env_file = Path.home() / ".hermes" / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("HERMES_PROVIDER_SUBQ_1C82EEF8_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("SUBQ_API_KEY not found in environment or ~/.hermes/.env")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MEGA_DIR = Path("/home/grokbot/.hermes/cache/scratch/bench-repos-1m")

# Published vendor API rates (USD per 1M tokens, Nov/Dec 2026)
# (input, cached_read, output, cache_write_mult, long_ctx_threshold, long_ctx_in_mult, long_ctx_out_mult, max_ctx)
MODEL_RATES: dict[str, tuple[float, float, float, float, int, float, float, int]] = {
    "SubQ": (0.10, 0.01, 0.50, 1.00, 4_000_000, 1.0, 1.0, 4_000_000),
    "Sol 6.2": (2.00, 0.10, 10.00, 1.25, 272_000, 2.0, 1.5, 1_050_000),
    "Opus 5.5": (4.00, 0.20, 20.00, 1.25, 1_000_000, 1.0, 1.0, 1_000_000),
    "Fable 5.2": (8.00, 0.20, 40.00, 1.25, 1_000_000, 1.0, 1.0, 1_000_000),
    "Astra 6.2": (8.00, 0.40, 40.00, 1.25, 272_000, 2.0, 1.5, 1_050_000),
}

MEGA_REPOS = [
    ("django/django", "django_django", 25.0),
    ("scikit-learn/scikit-learn", "scikit-learn_scikit-learn", 13.8),
]


def calc_model_cost(
    model: str,
    input_tokens: int,
    cached_tokens: int,
    output_tokens: int,
    *,
    is_cache_write: bool = False,
) -> float | None:
    pin, pcache, pout, cw, thresh, lin, lout, maxc = MODEL_RATES[model]
    if input_tokens > maxc:
        return None
    in_rate = pin * (lin if input_tokens > thresh else 1.0)
    cache_rate = pcache * (lin if input_tokens > thresh else 1.0)
    out_rate = pout * (lout if input_tokens > thresh else 1.0)
    uncached = max(0, input_tokens - cached_tokens)
    write_mult = cw if is_cache_write else 1.0
    return (
        (uncached / 1_000_000.0) * in_rate * write_mult
        + (cached_tokens / 1_000_000.0) * cache_rate
        + (output_tokens / 1_000_000.0) * out_rate
    )


def parse_ranked_paths(text: str, valid_paths: set[str]) -> list[str]:
    """Extract ordered, deduplicated file paths from model JSON or plain text."""
    candidates: list[str] = []
    # Try JSON array first
    m = re.search(r"\[[\s\S]*?\]", text)
    if m:
        try:
            arr = json.loads(m.group(0))
            if isinstance(arr, list):
                candidates.extend(str(x).strip().lstrip("./") for x in arr if isinstance(x, str))
        except json.JSONDecodeError:
            pass
    # Fallback regex for file paths
    if not candidates:
        candidates.extend(re.findall(r"[A-Za-z0-9_./-]+\.py", text))

    out: list[str] = []
    seen: set[str] = set()
    for raw in candidates:
        cleaned = raw.strip().strip("`'\"").lstrip("./")
        if cleaned in seen:
            continue
        if cleaned in valid_paths:
            seen.add(cleaned)
            out.append(cleaned)
        else:
            # Suffix match fallback if model omitted leading dir
            matches = [vp for vp in valid_paths if vp.endswith("/" + cleaned) or vp == cleaned]
            if len(matches) == 1 and matches[0] not in seen:
                seen.add(matches[0])
                out.append(matches[0])
    return out[:10]


def compute_ir_metrics(rankings: list[tuple[list[str], list[str]]]) -> dict[str, float]:
    """Compute exact MAP, NDCG@10, Recall@1, Recall@5, Recall@10."""
    n = len(rankings)
    if n == 0:
        return {"map": 0.0, "ndcg_at_10": 0.0, "recall_at_1": 0.0, "recall_at_5": 0.0, "recall_at_10": 0.0}

    ap_sum = 0.0
    ndcg_sum = 0.0
    r1_sum = 0.0
    r5_sum = 0.0
    r10_sum = 0.0

    for preds, gold_list in rankings:
        gold = set(gold_list)
        if not gold:
            continue
        # Recall@k
        r1_sum += len(gold.intersection(preds[:1])) / len(gold)
        r5_sum += len(gold.intersection(preds[:5])) / len(gold)
        r10_sum += len(gold.intersection(preds[:10])) / len(gold)
        # AP@10
        hits = 0
        prec_sum = 0.0
        for idx, p in enumerate(preds[:10], start=1):
            if p in gold:
                hits += 1
                prec_sum += hits / idx
        ap_sum += prec_sum / len(gold)
        # NDCG@10
        dcg = sum(1.0 / math.log2(idx + 1) for idx, p in enumerate(preds[:10], start=1) if p in gold)
        ideal_k = min(len(gold), 10)
        idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_k + 1))
        ndcg_sum += (dcg / idcg) if idcg > 0 else 0.0

    return {
        "map": round(ap_sum / n, 4),
        "ndcg_at_10": round(ndcg_sum / n, 4),
        "recall_at_1": round(r1_sum / n, 4),
        "recall_at_5": round(r5_sum / n, 4),
        "recall_at_10": round(r10_sum / n, 4),
    }


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(s[int(k)], 1)
    return round(s[f] + (s[c] - s[f]) * (k - f), 1)


def rank_files_bm25(bm25: BM25Index, query: str, top_chunks: int = 40) -> tuple[list[str], list[tuple[Any, float]]]:
    retrieved = bm25.search(query, top_k=top_chunks)
    seen: set[str] = set()
    ranked: list[str] = []
    for chunk, _score in retrieved:
        if chunk.path not in seen:
            seen.add(chunk.path)
            ranked.append(chunk.path)
            if len(ranked) == 10:
                break
    return ranked, retrieved[:10]


def run_mega_repo(
    api_key: str,
    repo_name: str,
    dirname: str,
    index_files_per_s: float,
    max_queries: int = 10,
    workers: int = 4,
) -> dict[str, Any]:
    repo_dir = MEGA_DIR / dirname
    issues = json.loads((MEGA_DIR / f"swebench_{dirname}.json").read_text(encoding="utf-8"))[:max_queries]

    state = load_index(repo_dir)
    assert state is not None, f"Missing index in {repo_dir}"
    slots = materialize_file_slots(state, repo_dir)
    lib_paths = [p for p in state.ordered_paths if not p.startswith("tests/") and "/tests/" not in p]
    lib_slots = {p: slots[p] for p in lib_paths if p in slots}
    valid_paths = set(lib_slots.keys())
    ast_tokens = sum(s.tokens for s in lib_slots.values())

    ctx = build_context_payload(lib_slots, lib_paths, max_tokens=3_900_000)
    print(f"\n=== [{repo_name}] {len(lib_paths)} files, {ast_tokens:,} AST tokens, {len(issues)} SWE-bench_Lite queries ===")

    # ------------------------------------------------------------------
    # 1) Local Targeted Grep / BM25 Baseline (pure lexical)
    # ------------------------------------------------------------------
    t_bm0 = time.perf_counter()
    chunks = chunks_from_file_slots(lib_slots, chunk_tokens=512, overlap_tokens=64)
    bm25 = BM25Index(chunks)
    bm25_index_s = time.perf_counter() - t_bm0

    bm25_rankings: list[tuple[list[str], list[str]]] = []
    bm25_latencies: list[float] = []
    t_bm_q0 = time.perf_counter()
    for iss in issues:
        tq = time.perf_counter()
        ranked, _ = rank_files_bm25(bm25, iss["problem_statement"])
        bm25_latencies.append((time.perf_counter() - tq) * 1000.0)
        bm25_rankings.append((ranked, iss["gold_files"]))
    bm25_wall = time.perf_counter() - t_bm_q0
    bm25_ir = compute_ir_metrics(bm25_rankings)
    print(f"  [BM25/Grep]    MAP={bm25_ir['map']:.4f} NDCG@10={bm25_ir['ndcg_at_10']:.4f} "
          f"R@1={bm25_ir['recall_at_1']:.2f} R@10={bm25_ir['recall_at_10']:.2f} P95={percentile(bm25_latencies, 95):.1f}ms")

    # ------------------------------------------------------------------
    # 2) Targeted Grep Agent (2-step tool-use loop: grep query gen -> BM25/regex -> rerank)
    #    Simulates what 1M-window models (Sol 6.2 / Opus 5.5 / Fable 5.2 / Astra 6.2) must run
    # ------------------------------------------------------------------
    def run_grep_agent_one(iss: dict) -> dict:
        c = SubQClient(api_key=api_key, model=DEFAULT_MODEL, timeout=120.0)
        try:
            t0 = time.perf_counter()
            # Step 1: Ask model for targeted grep symbols/keywords
            p1 = (
                "You are a code search agent on a large repository that does not fit in context. "
                "Given the issue below, output 5 concise grep search keywords/identifiers (space-separated, one line only).\n\n"
                f"Issue:\n{iss['problem_statement'][:2000]}"
            )
            r1 = c.create_response(p1, effort="low", use_session=False, extra={"store": False})
            # Local grep/BM25 search using model's generated keywords + issue text
            combined_query = r1.text.strip() + "\n" + iss["problem_statement"][:1500]
            _, top_chunks = rank_files_bm25(bm25, combined_query, top_chunks=40)
            snippets = render_rag_context(top_chunks)
            # Step 2: Model reads retrieved grep hits and outputs ranked top-10 file paths
            p2 = (
                "Based ONLY on the grep/BM25 code snippets retrieved below, return the top 10 most likely "
                "source file paths to inspect or patch for this issue, ordered most likely first. "
                "Reply ONLY with a JSON array of relative file path strings.\n\n"
                f"Retrieved Snippets:\n{snippets}\n=== END SNIPPETS ===\n\n"
                f"Issue:\n{iss['problem_statement'][:2000]}"
            )
            r2 = c.create_response(p2, effort="low", use_session=False, extra={"store": False})
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            preds = parse_ranked_paths(r2.text, valid_paths)
            return {
                "instance_id": iss["instance_id"],
                "gold": iss["gold_files"],
                "preds": preds,
                "latency_ms": elapsed_ms,
                "input_tokens": r1.input_tokens + r2.input_tokens,
                "cached_tokens": r1.cached_tokens + r2.cached_tokens,
                "output_tokens": r1.output_tokens + r2.output_tokens,
            }
        finally:
            c.close()

    grep_agent_results: list[dict] = []
    t_ga0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_grep_agent_one, iss) for iss in issues]
        for fut in as_completed(futs):
            grep_agent_results.append(fut.result())
    ga_wall = time.perf_counter() - t_ga0
    ga_rankings = [(r["preds"], r["gold"]) for r in grep_agent_results]
    ga_ir = compute_ir_metrics(ga_rankings)
    ga_lat = [r["latency_ms"] for r in grep_agent_results]
    ga_in = sum(r["input_tokens"] for r in grep_agent_results)
    ga_cached = sum(r["cached_tokens"] for r in grep_agent_results)
    ga_out = sum(r["output_tokens"] for r in grep_agent_results)
    ga_avg_in = ga_in / len(issues)
    ga_avg_out = ga_out / len(issues)
    ga_extrap_cost = {
        m: round(calc_model_cost(m, int(ga_avg_in), 0, int(ga_avg_out)) or 0.0, 5)
        for m in MODEL_RATES
    }
    print(f"  [Grep-Agent]   MAP={ga_ir['map']:.4f} NDCG@10={ga_ir['ndcg_at_10']:.4f} "
          f"R@1={ga_ir['recall_at_1']:.2f} R@10={ga_ir['recall_at_10']:.2f} "
          f"QPS={len(issues)/ga_wall:.2f} P95={percentile(ga_lat, 95):.0f}ms avg_in={ga_avg_in:,.0f} avg_out={ga_avg_out:,.0f}")

    # ------------------------------------------------------------------
    # 3) SubQ Full-Context AST (4M window): warm base prefix ONCE, then fan out concurrently!
    # ------------------------------------------------------------------
    warm_client = SubQClient(api_key=api_key, model=DEFAULT_MODEL, timeout=300.0, max_retries=6, backoff_base=8.0)
    try:
        print(f"  [SubQ 4M AST]  Warming {ast_tokens:,}-token base prefix...")
        warm_resp = warm_client.create_response(
            "You are subq-code-archivist holding the complete AST-stripped repository (comments removed). "
            "Acknowledge with READY.\n\n"
            f"{ctx}\n=== END CODEBASE ===",
            effort="low",
            use_session=False,
        )
        base_resp_id = warm_resp.response_id
        assert base_resp_id, "Warm turn did not return response_id"
        print(f"  [SubQ 4M AST]  Warmed base_id={base_resp_id} in={warm_resp.input_tokens:,} "
              f"cached={warm_resp.cached_tokens:,} ({warm_resp.latency_ms/1000:.1f}s)")
    finally:
        warm_client.close()

    def run_subq_ast_one(iss: dict) -> dict:
        c = SubQClient(api_key=api_key, model=DEFAULT_MODEL, timeout=240.0, max_retries=6, backoff_base=8.0)
        try:
            q = (
                "Given the GitHub issue below, return the top 10 most likely source file paths in this repository "
                "that need to be inspected or patched, ordered from most likely to least likely. "
                "Reply ONLY with a JSON array of relative file path strings.\n\n"
                f"Issue ({iss['instance_id']}):\n{iss['problem_statement'][:2500]}"
            )
            r = c.create_response(
                q,
                effort="low",
                previous_response_id=base_resp_id,
                use_session=False,
                extra={"store": False},
            )
            preds = parse_ranked_paths(r.text, valid_paths)
            return {
                "instance_id": iss["instance_id"],
                "gold": iss["gold_files"],
                "preds": preds,
                "latency_ms": r.latency_ms,
                "input_tokens": r.input_tokens,
                "cached_tokens": r.cached_tokens,
                "output_tokens": r.output_tokens,
            }
        finally:
            c.close()

    subq_results: list[dict] = []
    t_sq0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_subq_ast_one, iss) for iss in issues]
        for fut in as_completed(futs):
            res = fut.result()
            subq_results.append(res)
            hit = (res["cached_tokens"] / res["input_tokens"] * 100.0) if res["input_tokens"] else 0.0
            r1 = 1 if any(g in res["preds"][:1] for g in res["gold"]) else 0
            r10 = 1 if any(g in res["preds"][:10] for g in res["gold"]) else 0
            print(f"    {res['instance_id']:36s} R@1={r1} R@10={r10} hit={hit:5.1f}% {res['latency_ms']/1000:5.1f}s out={res['output_tokens']}")
    sq_wall = time.perf_counter() - t_sq0

    sq_rankings = [(r["preds"], r["gold"]) for r in subq_results]
    sq_ir = compute_ir_metrics(sq_rankings)
    sq_lat = [r["latency_ms"] for r in subq_results]
    sq_in = sum(r["input_tokens"] for r in subq_results)
    sq_cached = sum(r["cached_tokens"] for r in subq_results)
    sq_out = sum(r["output_tokens"] for r in subq_results)
    sq_hit_pct = round((sq_cached / sq_in * 100.0) if sq_in else 0.0, 2)
    sq_warm_cost_per_ask = sum(
        calc_model_cost("SubQ", r["input_tokens"], r["cached_tokens"], r["output_tokens"]) or 0.0
        for r in subq_results
    ) / len(subq_results)
    sq_cold_warm_cost = calc_model_cost("SubQ", warm_resp.input_tokens, warm_resp.cached_tokens, warm_resp.output_tokens) or 0.0
    sq_amortized_10_cost = (sq_cold_warm_cost + sq_warm_cost_per_ask * len(subq_results)) / len(subq_results)

    print(f"  [SubQ 4M AST]  MAP={sq_ir['map']:.4f} NDCG@10={sq_ir['ndcg_at_10']:.4f} "
          f"R@1={sq_ir['recall_at_1']:.2f} R@10={sq_ir['recall_at_10']:.2f} "
          f"QPS={len(issues)/sq_wall:.3f} P95={percentile(sq_lat, 95):.0f}ms hit={sq_hit_pct:.2f}% "
          f"warm_ask=${sq_warm_cost_per_ask:.5f} amort10=${sq_amortized_10_cost:.5f}")

    return {
        "repo": repo_name,
        "files": len(lib_paths),
        "ast_tokens": ast_tokens,
        "api_prompt_tokens": warm_resp.input_tokens,
        "queries": len(issues),
        "concurrent_workers": workers,
        "indexing_files_per_s": index_files_per_s,
        "fits_1m_models": False,
        "subq_full_ast": {
            **sq_ir,
            "qps": round(len(issues) / sq_wall, 3),
            "p50_ms": percentile(sq_lat, 50),
            "p95_ms": percentile(sq_lat, 95),
            "warm_prefix_ms": round(warm_resp.latency_ms, 1),
            "cache_hit_pct": sq_hit_pct,
            "avg_input_tokens": round(sq_in / len(issues)),
            "avg_cached_tokens": round(sq_cached / len(issues)),
            "avg_output_tokens": round(sq_out / len(issues)),
            "warm_cost_per_ask_usd": round(sq_warm_cost_per_ask, 5),
            "amortized_cost_per_ask_usd": round(sq_amortized_10_cost, 5),
        },
        "bm25_grep": {
            **bm25_ir,
            "index_time_s": round(bm25_index_s, 2),
            "qps": round(len(issues) / bm25_wall, 1),
            "p50_ms": percentile(bm25_latencies, 50),
            "p95_ms": percentile(bm25_latencies, 95),
            "cost_per_ask_usd": 0.0,
        },
        "grep_agent": {
            **ga_ir,
            "qps": round(len(issues) / ga_wall, 3),
            "p50_ms": percentile(ga_lat, 50),
            "p95_ms": percentile(ga_lat, 95),
            "avg_input_tokens": round(ga_avg_in),
            "avg_output_tokens": round(ga_avg_out),
            "extrapolated_cost_per_ask_usd": ga_extrap_cost,
        },
    }


def extrapolate_sub1m_repoqa() -> list[dict[str, Any]]:
    """Extrapolate apples-to-apples Full-AST cost per 1 ask from measured SubQ RepoQA telemetry."""
    res = json.loads((PROJECT_ROOT / "benchmarks" / "results.json").read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    for row in res["meta"]["per_repo_cache"]:
        turns = row["turns"]
        avg_in = row["prompt_tokens"] // turns
        avg_cached = row["cached_tokens"] // turns
        # Estimate avg output tokens from recorded cost_usd minus input cost
        subq_in_cost = (
            ((row["prompt_tokens"] - row["cached_tokens"]) / 1e6) * 0.10
            + (row["cached_tokens"] / 1e6) * 0.01
        )
        est_total_out = max(turns * 40, int(round(max(0.0, row["cost_usd"] - subq_in_cost) / 0.50 * 1e6)))
        avg_out = est_total_out // turns

        # Session of 10 asks: 1 cold cache-write + 9 warm (at measured hit rate, clamped to 99% for warm turns)
        warm_cached = int(avg_in * min(0.995, (row["cache_hit_pct"] / 100.0)))
        costs_warm: dict[str, float | None] = {}
        costs_session10: dict[str, float | None] = {}
        for m in MODEL_RATES:
            c_cold = calc_model_cost(m, avg_in, 0, avg_out, is_cache_write=True)
            c_warm = calc_model_cost(m, avg_in, warm_cached, avg_out, is_cache_write=False)
            costs_warm[m] = round(c_warm, 5) if c_warm is not None else None
            costs_session10[m] = round((c_cold + 9 * c_warm) / 10.0, 5) if (c_cold is not None and c_warm is not None) else None

        out.append(
            {
                "repo": row["repo"],
                "avg_prompt_tokens": avg_in,
                "measured_cache_hit_pct": row["cache_hit_pct"],
                "avg_output_tokens": avg_out,
                "warm_cost_per_ask_usd": costs_warm,
                "session10_avg_cost_per_ask_usd": costs_session10,
            }
        )
    return out


def main() -> None:
    api_key = load_subq_key()
    mega_rows: list[dict[str, Any]] = []
    for repo_name, dirname, idx_fps in MEGA_REPOS:
        mega_rows.append(run_mega_repo(api_key, repo_name, dirname, idx_fps, max_queries=10, workers=2))

    sub1m_extrap = extrapolate_sub1m_repoqa()

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "methodology": "lightonai/next-plaid API Benchmarks (MAP, NDCG@10, Recall@1/5/10, Indexing files/s, Concurrent QPS, P50/P95 ms, Cache-Hit %, Extrapolated Cost/ask)",
        "model_rates_per_1m_usd": {
            m: {
                "input": r[0],
                "cached_input": r[1],
                "output": r[2],
                "cache_write_mult": r[3],
                "long_ctx_threshold": r[4],
                "max_ctx": r[7],
            }
            for m, r in MODEL_RATES.items()
        },
        "mega_repos_over_1m": mega_rows,
        "sub1m_cost_extrapolation": sub1m_extrap,
    }

    out_path = PROJECT_ROOT / "benchmarks" / "api_benchmarks.json"
    atomic_write_json(out_path, report)
    print(f"\nSaved API Benchmarks report to {out_path}")


if __name__ == "__main__":
    main()
