"""Head-to-head benchmark: Local NextPlaid/ColGREP v1.8.5 vs SubQ Full-AST (subq-code-archivist)
on the EXACT SAME repositories, commits, queries, and IR metrics (WARM-ONLY p50/p95).

Part A — Semble Benchmark (ColGREP's own public benchmark, 5 languages x 20 queries = 100 queries):
  - pydantic (Python), axios (JS), gin (Go), tokio (Rust), jackson-databind (Java)
  - Exact pinned commits & ground-truth annotations from MinishLab/semble
  - Exact Semble file-level NDCG@10 + MAP + Recall@1 / Recall@5 / Recall@10

Part B — >1M AST Mega-Repos (SWE-bench_Lite, 2 repos x 10 issues = 20 queries):
  - django/django (django/, 963 files, 1.27M API tokens)
  - scikit-learn/scikit-learn (sklearn/, 770 files, 2.29M API tokens)
  - Runs real local ColGREP v1.8.5 on the exact same trees & issues and compares against
    our measured SubQ Full-AST results from benchmarks/api_benchmarks.json.

Strict warm-only latency rule:
  - ColGREP: colgrep init + 1 discarded warm-up search query -> p50/p95 computed ONLY on warm calls.
  - SubQ Full-AST: Turn 0 cold prefix warm-up (excluded) -> p50/p95 computed ONLY on warm cached calls.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from subq_archivist.cache_optimizer import build_context_payload
from subq_archivist.indexer import atomic_write_json, build_or_sync_index_with_state, materialize_file_slots
from subq_archivist.subq_client import DEFAULT_MODEL, SubQClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
COLGREP_BIN = Path("/home/grokbot/.hermes/cache/scratch/colgrep-bin/colgrep")
SEMBLE_DIR = Path("/home/grokbot/.hermes/cache/scratch/semble")
SEMBLE_REPOS_DIR = Path("/home/grokbot/.hermes/cache/scratch/semble-repos")
MEGA_DIR = Path("/home/grokbot/.hermes/cache/scratch/bench-repos-1m")

SEMBLE_TARGETS = ["pydantic", "axios", "gin", "tokio", "jackson-databind"]

# Published Nov/Dec 2026 rates ($/1M: in, cached, out, cw_mult, thresh, lin, lout, max_ctx)
MODEL_RATES: dict[str, tuple[float, float, float, float, int, float, float, int]] = {
    "SubQ": (0.10, 0.01, 0.50, 1.00, 4_000_000, 1.0, 1.0, 4_000_000),
    "Sol 6.2": (2.00, 0.10, 10.00, 1.25, 272_000, 2.0, 1.5, 1_050_000),
    "Opus 5.5": (4.00, 0.20, 20.00, 1.25, 1_000_000, 1.0, 1.0, 1_000_000),
    "Fable 5.2": (8.00, 0.20, 40.00, 1.25, 1_000_000, 1.0, 1.0, 1_000_000),
    "Astra 6.2": (8.00, 0.40, 40.00, 1.25, 272_000, 2.0, 1.5, 1_050_000),
}


def load_subq_key() -> str:
    if os.environ.get("SUBQ_API_KEY"):
        return os.environ["SUBQ_API_KEY"]
    env_file = Path.home() / ".hermes" / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("HERMES_PROVIDER_SUBQ_1C82EEF8_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("SUBQ_API_KEY not found")


def calc_cost(model: str, inp: int, cached: int, out: int) -> float | None:
    pin, pcache, pout, _cw, thresh, lin, lout, maxc = MODEL_RATES[model]
    if inp > maxc:
        return None
    in_r = pin * (lin if inp > thresh else 1.0)
    ca_r = pcache * (lin if inp > thresh else 1.0)
    out_r = pout * (lout if inp > thresh else 1.0)
    return ((max(0, inp - cached) / 1e6) * in_r) + ((cached / 1e6) * ca_r) + ((out / 1e6) * out_r)


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (pct / 100.0)
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return round(s[int(k)], 1)
    return round(s[f] + (s[c] - s[f]) * (k - f), 1)


def normalize_rel_path(fp: str, repo_root: Path, bench_root: Path) -> str:
    p = Path(fp)
    if p.is_absolute():
        for base in (repo_root, bench_root):
            try:
                return p.relative_to(base).as_posix()
            except ValueError:
                pass
    return fp.replace("\\", "/").lstrip("./")


def path_matches(pred: str, target: str) -> bool:
    p = pred.replace("\\", "/").lstrip("./")
    t = target.replace("\\", "/").lstrip("./")
    return p == t or p.endswith("/" + t) or t.endswith("/" + p)


def compute_semble_metrics(rankings: list[tuple[list[str], list[str]]]) -> dict[str, float]:
    """Exact Semble file-level NDCG@10 + MAP + Recall@1 / Recall@5 / Recall@10."""
    n = len(rankings)
    if n == 0:
        return {"map": 0.0, "ndcg_at_10": 0.0, "recall_at_1": 0.0, "recall_at_5": 0.0, "recall_at_10": 0.0}

    ap_sum = ndcg_sum = r1_sum = r5_sum = r10_sum = 0.0
    for preds, targets in rankings:
        uniq_targets = list(dict.fromkeys(targets))
        if not uniq_targets:
            continue
        ranks: list[int] = []
        for t in uniq_targets:
            for idx, p in enumerate(preds[:10], start=1):
                if path_matches(p, t):
                    ranks.append(idx)
                    break
        # Deduplicate rank positions in case two targets map to same file
        hit_ranks = sorted(set(ranks))
        n_rel = len(uniq_targets)
        r1_sum += sum(1 for r in ranks if r <= 1) / n_rel
        r5_sum += sum(1 for r in ranks if r <= 5) / n_rel
        r10_sum += sum(1 for r in ranks if r <= 10) / n_rel

        # Exact Semble ndcg_at_k
        rels = [0] * 10
        for r in hit_ranks:
            if 1 <= r <= 10:
                rels[r - 1] = 1
        dcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(rels))
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(10, n_rel)))
        ndcg_sum += (dcg / idcg) if idcg > 0 else 0.0

        # AP@10
        hits = 0
        prec_sum = 0.0
        for idx, p in enumerate(preds[:10], start=1):
            if any(path_matches(p, t) for t in uniq_targets):
                hits += 1
                prec_sum += hits / idx
        ap_sum += prec_sum / n_rel

    return {
        "map": round(ap_sum / n, 4),
        "ndcg_at_10": round(ndcg_sum / n, 4),
        "recall_at_1": round(r1_sum / n, 4),
        "recall_at_5": round(r5_sum / n, 4),
        "recall_at_10": round(r10_sum / n, 4),
    }


def colgrep_init_and_query(
    search_dir: Path,
    repo_root: Path,
    queries: list[tuple[str, list[str]]],
    *,
    top_k: int = 10,
) -> dict[str, Any]:
    """Index with real ColGREP v1.8.5, discard 1 warm-up query, then score warm queries."""
    subprocess.run([str(COLGREP_BIN), "clear", str(search_dir)], capture_output=True, timeout=60)
    t0 = time.perf_counter()
    init_proc = subprocess.run(
        [str(COLGREP_BIN), "init", "--force-cpu", "-y", str(search_dir)],
        capture_output=True,
        text=True,
        timeout=900,
    )
    index_ms = (time.perf_counter() - t0) * 1000.0
    if init_proc.returncode != 0:
        raise RuntimeError(f"colgrep init failed on {search_dir}: {init_proc.stderr}")

    def run_one(q: str) -> tuple[list[str], float]:
        # Truncate very long SWE-bench issue queries slightly if needed so argv/tokenizer stays clean
        clean_q = " ".join(q.split())[:1500]
        tq = time.perf_counter()
        proc = subprocess.run(
            [str(COLGREP_BIN), "--force-cpu", "--code-only", "--json", "-k", str(top_k * 3), clean_q, str(search_dir)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        ms = (time.perf_counter() - tq) * 1000.0
        if proc.returncode != 0 or not proc.stdout.strip():
            return [], ms
        try:
            items = json.loads(proc.stdout)
        except json.JSONDecodeError:
            return [], ms
        files: list[str] = []
        seen: set[str] = set()
        for it in items:
            raw_f = (it.get("unit") or {}).get("file") or it.get("file") or ""
            if not raw_f:
                continue
            rel = normalize_rel_path(raw_f, repo_root, search_dir)
            if rel not in seen:
                seen.add(rel)
                files.append(rel)
                if len(files) == top_k:
                    break
        return files, ms

    # Warm-up call (EXCLUDED from p50/p95!)
    _ = run_one("main entry point initialization configuration")

    rankings: list[tuple[list[str], list[str]]] = []
    warm_latencies: list[float] = []
    t_wall0 = time.perf_counter()
    for q_text, targets in queries:
        preds, ms = run_one(q_text)
        warm_latencies.append(ms)
        rankings.append((preds, targets))
    wall_s = time.perf_counter() - t_wall0

    ir = compute_semble_metrics(rankings)
    return {
        **ir,
        "index_ms": round(index_ms, 1),
        "warm_p50_ms": percentile(warm_latencies, 50),
        "warm_p95_ms": percentile(warm_latencies, 95),
        "qps": round(len(queries) / wall_s, 2) if wall_s > 0 else 0.0,
        "cost_per_ask_usd": 0.0,
    }


def parse_ranked_paths(text: str, valid_paths: set[str]) -> list[str]:
    candidates: list[str] = []
    m = re.search(r"\[[\s\S]*?\]", text)
    if m:
        try:
            arr = json.loads(m.group(0))
            if isinstance(arr, list):
                candidates.extend(str(x).strip().lstrip("./") for x in arr if isinstance(x, str))
        except json.JSONDecodeError:
            pass
    if not candidates:
        candidates.extend(re.findall(r"[A-Za-z0-9_./-]+\.[A-Za-z0-9]+", text))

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
            matches = [vp for vp in valid_paths if path_matches(vp, cleaned)]
            if len(matches) == 1 and matches[0] not in seen:
                seen.add(matches[0])
                out.append(matches[0])
    return out[:10]


def run_subq_on_semble_repo(
    api_key: str,
    repo_root: Path,
    search_dir: Path,
    queries: list[tuple[str, list[str]]],
    *,
    workers: int = 2,
) -> dict[str, Any]:
    t_idx0 = time.perf_counter()
    state, _ = build_or_sync_index_with_state(search_dir)
    index_ms = (time.perf_counter() - t_idx0) * 1000.0
    slots = materialize_file_slots(state, search_dir)

    # Map relative paths to repo_root-relative paths so they match Semble annotations directly
    prefix_rel = search_dir.relative_to(repo_root).as_posix()
    mapped_slots = {}
    mapped_order = []
    for p in state.ordered_paths:
        if p not in slots:
            continue
        full_rel = f"{prefix_rel}/{p}" if prefix_rel and prefix_rel != "." else p
        slot = slots[p]
        mapped_slots[full_rel] = type(slot)(
            path=full_rel,
            code_sha256=slot.code_sha256,
            tokens=slot.tokens,
            volatility=slot.volatility,
            content=slot.content,
            language=slot.language,
        )
        mapped_order.append(full_rel)

    valid_paths = set(mapped_order)
    ast_tokens = sum(s.tokens for s in mapped_slots.values())
    ctx = build_context_payload(mapped_slots, mapped_order, max_tokens=3_900_000)

    # Turn 0 cold prefix warm-up (EXCLUDED from warm p50/p95!)
    warm_client = SubQClient(api_key=api_key, model=DEFAULT_MODEL, timeout=240.0, max_retries=6, backoff_base=8.0)
    try:
        warm_resp = warm_client.create_response(
            "You are subq-code-archivist holding the complete AST-stripped codebase (comments removed). "
            "Acknowledge with READY.\n\n"
            f"{ctx}\n=== END CODEBASE ===",
            effort="low",
            use_session=False,
        )
        base_id = warm_resp.response_id
        assert base_id, "Warm turn did not return response_id"
    finally:
        warm_client.close()

    def run_one(item: tuple[str, list[str]]) -> dict[str, Any]:
        q_text, targets = item
        c = SubQClient(api_key=api_key, model=DEFAULT_MODEL, timeout=180.0, max_retries=6, backoff_base=8.0)
        try:
            prompt = (
                "Find the top 10 source files in this repository most relevant to the query below, "
                "ordered from most relevant to least relevant. "
                "Reply ONLY with a JSON array of exact relative file path strings from the codebase.\n\n"
                f"Query: {q_text}"
            )
            r = c.create_response(
                prompt,
                effort="low",
                previous_response_id=base_id,
                use_session=False,
                extra={"store": False},
            )
            preds = parse_ranked_paths(r.text, valid_paths)
            return {
                "preds": preds,
                "targets": targets,
                "latency_ms": r.latency_ms,
                "input_tokens": r.input_tokens,
                "cached_tokens": r.cached_tokens,
                "output_tokens": r.output_tokens,
            }
        finally:
            c.close()

    results: list[dict[str, Any]] = []
    t_wall0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_one, q) for q in queries]
        for fut in as_completed(futs):
            results.append(fut.result())
    wall_s = time.perf_counter() - t_wall0

    rankings = [(r["preds"], r["targets"]) for r in results]
    ir = compute_semble_metrics(rankings)
    warm_lats = [r["latency_ms"] for r in results]
    tot_in = sum(r["input_tokens"] for r in results)
    tot_cached = sum(r["cached_tokens"] for r in results)
    tot_out = sum(r["output_tokens"] for r in results)
    avg_in = tot_in // len(results)
    avg_cached = tot_cached // len(results)
    avg_out = tot_out // len(results)
    hit_pct = round((tot_cached / tot_in * 100.0) if tot_in else 0.0, 2)

    extrap_warm_cost: dict[str, float | None] = {}
    for m in MODEL_RATES:
        val = calc_cost(m, avg_in, avg_cached, avg_out)
        extrap_warm_cost[m] = round(val, 5) if val is not None else None

    return {
        **ir,
        "files": len(mapped_order),
        "ast_tokens": ast_tokens,
        "api_prompt_tokens": warm_resp.input_tokens,
        "index_ms": round(index_ms, 1),
        "cold_warm_prefix_ms": round(warm_resp.latency_ms, 1),
        "warm_p50_ms": percentile(warm_lats, 50),
        "warm_p95_ms": percentile(warm_lats, 95),
        "qps": round(len(queries) / wall_s, 3) if wall_s > 0 else 0.0,
        "cache_hit_pct": hit_pct,
        "avg_input_tokens": avg_in,
        "avg_cached_tokens": avg_cached,
        "avg_output_tokens": avg_out,
        "warm_cost_per_ask_usd": extrap_warm_cost,
    }


def _target_path(entry: Any) -> str:
    if isinstance(entry, dict):
        return str(entry.get("path") or entry.get("file") or "")
    return str(entry)


def main() -> None:
    api_key = load_subq_key()
    repo_specs = {r["name"]: r for r in json.loads((SEMBLE_DIR / "benchmarks" / "repos.json").read_text())}

    # ------------------------------------------------------------------
    # PART A: 5 Official Semble Repositories (100 queries, same commits)
    # ------------------------------------------------------------------
    semble_rows: list[dict[str, Any]] = []
    for name in SEMBLE_TARGETS:
        spec = repo_specs[name]
        repo_root = SEMBLE_REPOS_DIR / name
        bench_sub = spec.get("benchmark_root", "")
        search_dir = (repo_root / bench_sub) if bench_sub else repo_root
        ann = json.loads((SEMBLE_DIR / "benchmarks" / "annotations" / f"{name}.json").read_text())
        queries = [
            (
                item["query"],
                [_target_path(t) for t in (list(item.get("relevant", [])) + list(item.get("secondary", []))) if _target_path(t)],
            )
            for item in ann
        ]

        print(f"\n=== [Semble: {name} ({spec['language']})] {len(queries)} queries ===")
        cg = colgrep_init_and_query(search_dir, repo_root, queries, top_k=10)
        print(f"  ColGREP v1.8.5 : NDCG@10={cg['ndcg_at_10']:.4f} MAP={cg['map']:.4f} R@1={cg['recall_at_1']:.2f} "
              f"R@5={cg['recall_at_5']:.2f} R@10={cg['recall_at_10']:.2f} warm_p50={cg['warm_p50_ms']:.0f}ms warm_p95={cg['warm_p95_ms']:.0f}ms idx={cg['index_ms']:.0f}ms")

        sq = run_subq_on_semble_repo(api_key, repo_root, search_dir, queries, workers=2)
        print(f"  SubQ Full-AST  : NDCG@10={sq['ndcg_at_10']:.4f} MAP={sq['map']:.4f} R@1={sq['recall_at_1']:.2f} "
              f"R@5={sq['recall_at_5']:.2f} R@10={sq['recall_at_10']:.2f} hit={sq['cache_hit_pct']:.2f}% "
              f"warm_p50={sq['warm_p50_ms']:.0f}ms warm_p95={sq['warm_p95_ms']:.0f}ms tok={sq['api_prompt_tokens']:,} ask=${sq['warm_cost_per_ask_usd']['SubQ']:.5f}")

        semble_rows.append(
            {
                "repo": name,
                "language": spec["language"],
                "revision": spec["revision"][:10],
                "queries": len(queries),
                "colgrep_v185": cg,
                "subq_full_ast": sq,
            }
        )

    # ------------------------------------------------------------------
    # PART B: Real ColGREP v1.8.5 on our 2 >1M AST Mega-Repos (SWE-bench_Lite)
    # ------------------------------------------------------------------
    api_bench = json.loads((PROJECT_ROOT / "benchmarks" / "api_benchmarks.json").read_text())
    mega_map = {row["repo"]: row for row in api_bench["mega_repos_over_1m"]}
    mega_rows: list[dict[str, Any]] = []

    for repo_name, dirname, subdir in [
        ("django/django", "django_django", "django"),
        ("scikit-learn/scikit-learn", "scikit-learn_scikit-learn", "sklearn"),
    ]:
        repo_root = MEGA_DIR / dirname
        search_dir = repo_root / subdir
        issues = json.loads((MEGA_DIR / f"swebench_{dirname}.json").read_text())[:10]
        queries = [(iss["problem_statement"], iss["gold_files"]) for iss in issues]

        print(f"\n=== [Mega >1M: {repo_name}] {len(queries)} SWE-bench_Lite queries ===")
        cg = colgrep_init_and_query(search_dir, repo_root, queries, top_k=10)
        sq = mega_map[repo_name]["subq_full_ast"]
        print(f"  ColGREP v1.8.5 : NDCG@10={cg['ndcg_at_10']:.4f} MAP={cg['map']:.4f} R@1={cg['recall_at_1']:.2f} "
              f"R@5={cg['recall_at_5']:.2f} R@10={cg['recall_at_10']:.2f} warm_p50={cg['warm_p50_ms']:.0f}ms warm_p95={cg['warm_p95_ms']:.0f}ms idx={cg['index_ms']:.0f}ms")
        print(f"  SubQ Full-AST  : NDCG@10={sq['ndcg_at_10']:.4f} MAP={sq['map']:.4f} R@1={sq['recall_at_1']:.2f} "
              f"R@5={sq['recall_at_5']:.2f} R@10={sq['recall_at_10']:.2f} hit={sq['cache_hit_pct']:.2f}% "
              f"warm_p50={sq['p50_ms']:.0f}ms warm_p95={sq['p95_ms']:.0f}ms ask=${sq['warm_cost_per_ask_usd']:.5f}")

        mega_rows.append(
            {
                "repo": repo_name,
                "files": mega_map[repo_name]["files"],
                "api_prompt_tokens": mega_map[repo_name]["api_prompt_tokens"],
                "queries": len(queries),
                "colgrep_v185": cg,
                "subq_full_ast": {
                    "map": sq["map"],
                    "ndcg_at_10": sq["ndcg_at_10"],
                    "recall_at_1": sq["recall_at_1"],
                    "recall_at_5": sq["recall_at_5"],
                    "recall_at_10": sq["recall_at_10"],
                    "warm_p50_ms": sq["p50_ms"],
                    "warm_p95_ms": sq["p95_ms"],
                    "cache_hit_pct": sq["cache_hit_pct"],
                    "warm_cost_per_ask_usd": sq["warm_cost_per_ask_usd"],
                },
            }
        )

    out_path = PROJECT_ROOT / "benchmarks" / "colgrep_head_to_head.json"
    atomic_write_json(
        out_path,
        {
            "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "colgrep_version": "1.8.5 (LateOn-Code-edge, local CPU)",
            "subq_model": DEFAULT_MODEL,
            "latency_note": "Strictly WARM-ONLY p50/p95: cold indexing and first warm-up query/prefix excluded for both ColGREP and SubQ.",
            "semble_head_to_head": semble_rows,
            "mega_over_1m_head_to_head": mega_rows,
        },
    )
    print(f"\nSaved head-to-head report to {out_path}")


if __name__ == "__main__":
    main()
