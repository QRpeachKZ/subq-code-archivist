"""Controlled A/B v2 Ablation on the 6 most revealing SWE-Atlas-QnA tasks (>1.7M-2.33M AST tok).

Compares directly against recorded Arm A (SWE-2.1 solo) and Arm B v1 (old essay archivist)
in benchmarks/swe_atlas_ab.json on the exact same 6 tasks:
  - secdev/scapy #1 (ba9c2, 12 rubrics): A=6/12, B_v1=8/12
  - secdev/scapy #6 (ba9bf, 11 rubrics): A=11/11, B_v1=10/11 (missed 1 ARP warning)
  - kovidgoyal/kitty #2 (ba9f5, 7 rubrics): A=6/7, B_v1=6/7
  - kovidgoyal/kitty #3 (ba9fd, 11 rubrics): A=11/11, B_v1=10/11 (truncated output + slow)
  - kovidgoyal/kitty #5 (ba9fa, 10 rubrics): A=6/10, B_v1=6/10
  - kovidgoyal/kitty #6 (ba9eb, 9 rubrics): A=8/9, B_v1=8/9

Tests all 5 v2 improvements together (H1-H5):
  - H1: plain unwrapped output (--raw / non-TTY), compact <3,500 chars -> 0% truncation
  - H2: fast --effort low + max_output_tokens=2048
  - H3: --mode map (at start) + --mode audit --draft <tmpfile> (before final reply)
  - H4: stateless fork from pinned base_response_id (zero cross-task bloat)
  - H5: `archivist warm` keepalive before each task to eliminate 15-min KV TTL misses
"""

from __future__ import annotations

import json
import pathlib
import sqlite3
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any

from run_swe_atlas_ab import (
    AB_DIR,
    ARCHIVIST_BIN,
    PROJECT_ROOT,
    T3_DB,
    is_static_task,
    judge_criterion_minimax,
    prepare_repo_once,
    read_metrics_count,
    run_cmd,
    run_swe21_qna,
)

TARGETS = [
    ("secdev/scapy", "6905333b74f22949d97ba9c2", "#1"),
    ("secdev/scapy", "6905333b74f22949d97ba9bf", "#6"),
    ("kovidgoyal/kitty", "6905333b74f22949d97ba9f5", "#2"),
    ("kovidgoyal/kitty", "6905333b74f22949d97ba9fd", "#3"),
    ("kovidgoyal/kitty", "6905333b74f22949d97ba9fa", "#5"),
    ("kovidgoyal/kitty", "6905333b74f22949d97ba9eb", "#6"),
]

OUT_FILE = PROJECT_ROOT / "benchmarks" / "swe_atlas_v2_ablation.json"


def count_truncated_calls(title: str) -> tuple[int, int]:
    con = sqlite3.connect(str(T3_DB))
    row = con.execute(
        "SELECT thread_id FROM orchestration_v2_projection_threads WHERE title=? ORDER BY rowid DESC LIMIT 1",
        (title,),
    ).fetchone()
    if not row:
        con.close()
        return 0, 0
    tid = row[0]
    items = con.execute(
        "SELECT payload_json FROM orchestration_v2_projection_turn_items WHERE thread_id=? AND type='command_execution'",
        (tid,),
    ).fetchall()
    con.close()
    total = 0
    trunc = 0
    for (pj,) in items:
        p = json.loads(pj)
        if "archivist" in str(p.get("input") or "") and "ask" in str(p.get("input") or ""):
            total += 1
            out = str(p.get("output") or "")
            if "[Earlier output truncated]" in out or "truncated" in out.lower()[:60]:
                trunc += 1
    return total, trunc


def make_v2_prompt(question: str, draft_path: str) -> str:
    return (
        "Answer the following technical codebase question thoroughly and accurately based strictly on the repository in this directory.\n\n"
        "YOU HAVE A FAST FULL-AST CODE ARCHIVIST CLI TOOL (PRE-INDEXED & HOT IN 4M CONTEXT, PLAIN OUTPUT <=3.5K CHARS):\n"
        "Follow this exact 3-step workflow to be BOTH faster and more complete than blind grep:\n"
        "1. MAP (1 fast call, ~20-40s): Run ONE compact symbol/call-path map query first:\n"
        f"   `{ARCHIVIST_BIN} ask \"<concise summary of what paths/symbols/constants/edge-cases to map>\" --repo . --mode map`\n"
        "2. VERIFY LOCALLY: Open ONLY the exact files/symbols from the map (plus any sibling files you discover) to read exact lines, constants, warning/log messages, and verbatim snippets. Do NOT waste steps grepping blindly.\n"
        "3. GAP-AUDIT BEFORE FINALIZING (1 fast call, ~20-40s): Save your thorough draft answer to "
        f"`{draft_path}`, then run:\n"
        f"   `{ARCHIVIST_BIN} ask \"<short question topic>\" --repo . --mode audit --draft {draft_path}`\n"
        "   If the audit reports any MISSING fact/warning/wire-field/caller or INCORRECT value, verify it in the local source and fold it into your final answer! Delete the temp draft file when done.\n"
        "- Do NOT shorten your final answer — write a complete, detailed, source-backed answer with exact paths, symbols, constants, and verbatim snippets.\n"
        "- Do NOT modify any repository source files and do NOT touch `.archivist/`.\n\n"
        f"Question:\n{question}"
    )


def main() -> None:
    atlas = {t["task_id"]: t for t in json.loads((AB_DIR / "swe_atlas_qna_aa.json").read_text(encoding="utf-8"))}
    v1_data = {r["task_id"]: r for r in json.loads((PROJECT_ROOT / "benchmarks" / "swe_atlas_ab.json").read_text(encoding="utf-8"))["tasks"]}

    existing: dict[str, dict] = {}
    if OUT_FILE.exists():
        try:
            for r in json.loads(OUT_FILE.read_text(encoding="utf-8")).get("tasks", []):
                existing[r["task_id"]] = r
        except Exception:
            pass
    results = list(existing.values())

    warmed_repos: set[str] = set()
    for idx, (repo_slug, tid, label) in enumerate(TARGETS, 1):
        if tid in existing:
            print(f"[{idx}/{len(TARGETS)}] {repo_slug} {label} ({tid}) — already done, skipping.")
            continue
        task = atlas[tid]
        v1 = v1_data[tid]
        safe = repo_slug.replace("/", "_")
        dir_b = AB_DIR / f"atlas_{safe}_arm_b_v2"
        prepare_repo_once(repo_slug, task["repository_base_commit"], dir_b)

        # H5: keepalive / cold-warm before EVERY task so KV prefix is guaranteed HOT (no 15-min TTL miss!)
        warm_cmd = [ARCHIVIST_BIN, "warm", str(dir_b), "--json"]
        if repo_slug not in warmed_repos and not (dir_b / ".archivist" / "index.json").exists():
            warm_cmd.append("--force")
        r_warm = run_cmd(warm_cmd, timeout=420)
        assert r_warm.returncode == 0, f"warm failed for {repo_slug}: {r_warm.stderr}"
        w_info = json.loads(r_warm.stdout)
        warmed_repos.add(repo_slug)
        print(
            f"\n[{idx}/{len(TARGETS)}] {repo_slug} {label} ({tid}) | warm={w_info['action']} "
            f"hit={w_info['cache_hit_pct']:.1f}% tok={w_info['prompt_tokens']:,} ({w_info['latency_ms']/1000:.1f}s)",
            flush=True,
        )

        draft_path = str(pathlib.Path(tempfile.gettempdir()) / f"archivist_draft_{tid[-6:]}.md")
        prompt_v2 = make_v2_prompt(task["prompt"], draft_path)
        title = f"Atlas-B-v2 {repo_slug} {label}"

        before_m = len(read_metrics_count(dir_b))
        res_v2 = run_swe21_qna(dir_b, title, prompt_v2, timeout=2400)
        after_m = read_metrics_count(dir_b)
        task_calls = after_m[before_m:]

        # Clean up any stray draft or working-tree artifacts
        pathlib.Path(draft_path).unlink(missing_ok=True)
        dirty = bool(run_cmd(["git", "-C", str(dir_b), "status", "--porcelain"]).stdout.strip())
        if dirty:
            run_cmd(["git", "-C", str(dir_b), "checkout", "--force", "--quiet", "HEAD"])
            run_cmd(["git", "-C", str(dir_b), "clean", "-fdq", "-e", ".archivist"])

        rubrics = json.loads(task["rubric"])
        with ThreadPoolExecutor(max_workers=6) as jpool:
            fg = [jpool.submit(judge_criterion_minimax, task["prompt"], res_v2["reply"], rb["title"], rb["annotations"]["type"]) for rb in rubrics]
            grades_v2 = [f.result() for f in fg]

        pv2 = sum(1 for g in grades_v2 if g["passed"])
        resolved_v2 = (pv2 == len(rubrics)) and not dirty
        tot_cli, trunc_cli = count_truncated_calls(title)

        row = {
            "task_id": tid,
            "repo": repo_slug,
            "label": label,
            "category": task["category"],
            "rubric_count": len(rubrics),
            "baseline_arm_a": {
                "rubrics_passed": v1["arm_a"]["rubrics_passed"],
                "resolved": v1["arm_a"]["resolved"],
                "elapsed_s": v1["arm_a"]["elapsed_s"],
                "answer_len": v1["arm_a"]["answer_len"],
            },
            "old_arm_b_v1": {
                "rubrics_passed": v1["arm_b"]["rubrics_passed"],
                "resolved": v1["arm_b"]["resolved"],
                "elapsed_s": v1["arm_b"]["elapsed_s"],
                "answer_len": v1["arm_b"]["answer_len"],
            },
            "new_arm_b_v2": {
                "thread_id": res_v2["thread_id"],
                "elapsed_s": res_v2["elapsed_s"],
                "answer_len": len(res_v2["reply"]),
                "dirty_repo": dirty,
                "rubrics_passed": pv2,
                "resolved": resolved_v2,
                "cli_calls_seen": tot_cli,
                "cli_calls_truncated": trunc_cli,
                "grades": grades_v2,
                "agent_archivist_calls": [
                    {
                        "strategy": c.get("strategy"),
                        "input_tokens": c.get("input_tokens"),
                        "cached_tokens": c.get("cached_tokens"),
                        "cache_hit_pct": c.get("cache_hit_pct"),
                        "output_tokens": c.get("output_tokens"),
                        "reasoning_tokens": c.get("reasoning_tokens"),
                        "latency_ms": c.get("latency_ms"),
                        "cost_usd": c.get("cost_usd"),
                    }
                    for c in task_calls
                ],
            },
        }
        results.append(row)

        # Compute live summary
        n = len(results)
        tot_r = sum(r["rubric_count"] for r in results)
        all_v2_calls = [c for r in results for c in r["new_arm_b_v2"]["agent_archivist_calls"]]
        tin = sum(c.get("input_tokens", 0) for c in all_v2_calls)
        tca = sum(c.get("cached_tokens", 0) for c in all_v2_calls)
        summary = {
            "completed": n,
            "arm_a_resolved": sum(1 for r in results if r["baseline_arm_a"]["resolved"]),
            "arm_b_v1_resolved": sum(1 for r in results if r["old_arm_b_v1"]["resolved"]),
            "arm_b_v2_resolved": sum(1 for r in results if r["new_arm_b_v2"]["resolved"]),
            "arm_a_rubrics": f"{sum(r['baseline_arm_a']['rubrics_passed'] for r in results)}/{tot_r}",
            "arm_b_v1_rubrics": f"{sum(r['old_arm_b_v1']['rubrics_passed'] for r in results)}/{tot_r}",
            "arm_b_v2_rubrics": f"{sum(r['new_arm_b_v2']['rubrics_passed'] for r in results)}/{tot_r}",
            "avg_time_arm_a_s": round(sum(r["baseline_arm_a"]["elapsed_s"] for r in results) / n, 1),
            "avg_time_arm_b_v1_s": round(sum(r["old_arm_b_v1"]["elapsed_s"] for r in results) / n, 1),
            "avg_time_arm_b_v2_s": round(sum(r["new_arm_b_v2"]["elapsed_s"] for r in results) / n, 1),
            "v2_total_calls": len(all_v2_calls),
            "v2_truncated_calls": sum(r["new_arm_b_v2"]["cli_calls_truncated"] for r in results),
            "v2_cache_hit_pct": round(tca / tin * 100.0, 2) if tin else 0.0,
            "v2_avg_call_latency_s": round(sum(c.get("latency_ms", 0) for c in all_v2_calls) / len(all_v2_calls) / 1000.0, 1) if all_v2_calls else 0.0,
            "v2_total_cost_usd": round(sum(c.get("cost_usd", 0.0) for c in all_v2_calls), 5),
        }
        OUT_FILE.write_text(
            json.dumps({"generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"), "summary": summary, "tasks": results}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(
            f"  => {repo_slug} {label}: "
            f"A={v1['arm_a']['rubrics_passed']}/{len(rubrics)} ({v1['arm_a']['elapsed_s']:.0f}s) | "
            f"B_v1={v1['arm_b']['rubrics_passed']}/{len(rubrics)} ({v1['arm_b']['elapsed_s']:.0f}s) | "
            f"B_v2={pv2}/{len(rubrics)} ({'PASS' if resolved_v2 else 'FAIL'}, {res_v2['elapsed_s']:.0f}s, calls={len(task_calls)}, trunc={trunc_cli})",
            flush=True,
        )

    print("\n=== V2 ABLATION FINAL SUMMARY ===")
    print(json.dumps(json.loads(OUT_FILE.read_text())["summary"], indent=2))


if __name__ == "__main__":
    main()
