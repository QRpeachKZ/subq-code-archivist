"""Full A/B Benchmark Runner for SWE-Atlas-QnA-AA with opencode-go/minimax-m4 LLM-Judge.

Compares on identical pinned commits (official ArtificialAnalysis/SWE-Atlas-QnA-AA):
- Arm A: SWE-2.1 (acpRegistry_devin / swe-2-1-medium) solo — calibrates our local MiniMax M4
  judge against Cognition's published SWE-2.1 SWE-Atlas QA score (71.0).
- Arm B: SWE-2.1 + subq-code-archivist CLI tool (pre-indexed full AST, 1 pre-warm per repo
  since all tasks per repo share the exact same pinned commit -> ~99.9% KV cache hit!).

Judge: opencode-go/minimax-m4 using the official Artificial Analysis rubric_evaluation_config.yaml
prompt (independent binary YES/NO + verbatim evidence per criterion; polarity applied for
positive/negative verifiers; Task Resolve Rate = 1.0 iff all must-have rubrics pass).

Extrapolates calibrated Arm B score onto Cognition's published scale alongside Opus 5.5 (77.4)
and Sol 6.2 (61.3).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
import sqlite3
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any

PROJECT_ROOT = pathlib.Path("/home/grokbot/work/subq-code-archivist")
AB_DIR = pathlib.Path("/home/grokbot/.hermes/cache/scratch/ab_bench")
ARCHIVIST_BIN = "/home/grokbot/.hermes/cache/scratch/bin/archivist"
T3_BIN = "/home/grokbot/.local/bin/t3"
OPENCODE_BIN = "/home/grokbot/.local/bin/opencode"
T3_DB = pathlib.Path("/home/grokbot/.t3/userdata/statev2.sqlite")

# Published Cognition / Artificial Analysis SWE-Atlas QA scores (Nov 2026)
PUBLISHED_SCORES = {
    "SWE-2.1": 71.0,
    "Opus 5.5": 77.4,
    "Sol 6.2": 61.3,
}

RUNTIME_KEYWORDS = (
    "test execution output",
    "captured output",
    "shows output",
    "=== run",
    "command output",
    "runtime output",
    "exit code",
    "stdout",
)

ATLAS_JUDGE_SYSTEM = """# Instructions

You are an expert evaluator of responses about real-world Software Engineering related prompts. Given a prompt, a generated response (text/code/other artifacts), and a rubric criterion created by experts, grade whether the response satisfies the rubric criterion statement ("YES") or fails to satisfy it ("NO").

Return ONLY a valid JSON object with fields in this exact order: "reason", "evidence", "verdict".
- "reason": string explaining why the response does or does not meet the criterion.
- "evidence": list of up to 3 short verbatim quotes from the response supporting the reason (empty list if never mentioned).
- "verdict": "YES" or "NO". If a criterion has multiple checks, ALL must be met for "YES".

Grading Logic:
- YES = the behavior/condition described in rubric_statement IS present in the response.
- NO = the behavior/condition described in rubric_statement IS NOT present in the response.
- Focus on underlying technical understanding, not exact wording (semantic equivalence).
- If rubric_statement lists examples ("such as", "including", "like"), covering one valid example suffices.
"""


def run_cmd(
    cmd: list[str],
    *,
    cwd: pathlib.Path | None = None,
    input_text: str | None = None,
    timeout: int = 720,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        input=input_text,
        text=True,
        capture_output=True,
        timeout=timeout,
    )


def ensure_t3_project(path: pathlib.Path) -> None:
    run_cmd([T3_BIN, "project", "add", str(path)], timeout=30)


def fetch_latest_reply_sqlite(workdir: pathlib.Path, extra_wait_s: int = 120) -> tuple[str | None, str, str]:
    deadline = time.time() + extra_wait_s
    tid = None
    status = "unknown"
    while time.time() < deadline:
        lst = run_cmd([T3_BIN, "thread", "list", "--project", str(workdir)], timeout=20).stdout.strip().splitlines()
        if lst:
            parts = lst[0].split()
            tid = parts[0]
            status = parts[1] if len(parts) > 1 else "unknown"
            if status in ("completed", "failed"):
                break
        time.sleep(5)
    reply = ""
    if tid and T3_DB.exists():
        con = sqlite3.connect(str(T3_DB))
        rows = con.execute(
            "SELECT payload_json FROM orchestration_v2_projection_turn_items "
            "WHERE thread_id=? AND type='assistant_message' ORDER BY rowid DESC LIMIT 1",
            (tid,),
        ).fetchall()
        con.close()
        if rows:
            p = json.loads(rows[0][0])
            reply = p.get("text") or p.get("content") or ""
    return tid, status, reply


def run_swe21_qna(workdir: pathlib.Path, title: str, prompt: str, timeout: int = 2400) -> dict[str, Any]:
    ensure_t3_project(workdir)
    t0 = time.perf_counter()
    try:
        proc = run_cmd(
            [
                T3_BIN, "thread", "start", str(workdir), "-",
                "--title", title,
                "--provider", "acpRegistry_devin",
                "--model", "swe-2-1-medium",
                "--wait", "--json",
            ],
            input_text=prompt,
            timeout=timeout,
        )
        elapsed_s = round(time.perf_counter() - t0, 2)
        parsed = json.loads(proc.stdout) if proc.stdout.strip().startswith("{") else {}
        reply = parsed.get("reply") or ""
        if not reply:
            _, _, reply = fetch_latest_reply_sqlite(workdir, extra_wait_s=15)
        return {
            "elapsed_s": elapsed_s,
            "thread_id": parsed.get("threadId"),
            "status": parsed.get("status") or "completed",
            "reply": reply,
        }
    except subprocess.TimeoutExpired:
        tid, status, reply = fetch_latest_reply_sqlite(workdir, extra_wait_s=90)
        return {
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "thread_id": tid,
            "status": status,
            "reply": reply,
        }


def prepare_repo_once(repo_slug: str, base_commit: str, target_dir: pathlib.Path) -> None:
    if target_dir.exists() and (target_dir / ".git").exists():
        head = run_cmd(["git", "-C", str(target_dir), "rev-parse", "HEAD"], timeout=15).stdout.strip()
        if head.startswith(base_commit[:10]):
            return
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/{repo_slug}.git"
    run_cmd(["git", "init", str(target_dir)], timeout=30)
    run_cmd(["git", "-C", str(target_dir), "remote", "add", "origin", url], timeout=30)
    r = run_cmd(["git", "-C", str(target_dir), "fetch", "--depth", "1", "origin", base_commit], timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"git fetch {repo_slug}@{base_commit} failed: {r.stderr}")
    run_cmd(["git", "-C", str(target_dir), "checkout", "--force", "--quiet", base_commit], timeout=60)
    run_cmd(["git", "-C", str(target_dir), "clean", "-fdq"], timeout=60)
    (target_dir / ".git" / "info" / "exclude").write_text(".archivist/\n", encoding="utf-8")


def judge_criterion_minimax(question: str, answer: str, title: str, polarity: str) -> dict[str, Any]:
    clean_title = re.sub(r"^\d+\.\d+[:.\s]+", "", title).strip()
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    prompt = (
        f"{ATLAS_JUDGE_SYSTEM}\n\n"
        f"# Prompt\n{question}\n\n"
        f"# Response (generated on {today})\n{answer}\n\n"
        f"# Rubric Criterion\n{json.dumps({'rubric_statement': clean_title}, ensure_ascii=False)}\n\n"
        "Respond with ONLY the JSON object."
    )
    verdict = "UNSCORED"
    reason = ""
    evidence: list[str] = []
    for _attempt in range(3):
        try:
            proc = run_cmd([OPENCODE_BIN, "run", "-m", "opencode-go/minimax-m4", "--archived", prompt], timeout=180)
        except subprocess.TimeoutExpired:
            print(f"judge timeout (attempt {_attempt + 1}/3)", flush=True)
            time.sleep(2)
            continue
        raw = proc.stdout.strip()
        m = re.search(r"\{[\s\S]*\}", raw)
        if m:
            try:
                obj = json.loads(m.group(0))
                v = str(obj.get("verdict", "")).upper()
                if v in ("YES", "NO"):
                    verdict = v
                    reason = str(obj.get("reason", ""))[:250]
                    evidence = list(obj.get("evidence", []))[:2]
                    break
            except json.JSONDecodeError:
                pass
        reason = raw[-250:]
        time.sleep(2)

    is_neg = "negative" in polarity.lower()
    passed = False if verdict not in ("YES", "NO") else ((verdict == "NO") if is_neg else (verdict == "YES"))
    return {
        "criterion": clean_title,
        "polarity": polarity,
        "raw_verdict": verdict,
        "passed": passed,
        "reason": reason,
        "evidence": evidence,
    }


def read_metrics_count(repo_dir: pathlib.Path) -> list[dict]:
    mf = repo_dir / ".archivist" / "metrics.jsonl"
    if not mf.exists():
        return []
    out = []
    for line in mf.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def is_static_task(task: dict) -> bool:
    rbs = json.loads(task["rubric"])
    return not any(any(kw in rb["title"].lower() for kw in RUNTIME_KEYWORDS) for rb in rbs)


def summarize_atlas(rows: list[dict]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"completed": 0}
    a_res = sum(1 for r in rows if r["arm_a"]["resolved"])
    b_res = sum(1 for r in rows if r["arm_b"]["resolved"])
    a_rub_pass = sum(r["arm_a"]["rubrics_passed"] for r in rows)
    b_rub_pass = sum(r["arm_b"]["rubrics_passed"] for r in rows)
    tot_rub = sum(r["rubric_count"] for r in rows)

    local_a_pct = round(a_res / n * 100.0, 1)
    local_b_pct = round(b_res / n * 100.0, 1)
    delta_pp = round(local_b_pct - local_a_pct, 1)
    # Judge calibration offset relative to Cognition's published SWE-2.1 (71.0)
    additive_offset = round(PUBLISHED_SCORES["SWE-2.1"] - local_a_pct, 1)
    calibrated_b_additive = round(min(100.0, max(0.0, local_b_pct + additive_offset)), 1)
    ratio_calibrated_b = round(min(100.0, local_b_pct * (PUBLISHED_SCORES["SWE-2.1"] / local_a_pct)), 1) if local_a_pct > 0 else None

    all_calls = [c for r in rows for c in r["arm_b"]["agent_archivist_calls"]]
    tot_in = sum(c.get("input_tokens", 0) for c in all_calls)
    tot_cached = sum(c.get("cached_tokens", 0) for c in all_calls)
    tot_cost = sum(c.get("cost_usd", 0.0) for c in all_calls)

    return {
        "completed": n,
        "arm_a_resolved": a_res,
        "arm_b_resolved": b_res,
        "arm_a_resolve_pct": local_a_pct,
        "arm_b_resolve_pct": local_b_pct,
        "delta_resolve_pp": delta_pp,
        "arm_a_rubric_pass_pct": round(a_rub_pass / tot_rub * 100.0, 1) if tot_rub else 0.0,
        "arm_b_rubric_pass_pct": round(b_rub_pass / tot_rub * 100.0, 1) if tot_rub else 0.0,
        "delta_rubric_pp": round((b_rub_pass - a_rub_pass) / tot_rub * 100.0, 1) if tot_rub else 0.0,
        "judge_calibration": {
            "judge_model": "opencode-go/minimax-m4",
            "published_swe21": PUBLISHED_SCORES["SWE-2.1"],
            "published_opus55": PUBLISHED_SCORES["Opus 5.5"],
            "published_sol62": PUBLISHED_SCORES["Sol 6.2"],
            "local_swe21_baseline": local_a_pct,
            "additive_judge_offset_pp": additive_offset,
            "extrapolated_swe21_plus_ast_additive": calibrated_b_additive,
            "extrapolated_swe21_plus_ast_ratio": ratio_calibrated_b,
        },
        "total_agent_archivist_calls": len(all_calls),
        "agent_cache_hit_pct": round((tot_cached / tot_in * 100.0) if tot_in else 0.0, 2),
        "total_agent_subq_cost_usd": round(tot_cost, 5),
        "avg_subq_cost_per_task_usd": round(tot_cost / n, 5),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", nargs="+", default=["foxcpp/maddy", "secdev/scapy", "kovidgoyal/kitty"])
    ap.add_argument("--per-repo", type=int, default=6)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "benchmarks" / "swe_atlas_ab.json"))
    args = ap.parse_args()

    atlas = json.loads((AB_DIR / "swe_atlas_qna_aa.json").read_text(encoding="utf-8"))
    out_file = pathlib.Path(args.out)

    existing: dict[str, dict] = {}
    if out_file.exists():
        try:
            for r in json.loads(out_file.read_text(encoding="utf-8")).get("tasks", []):
                existing[r["task_id"]] = r
        except Exception:
            pass
    results = list(existing.values())

    for repo_slug in args.repos:
        repo_tasks = [t for t in atlas if t["repository_url"] == repo_slug and is_static_task(t)][: args.per_repo]
        if not repo_tasks:
            print(f"No static tasks found for {repo_slug}, skipping.")
            continue
        base_commit = repo_tasks[0]["repository_base_commit"]
        safe = repo_slug.replace("/", "_")
        dir_a = AB_DIR / f"atlas_{safe}_arm_a"
        dir_b = AB_DIR / f"atlas_{safe}_arm_b"
        print(f"\n=== SWE-Atlas-QnA Repo: {repo_slug} ({len(repo_tasks)} static tasks @ {base_commit[:10]}) ===")
        prepare_repo_once(repo_slug, base_commit, dir_a)
        prepare_repo_once(repo_slug, base_commit, dir_b)

        # Pre-index + pre-warm Arm B ONCE for the entire repository!
        r_idx = run_cmd([ARCHIVIST_BIN, "index", str(dir_b), "--json"], timeout=300)
        assert r_idx.returncode == 0, f"index {repo_slug} failed: {r_idx.stderr}"
        r_warm = run_cmd(
            [ARCHIVIST_BIN, "ask", "Confirm repository AST context is loaded. Reply READY.", "--repo", str(dir_b), "--effort", "low", "--json"],
            timeout=240,
        )
        assert r_warm.returncode == 0, f"warm {repo_slug} failed: {r_warm.stderr}"
        warm_info = json.loads(r_warm.stdout)
        print(f"  [Pre-warm B] {repo_slug}: prompt={warm_info.get('prompt_tokens', 0):,} tok, hit={warm_info.get('cache_hit_pct', 0):.2f}%")

        for i, task in enumerate(repo_tasks, 1):
            tid = task["task_id"]
            if tid in existing:
                print(f"  [{i}/{len(repo_tasks)}] {tid} — already done, skipping.")
                continue

            prompt_a = (
                "Answer the following technical codebase question thoroughly and accurately based strictly on the repository in this directory. "
                "Cite exact file paths, function/struct/class names, and verbatim code snippets where relevant. "
                "Address every misconception or edge case in the question. "
                "Do NOT modify any source files in the repository.\n\n"
                f"Question:\n{task['prompt']}"
            )
            prompt_b = (
                "Answer the following technical codebase question thoroughly and accurately based strictly on the repository in this directory.\n\n"
                "IMPORTANT — YOU HAVE A FULL-AST CODE ARCHIVIST CLI TOOL ALREADY PRE-INDEXED AND WARM:\n"
                f"- Command: `{ARCHIVIST_BIN} ask \"<your question>\" --repo .`\n"
                "- Step 1: Run 1 focused `archivist ask` query against the full AST to map every relevant file, symbol, data structure, and call path at once (avoid blind grep loops).\n"
                "- Step 2: Read the exact cited lines locally so you can include accurate verbatim code snippets.\n"
                "- Step 2.5: For every concrete value you state (lengths, counts, defaults, identifiers), re-verify it with a plain grep/read of the source; treat archivist as a map, not as ground truth.\n"
                "- Step 3: Optionally run 1 final `archivist ask` check to verify no edge case or caller was missed (max 2 archivist calls total).\n"
                "- Do NOT modify any source files in the repository and do NOT touch `.archivist/`.\n\n"
                f"Question:\n{task['prompt']}"
            )

            before_m = len(read_metrics_count(dir_b))
            with ThreadPoolExecutor(max_workers=2) as pool:
                fa = pool.submit(run_swe21_qna, dir_a, f"Atlas-A {repo_slug} #{i}", prompt_a, 2400)
                fb = pool.submit(run_swe21_qna, dir_b, f"Atlas-B {repo_slug} #{i}", prompt_b, 2400)
                res_a = fa.result()
                res_b = fb.result()

            after_m = read_metrics_count(dir_b)
            task_calls = after_m[before_m:]

            # Check repository cleanliness (SWE-Atlas programmatic rule: no modified source files)
            dirty_a = bool(run_cmd(["git", "-C", str(dir_a), "status", "--porcelain"]).stdout.strip())
            dirty_b = bool(run_cmd(["git", "-C", str(dir_b), "status", "--porcelain"]).stdout.strip())
            if dirty_a:
                run_cmd(["git", "-C", str(dir_a), "checkout", "--force", "--quiet", "HEAD"])
                run_cmd(["git", "-C", str(dir_a), "clean", "-fdq"])
            if dirty_b:
                run_cmd(["git", "-C", str(dir_b), "checkout", "--force", "--quiet", "HEAD"])
                run_cmd(["git", "-C", str(dir_b), "clean", "-fdq", "-e", ".archivist"])

            rubrics = json.loads(task["rubric"])
            # Grade Arm A and Arm B rubrics via MiniMax M4 (2 parallel workers)
            with ThreadPoolExecutor(max_workers=2) as jpool:
                fga = [jpool.submit(judge_criterion_minimax, task["prompt"], res_a["reply"], rb["title"], rb["annotations"]["type"]) for rb in rubrics]
                fgb = [jpool.submit(judge_criterion_minimax, task["prompt"], res_b["reply"], rb["title"], rb["annotations"]["type"]) for rb in rubrics]
                grades_a = [f.result() for f in fga]
                grades_b = [f.result() for f in fgb]

            pa = sum(1 for g in grades_a if g["passed"])
            pb = sum(1 for g in grades_b if g["passed"])
            row = {
                "task_id": tid,
                "repo": repo_slug,
                "language": task["language"],
                "category": task["category"],
                "rubric_count": len(rubrics),
                "arm_a": {
                    "elapsed_s": res_a["elapsed_s"],
                    "answer_len": len(res_a["reply"]),
                    "dirty_repo": dirty_a,
                    "rubrics_passed": pa,
                    "resolved": (pa == len(rubrics)) and not dirty_a,
                    "grades": grades_a,
                },
                "arm_b": {
                    "elapsed_s": res_b["elapsed_s"],
                    "answer_len": len(res_b["reply"]),
                    "dirty_repo": dirty_b,
                    "rubrics_passed": pb,
                    "resolved": (pb == len(rubrics)) and not dirty_b,
                    "grades": grades_b,
                    "agent_archivist_calls": [
                        {
                            "strategy": c.get("strategy"),
                            "input_tokens": c.get("input_tokens"),
                            "cached_tokens": c.get("cached_tokens"),
                            "cache_hit_pct": c.get("cache_hit_pct"),
                            "latency_ms": c.get("latency_ms"),
                            "cost_usd": c.get("cost_usd"),
                        }
                        for c in task_calls
                    ],
                },
            }
            results.append(row)
            summary = summarize_atlas(results)
            out_file.write_text(
                json.dumps(
                    {
                        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                        "summary": summary,
                        "tasks": results,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            print(
                f"  [{i}/{len(repo_tasks)}] {tid} ({task['category']}): "
                f"Arm A={pa}/{len(rubrics)} ({'PASS' if row['arm_a']['resolved'] else 'FAIL'}, {res_a['elapsed_s']}s) | "
                f"Arm B={pb}/{len(rubrics)} ({'PASS' if row['arm_b']['resolved'] else 'FAIL'}, {res_b['elapsed_s']}s, calls={len(task_calls)})"
            )

    print("\n=== SWE-ATLAS FINAL SUMMARY ===")
    print(json.dumps(summarize_atlas(results), indent=2))


if __name__ == "__main__":
    main()
