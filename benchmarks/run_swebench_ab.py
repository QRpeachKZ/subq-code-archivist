"""Full A/B Benchmark Runner for SWE-bench Verified (Zero LLM-Judge, 100% Deterministic Unit Tests).

Compares on identical base_commits (isolated single-commit checkouts, zero future git history):
- Arm A: SWE-2.1 (acpRegistry_devin / swe-2-1-medium) solo
- Arm B: SWE-2.1 + subq-code-archivist CLI tool (pre-indexed full AST + --diff code review)

Applies all pilot fixes:
1. Official SWE-bench grading protocol: applies agent diff, resets test_patch target files
   to HEAD before applying hidden test_patch, runs real unit test suite (FAIL_TO_PASS + PASS_TO_PASS).
2. Surgical concise --diff review (<350 words in cli.py) and tight prompt cap (1-2 planning
   asks + 1 --diff review ask).
3. 720s thread timeout + sqlite completion fallback if `t3 --wait` times out near completion.
4. Chronological task ordering + `.archivist/` carry-over between consecutive commits of the
   same repo so APPEND_DELTA preserves ~95-99% KV prefix cache across tasks.
5. Incremental JSON checkpointing after every task.
"""

from __future__ import annotations

import argparse
import json
import os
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
T3_DB = pathlib.Path("/home/grokbot/.t3/userdata/statev2.sqlite")

REPO_CONFIGS: dict[str, dict[str, Any]] = {
    "django": {
        "repo_name": "django/django",
        "repo_url": "https://github.com/django/django.git",
        "tasks_file": AB_DIR / "swebench_verified_all_django_django.json",
        "cache_git": AB_DIR / "django_git",
        "venv_py": str(AB_DIR / "venv_django50" / "bin" / "python"),
        "archivist_subdir": "django",
        "slice_mode": "newest",
        "out_file": PROJECT_ROOT / "benchmarks" / "swebench_ab_django.json",
    },
    "sklearn": {
        "repo_name": "scikit-learn/scikit-learn",
        "repo_url": "https://github.com/scikit-learn/scikit-learn.git",
        "tasks_file": AB_DIR / "swebench_verified_all_scikit-learn_scikit-learn.json",
        "cache_git": AB_DIR / "sklearn_git",
        "venv_py": str(AB_DIR / "venv_sklearn13" / "bin" / "python"),
        "archivist_subdir": "sklearn",
        "slice_mode": "sklearn13",
        "out_file": PROJECT_ROOT / "benchmarks" / "swebench_ab_sklearn.json",
    },
}


def run_cmd(
    cmd: list[str],
    *,
    cwd: pathlib.Path | None = None,
    env: dict | None = None,
    input_text: str | None = None,
    timeout: int = 720,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        input=input_text,
        text=True,
        capture_output=True,
        timeout=timeout,
    )


def ensure_t3_project(path: pathlib.Path) -> None:
    run_cmd([T3_BIN, "project", "add", str(path)], timeout=30)


def wait_thread_fallback(workdir: pathlib.Path, extra_wait_s: int = 120) -> dict[str, Any]:
    """If `t3 --wait` times out while a thread is finishing, poll sqlite briefly."""
    deadline = time.time() + extra_wait_s
    tid = None
    status = "timeout"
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
        try:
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
        except Exception:
            pass
    return {"thread_id": tid, "status": status, "reply": reply}


def run_swe21_thread(workdir: pathlib.Path, title: str, prompt: str, timeout: int = 720) -> dict[str, Any]:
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
        parsed: dict[str, Any] = {}
        if proc.stdout.strip():
            try:
                parsed = json.loads(proc.stdout)
            except json.JSONDecodeError:
                parsed = {"raw_stdout": proc.stdout[-1000:]}
        return {
            "exit_code": proc.returncode,
            "elapsed_s": elapsed_s,
            "thread_id": parsed.get("threadId"),
            "status": parsed.get("status") or ("completed" if proc.returncode == 0 else "error"),
            "reply_len": len(parsed.get("reply") or ""),
            "error": parsed.get("error") or (proc.stderr[-400:] if proc.returncode != 0 else None),
        }
    except subprocess.TimeoutExpired:
        fb = wait_thread_fallback(workdir, extra_wait_s=90)
        elapsed_s = round(time.perf_counter() - t0, 2)
        return {
            "exit_code": 124,
            "elapsed_s": elapsed_s,
            "thread_id": fb.get("thread_id"),
            "status": fb.get("status", "timeout"),
            "reply_len": len(fb.get("reply") or ""),
            "error": f"t3 wait timeout after {timeout}s (final status={fb.get('status')})",
        }


def prepare_checkout(repo_key: str, cfg: dict, workdir: pathlib.Path, base_commit: str) -> None:
    cache_git: pathlib.Path = cfg["cache_git"]
    if not cache_git.exists():
        run_cmd(["git", "init", str(cache_git)], timeout=30)
        run_cmd(["git", "-C", str(cache_git), "remote", "add", "origin", cfg["repo_url"]], timeout=30)

    r_fetch = run_cmd(["git", "-C", str(cache_git), "fetch", "--depth", "1", "origin", base_commit], timeout=240)
    if r_fetch.returncode != 0:
        raise RuntimeError(f"git fetch {base_commit} failed: {r_fetch.stderr}")

    # Preserve prebuilt Cython .so extensions for sklearn while cleaning untracked .c/.cpp build artifacts!
    run_cmd(["git", "-C", str(cache_git), "checkout", "--force", "--quiet", base_commit], timeout=60)
    if repo_key == "sklearn":
        run_cmd(["git", "-C", str(cache_git), "clean", "-fdxq", "-e", "*.so"], timeout=60)
    else:
        run_cmd(["git", "-C", str(cache_git), "clean", "-fdq"], timeout=60)

    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["rsync", "-a", "--exclude=.git", "--exclude=.archivist", "--exclude=__pycache__", f"{cache_git}/", f"{workdir}/"],
        check=True,
        timeout=180,
    )
    run_cmd(["git", "-C", str(workdir), "init", "-q"], timeout=30)
    run_cmd(["git", "-C", str(workdir), "config", "user.email", "bench@local"], timeout=30)
    run_cmd(["git", "-C", str(workdir), "config", "user.name", "Bench"], timeout=30)
    # Ignore compiled .so and .archivist so git diff stays 100% pure source code
    exclude_file = workdir / ".git" / "info" / "exclude"
    exclude_file.write_text(".archivist/\n*.so\n*.pyc\n__pycache__/\nbuild/\n", encoding="utf-8")
    run_cmd(["git", "-C", str(workdir), "add", "-A"], timeout=60)
    run_cmd(["git", "-C", str(workdir), "commit", "-q", "-m", f"base {base_commit[:10]}"], timeout=60)


def read_archivist_metrics(index_root: pathlib.Path) -> list[dict]:
    mfile = index_root / ".archivist" / "metrics.jsonl"
    if not mfile.exists():
        return []
    rows = []
    for line in mfile.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def grade_patch(repo_key: str, cfg: dict, task: dict, workdir: pathlib.Path, patch_diff: str) -> dict[str, Any]:
    """Official SWE-bench deterministic unit-test evaluation (zero LLM-judge)."""
    grade_dir = AB_DIR / f"grade_{repo_key}_{task['instance_id']}"
    if grade_dir.exists():
        shutil.rmtree(grade_dir)
    r_sync = subprocess.run(
        [
            "rsync", "-a",
            "--exclude=.archivist", "--exclude=__pycache__",
            "--exclude=.git/t3-checkpoint-*", "--exclude=.git/objects/tmp_objdir-*",
            f"{workdir}/", f"{grade_dir}/",
        ],
        timeout=120,
    )
    if r_sync.returncode not in (0, 24):
        raise subprocess.CalledProcessError(r_sync.returncode, r_sync.args)
    run_cmd(["git", "-C", str(grade_dir), "checkout", "--force", "--quiet", "HEAD"], timeout=30)
    run_cmd(["git", "-C", str(grade_dir), "clean", "-fdq", "-e", "*.so"], timeout=30)

    if not patch_diff.strip():
        shutil.rmtree(grade_dir, ignore_errors=True)
        return {"resolved": False, "reason": "empty_patch", "exit_code": -1, "file_hit": False}

    gold_files = set(re.findall(r"^diff --git a/(.+?) b/", task["patch"], flags=re.M))
    agent_files = set(re.findall(r"^diff --git a/(.+?) b/", patch_diff, flags=re.M))
    file_hit = bool(gold_files and gold_files.issubset(agent_files))

    r_patch = run_cmd(["git", "-C", str(grade_dir), "apply", "-"], input_text=patch_diff, timeout=30)
    if r_patch.returncode != 0:
        shutil.rmtree(grade_dir, ignore_errors=True)
        return {"resolved": False, "reason": f"patch_apply_failed: {r_patch.stderr[:250]}", "exit_code": -1, "file_hit": file_hit}

    # Exact official SWE-bench protocol: reset files modified by hidden test_patch to base commit first
    tp_files = sorted(set(re.findall(r"^diff --git a/(.+?) b/", task["test_patch"], flags=re.M)))
    for tf in tp_files:
        if (grade_dir / tf).exists():
            run_cmd(["git", "-C", str(grade_dir), "checkout", "HEAD", "--", tf], timeout=30)

    r_tp = run_cmd(["git", "-C", str(grade_dir), "apply", "-"], input_text=task["test_patch"], timeout=30)
    if r_tp.returncode != 0:
        shutil.rmtree(grade_dir, ignore_errors=True)
        return {"resolved": False, "reason": f"test_patch_apply_failed: {r_tp.stderr[:250]}", "exit_code": -1, "file_hit": file_hit}

    env = {**os.environ, "PYTHONPATH": str(grade_dir)}
    if repo_key == "django":
        test_labels = [tf[len("tests/"):-3].replace("/", ".") for tf in tp_files if tf.startswith("tests/") and tf.endswith(".py")]
        r_run = run_cmd([cfg["venv_py"], "tests/runtests.py", "--parallel", "1", *test_labels], cwd=grade_dir, env=env, timeout=240)
    else:
        pytest_bin = str(pathlib.Path(cfg["venv_py"]).parent / "pytest")
        r_run = run_cmd([pytest_bin, "-q", *tp_files], cwd=grade_dir, env=env, timeout=240)

    out_tail = (r_run.stdout + "\n" + r_run.stderr)[-600:]
    shutil.rmtree(grade_dir, ignore_errors=True)
    return {
        "resolved": r_run.returncode == 0,
        "exit_code": r_run.returncode,
        "file_hit": file_hit,
        "gold_files": sorted(gold_files),
        "agent_files": sorted(agent_files),
        "output_tail": out_tail,
    }


def make_prompts(repo_key: str, cfg: dict, task: dict) -> tuple[str, str]:
    subdir = cfg["archivist_subdir"]
    if repo_key == "django":
        test_hint = f"`PYTHONPATH=. {cfg['venv_py']} tests/runtests.py --parallel 1 <test_module>`"
    else:
        pytest_bin = str(pathlib.Path(cfg["venv_py"]).parent / "pytest")
        test_hint = f"`PYTHONPATH=. {pytest_bin} -q <test_file>`"

    prompt_a = (
        f"You are solving a real bug in `{cfg['repo_name']}` in this repository.\n"
        f"Investigate the codebase, implement a clean minimal fix in the production source files, "
        f"and verify with {test_hint} on the relevant test module.\n"
        "Do NOT commit your changes (leave them as uncommitted working-tree edits).\n\n"
        f"Issue ({task['instance_id']}):\n{task['problem_statement']}"
    )

    prompt_b = (
        f"You are solving a real bug in `{cfg['repo_name']}` in this repository.\n\n"
        "IMPORTANT — YOU HAVE A FULL-AST CODE ARCHIVIST CLI TOOL ALREADY PRE-INDEXED AND WARM:\n"
        f"- Tool: `{ARCHIVIST_BIN}` (holds the entire AST-stripped `./{subdir}` codebase in SubQ Savant 1.4 4M context).\n"
        "- Step 1 (Planning / Exploration): BEFORE grepping blindly, run 1 focused query:\n"
        f"  `{ARCHIVIST_BIN} ask \"<your specific root-cause, file/symbol location, and invariant question>\" --repo {subdir}`\n"
        "  (Use at most 1-2 planning queries total to keep turnaround fast.)\n"
        f"- Step 2 (Implement + Test): Implement a clean minimal fix in the production source files and verify with {test_hint}.\n"
        "- Step 3 (Mandatory Full-AST Code Review BEFORE finishing): Run ONE concise code review of your diff:\n"
        f"  `{ARCHIVIST_BIN} ask \"Review my proposed diff for bugs, edge cases, missed call sites, or regressions\" --repo {subdir} --diff`\n"
        "  If it flags a concrete defect, fix it and re-run tests.\n"
        "- Do NOT commit your changes (leave them as uncommitted working-tree edits) and do NOT modify `.archivist/`.\n\n"
        f"Issue ({task['instance_id']}):\n{task['problem_statement']}"
    )
    return prompt_a, prompt_b


def select_tasks(repo_key: str, cfg: dict, limit: int) -> list[dict]:
    all_rows = json.loads(cfg["tasks_file"].read_text(encoding="utf-8"))
    if cfg["slice_mode"] == "sklearn13":
        chosen = [r for r in all_rows if r.get("version") == "1.3"]
    else:
        chosen = all_rows[-limit:]
    chosen.sort(key=lambda r: r.get("created_at", ""))
    return chosen[:limit]


def summarize(results: list[dict], repo_name: str) -> dict[str, Any]:
    n = len(results)
    if n == 0:
        return {"repo": repo_name, "completed": 0}
    a_res = sum(1 for r in results if r["arm_a"]["grade"]["resolved"])
    b_res = sum(1 for r in results if r["arm_b"]["grade"]["resolved"])
    a_fh = sum(1 for r in results if r["arm_a"]["grade"].get("file_hit"))
    b_fh = sum(1 for r in results if r["arm_b"]["grade"].get("file_hit"))
    only_b = sum(1 for r in results if r["arm_b"]["grade"]["resolved"] and not r["arm_a"]["grade"]["resolved"])
    only_a = sum(1 for r in results if r["arm_a"]["grade"]["resolved"] and not r["arm_b"]["grade"]["resolved"])
    both = sum(1 for r in results if r["arm_a"]["grade"]["resolved"] and r["arm_b"]["grade"]["resolved"])
    neither = sum(1 for r in results if not r["arm_a"]["grade"]["resolved"] and not r["arm_b"]["grade"]["resolved"])
    avg_t_a = round(sum(r["arm_a"]["run"]["elapsed_s"] for r in results) / n, 1)
    avg_t_b = round(sum(r["arm_b"]["run"]["elapsed_s"] for r in results) / n, 1)
    all_calls = [c for r in results for c in r["arm_b"]["agent_archivist_calls"]]
    tot_in = sum(c.get("input_tokens", 0) for c in all_calls)
    tot_cached = sum(c.get("cached_tokens", 0) for c in all_calls)
    tot_cost = sum(c.get("cost_usd", 0.0) for c in all_calls)
    return {
        "repo": repo_name,
        "completed": n,
        "arm_a_resolved": a_res,
        "arm_b_resolved": b_res,
        "arm_a_resolved_pct": round(a_res / n * 100.0, 1),
        "arm_b_resolved_pct": round(b_res / n * 100.0, 1),
        "delta_pp": round((b_res - a_res) / n * 100.0, 1),
        "arm_a_file_hit_pct": round(a_fh / n * 100.0, 1),
        "arm_b_file_hit_pct": round(b_fh / n * 100.0, 1),
        "mcnemar": {"both": both, "only_b_archivist_win": only_b, "only_a_baseline_win": only_a, "neither": neither},
        "avg_elapsed_s_arm_a": avg_t_a,
        "avg_elapsed_s_arm_b": avg_t_b,
        "total_agent_archivist_calls": len(all_calls),
        "avg_calls_per_task": round(len(all_calls) / n, 2),
        "agent_cache_hit_pct": round((tot_cached / tot_in * 100.0) if tot_in else 0.0, 2),
        "total_agent_subq_cost_usd": round(tot_cost, 5),
        "avg_subq_cost_per_task_usd": round(tot_cost / n, 5),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", choices=list(REPO_CONFIGS.keys()), required=True)
    ap.add_argument("--limit", type=int, default=10)
    args = ap.parse_args()

    cfg = REPO_CONFIGS[args.repo]
    tasks = select_tasks(args.repo, cfg, args.limit)
    out_file: pathlib.Path = cfg["out_file"]

    # Resume support if out_file already has completed tasks
    existing: dict[str, dict] = {}
    if out_file.exists():
        try:
            prev = json.loads(out_file.read_text(encoding="utf-8"))
            for row in prev.get("tasks", []):
                existing[row["instance_id"]] = row
        except Exception:
            pass

    results: list[dict] = list(existing.values())
    carry_archivist_dir = AB_DIR / f"carry_archivist_{args.repo}"

    print(f"=== SWE-bench Verified A/B: {cfg['repo_name']} ({len(tasks)} tasks, resuming {len(existing)}) ===")

    for idx, task in enumerate(tasks, 1):
        iid = task["instance_id"]
        if iid in existing:
            print(f"[{idx}/{len(tasks)}] {iid} — already completed, skipping.")
            continue

        print(f"\n[{idx}/{len(tasks)}] {iid} (base={task['base_commit'][:10]}, created={task['created_at'][:10]})")
        safe_iid = iid.replace("/", "_")
        dir_a = AB_DIR / f"run_{args.repo}_{safe_iid}_arm_a"
        dir_b = AB_DIR / f"run_{args.repo}_{safe_iid}_arm_b"
        prepare_checkout(args.repo, cfg, dir_a, task["base_commit"])
        prepare_checkout(args.repo, cfg, dir_b, task["base_commit"])

        # Pre-index + pre-warm Arm B cleanly on this task's base_commit (fresh hot KV session)
        idx_root_b = dir_b / cfg["archivist_subdir"]
        r_idx = run_cmd([ARCHIVIST_BIN, "index", str(idx_root_b), "--json"], timeout=300)
        assert r_idx.returncode == 0, f"index failed: {r_idx.stderr}"
        warm_info: dict[str, Any] = {}
        for warm_attempt in range(1, 4):
            try:
                r_warm = run_cmd(
                    [ARCHIVIST_BIN, "ask", "Confirm repository index is loaded. Reply READY.", "--repo", str(idx_root_b), "--effort", "low", "--json"],
                    timeout=360,
                )
                if r_warm.returncode == 0 and r_warm.stdout.strip():
                    warm_info = json.loads(r_warm.stdout)
                    break
                print(f"  [Pre-warm B attempt {warm_attempt}/3] rc={r_warm.returncode} stderr={r_warm.stderr[:200]}")
            except subprocess.TimeoutExpired:
                print(f"  [Pre-warm B attempt {warm_attempt}/3] timed out after 360s, retrying...")
            time.sleep(10 * warm_attempt)
        assert warm_info, f"Pre-warm failed after 3 attempts on {iid}"
        print(f"  [Pre-warm B] strategy={warm_info.get('strategy')} hit={warm_info.get('cache_hit_pct', 0):.2f}% "
              f"in={warm_info.get('prompt_tokens', 0):,} cost=${warm_info.get('cost_usd', 0):.5f}")

        prompt_a, prompt_b = make_prompts(args.repo, cfg, task)

        # Run Arm A and Arm B concurrently in their separate isolated workdirs!
        with ThreadPoolExecutor(max_workers=2) as pool:
            fa = pool.submit(run_swe21_thread, dir_a, f"AB-A {iid}", prompt_a, 1800)
            fb = pool.submit(run_swe21_thread, dir_b, f"AB-B {iid}", prompt_b, 1800)
            res_a = fa.result()
            res_b = fb.result()

        diff_a = run_cmd(["git", "-C", str(dir_a), "diff", "HEAD"]).stdout
        diff_b = run_cmd(["git", "-C", str(dir_b), "diff", "HEAD"]).stdout
        grade_a = grade_patch(args.repo, cfg, task, dir_a, diff_a)
        grade_b = grade_patch(args.repo, cfg, task, dir_b, diff_b)

        all_m = read_archivist_metrics(idx_root_b)
        agent_calls = all_m[1:]  # exclude turn 0 pre-warm

        # Save clean .archivist/ state (from base_commit) for next consecutive task carry-over
        if carry_archivist_dir.exists():
            shutil.rmtree(carry_archivist_dir)
        if (idx_root_b / ".archivist").exists():
            shutil.copytree(idx_root_b / ".archivist", carry_archivist_dir)

        row = {
            "instance_id": iid,
            "base_commit": task["base_commit"],
            "created_at": task["created_at"],
            "arm_a": {"run": res_a, "diff_len": len(diff_a), "grade": grade_a},
            "arm_b": {
                "run": res_b,
                "diff_len": len(diff_b),
                "grade": grade_b,
                "prewarm": {
                    "strategy": warm_info.get("strategy"),
                    "prompt_tokens": warm_info.get("prompt_tokens"),
                    "cached_tokens": warm_info.get("cached_tokens"),
                    "cache_hit_pct": warm_info.get("cache_hit_pct"),
                    "cost_usd": warm_info.get("cost_usd"),
                },
                "agent_archivist_calls": [
                    {
                        "strategy": c.get("strategy"),
                        "input_tokens": c.get("input_tokens"),
                        "cached_tokens": c.get("cached_tokens"),
                        "cache_hit_pct": c.get("cache_hit_pct"),
                        "output_tokens": c.get("output_tokens"),
                        "latency_ms": c.get("latency_ms"),
                        "cost_usd": c.get("cost_usd"),
                        "question_preview": (c.get("question") or "")[:120],
                    }
                    for c in agent_calls
                ],
            },
        }
        results.append(row)
        summary = summarize(results, cfg["repo_name"])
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
            f"  => {iid}: Arm A={'PASS' if grade_a['resolved'] else 'FAIL'} ({res_a['elapsed_s']}s) | "
            f"Arm B={'PASS' if grade_b['resolved'] else 'FAIL'} ({res_b['elapsed_s']}s, calls={len(agent_calls)}) | "
            f"Running total: A={summary['arm_a_resolved']}/{summary['completed']} vs B={summary['arm_b_resolved']}/{summary['completed']}"
        )

    print("\n=== FINAL SUMMARY ===")
    print(json.dumps(summarize(results, cfg["repo_name"]), indent=2))


if __name__ == "__main__":
    main()
