import subprocess
from pathlib import Path

from subq_archivist.simulator import collect_commit_snapshots, simulate_git_history


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def commit(repo: Path, message: str) -> None:
    git(repo, "add", "-A")
    git(
        repo,
        "-c",
        "user.name=Test User",
        "-c",
        "user.email=test@example.com",
        "commit",
        "-m",
        message,
    )


def code_lines(seed: int, lines: int = 45) -> str:
    return "".join(f"value_{seed}_{index} = {seed + index}  # noise\n" for index in range(lines))


def make_history(repo: Path) -> None:
    git(repo, "init")
    (repo / "z_cold_core.py").write_text(code_lines(1), encoding="utf-8")
    (repo / "z_cold_utils.py").write_text(code_lines(100), encoding="utf-8")
    (repo / "aaa_hot_alpha.py").write_text(code_lines(200), encoding="utf-8")
    (repo / "aab_hot_beta.py").write_text(code_lines(300), encoding="utf-8")
    commit(repo, "initial")

    for index in range(8):
        hot = repo / ("aaa_hot_alpha.py" if index % 2 == 0 else "aab_hot_beta.py")
        hot.write_text(code_lines(400 + index), encoding="utf-8")
        commit(repo, f"hot edit {index}")


def test_dynamic_cache_aware_beats_naive_and_alphabetical(tmp_path: Path):
    make_history(tmp_path)
    report = simulate_git_history(tmp_path, commits=9, horizon=8)
    assert report.commits_replayed == 9
    assert set(report.policies) == {"alphabetical", "naive_recency_reorder", "static_churn", "dynamic_cache_aware"}

    dynamic = report.policies["dynamic_cache_aware"]
    naive = report.policies["naive_recency_reorder"]
    alphabetical = report.policies["alphabetical"]
    assert dynamic.cache_hit_rate > naive.cache_hit_rate
    assert dynamic.cache_hit_rate > alphabetical.cache_hit_rate
    assert dynamic.miss_tokens < naive.miss_tokens
    assert dynamic.miss_tokens < alphabetical.miss_tokens
    assert dynamic.cost_saved_vs_alphabetical > 0
    assert len(dynamic.timeline) == 9
    assert all(entry.cache_hit_rate >= 0.0 for entry in dynamic.timeline)


def test_collect_commit_snapshots_tracks_source_changes(tmp_path: Path):
    make_history(tmp_path)
    snapshots = collect_commit_snapshots(tmp_path, commits=3)
    assert len(snapshots) == 3
    assert snapshots[-1].changed
    assert all(path.endswith(".py") for path in snapshots[-1].changed)
    assert "z_cold_core.py" in snapshots[-1].files


def test_dynamic_first_commit_reorder_is_not_counted(monkeypatch):
    import subq_archivist.simulator as simulator
    from subq_archivist.simulator import CommitSnapshot, FileVersion, _simulate_dynamic

    original = simulator.optimize_layout

    def force_reorder(old_layout, desired, **kwargs):
        decision = original(old_layout, desired, **kwargs)
        decision.strategy = "REORDER"
        decision.ordered_paths = sorted(desired)
        return decision

    monkeypatch.setattr(simulator, "optimize_layout", force_reorder)
    snapshot = CommitSnapshot(
        commit="first",
        changed=["a.py"],
        files={"a.py": FileVersion("a.py", "sha", 64, 0.5, 0)},
    )
    result = _simulate_dynamic([snapshot])
    assert result.timeline[0].action == "REORDER"
    assert result.reorder_count == 0
