import json
import subprocess
from pathlib import Path

from typer.testing import CliRunner

from subq_archivist.cli import app

runner = CliRunner()


def write_source(repo: Path) -> None:
    (repo / "main.py").write_text("def answer():\n    return 42\n", encoding="utf-8")


def test_cli_index_status_and_metrics_json(tmp_path: Path):
    write_source(tmp_path)
    result = runner.invoke(app, ["index", str(tmp_path), "--json"])
    assert result.exit_code == 0, result.output
    index_data = json.loads(result.output)
    assert index_data["summary"]["files"] == 1
    assert index_data["diff"]["added"] == ["main.py"]

    status = runner.invoke(app, ["status", str(tmp_path), "--json"])
    assert status.exit_code == 0, status.output
    assert json.loads(status.output)["indexed"] is True

    ask = runner.invoke(app, ["ask", "What does answer return?", "--repo", str(tmp_path), "--dry-run", "--json"])
    assert ask.exit_code == 0, ask.output
    ask_data = json.loads(ask.output)
    assert ask_data["dry_run"] is True
    assert ask_data["strategy"] in {"KEEP_ORDER", "REORDER"}
    assert ask_data["error"] is None

    metrics = runner.invoke(app, ["metrics", str(tmp_path), "--json"])
    assert metrics.exit_code == 0, metrics.output
    metrics_data = json.loads(metrics.output)
    assert metrics_data["aggregate"]["total_queries"] == 1


def test_cli_ask_second_dry_run_reports_no_change_or_delta(tmp_path: Path):
    write_source(tmp_path)
    first = runner.invoke(app, ["ask", "q", "--repo", str(tmp_path), "--dry-run", "--json"])
    assert first.exit_code == 0
    # Dry runs deliberately do not mutate sent-session state, so a second dry run
    # remains a first-send projection rather than falsely claiming a live hit.
    second = runner.invoke(app, ["ask", "q", "--repo", str(tmp_path), "--dry-run", "--json"])
    assert second.exit_code == 0
    assert json.loads(second.output)["error"] is None


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def test_cli_simulate_json_and_out(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init")
    (repo / "a.py").write_text("x = 1\n" * 30, encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "-c", "user.name=T", "-c", "user.email=t@example.com", "commit", "-m", "one")
    (repo / "a.py").write_text("x = 2\n" * 30, encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "-c", "user.name=T", "-c", "user.email=t@example.com", "commit", "-m", "two")

    out = tmp_path / "report.json"
    result = runner.invoke(app, ["simulate", str(repo), "--commits", "2", "--json", "--out", str(out)])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["commits_replayed"] == 2
    assert "dynamic_cache_aware" in data["policies"]
    assert out.exists()
    assert json.loads(out.read_text(encoding="utf-8"))["commits_replayed"] == 2


def test_cli_help_lists_commands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("index", "ask", "status", "metrics", "simulate", "benchmark"):
        assert command in result.output


def test_cli_ask_compares_against_sent_snapshot_even_after_manual_index(tmp_path: Path):
    write_source(tmp_path)
    assert runner.invoke(app, ["index", str(tmp_path), "--json"]).exit_code == 0
    from subq_archivist.indexer import load_index, save_index

    state = load_index(tmp_path)
    assert state is not None
    record = state.files["main.py"]
    state.session.endpoint = "responses"
    state.session.last_response_id = "resp_test"
    state.session.turn_count = 1
    state.session.base_ordered_paths = ["main.py"]
    state.session.base_file_hashes = {"main.py": record.code_sha256}
    state.session.base_file_languages = {"main.py": record.language}
    save_index(state, tmp_path)

    # A manual index run consumes the working-tree diff before ask. The ask must
    # still detect the edit relative to what was actually sent to the model.
    (tmp_path / "main.py").write_text("def answer():\n    return 43\n", encoding="utf-8")
    assert runner.invoke(app, ["index", str(tmp_path), "--json"]).exit_code == 0
    result = runner.invoke(app, ["ask", "q", "--repo", str(tmp_path), "--dry-run", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["strategy"] != "NO_CHANGE"
    assert data["changed_files"] == 1
