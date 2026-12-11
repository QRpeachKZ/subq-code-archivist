import math
import time
from pathlib import Path

from subq_archivist.git_churn import collect_git_churn, compute_volatility, update_local_edit_ema


def test_volatility_formula_components():
    now = time.time()
    score = compute_volatility(10, now, 0.5, now=now)
    assert score == 0.45 * math.log1p(10) + 0.35 + 0.20 * 0.5
    older = compute_volatility(10, now - 30 * 86_400, 0.5, now=now)
    assert older < score
    colder = compute_volatility(1, now, 0.5, now=now)
    assert colder < score


def test_normalized_repository_frequency_stays_bounded():
    now = time.time()
    score = compute_volatility(100, now, 1.0, now=now, max_commit_count=100)
    assert 0.0 <= score <= 1.0
    assert score == 1.0


def test_local_edit_ema():
    boosted = update_local_edit_ema(0.0, True)
    assert boosted > 0.0
    decayed = update_local_edit_ema(boosted, False)
    assert 0.0 <= decayed < boosted


def test_collect_git_churn_non_git_graceful(tmp_path: Path):
    assert collect_git_churn(tmp_path) == {}


def test_collect_git_churn_uses_utf8_unquoted_bounded_git_log(monkeypatch, tmp_path: Path):
    import subprocess
    from types import SimpleNamespace

    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if "rev-parse" in cmd and "--is-inside-work-tree" in cmd:
            return SimpleNamespace(returncode=0, stdout="true\n", stderr="")
        if "rev-parse" in cmd and "--is-shallow-repository" in cmd:
            return SimpleNamespace(returncode=0, stdout="false\n", stderr="")
        if "log" in cmd:
            return SimpleNamespace(
                returncode=0,
                stdout="--ARCHIVIST-COMMIT--100\nésrc/.py\n",
                stderr="",
            )
        return SimpleNamespace(returncode=1, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    from subq_archivist.git_churn import collect_git_churn

    churn = collect_git_churn(tmp_path)
    assert churn["ésrc/.py"].commit_count == 1
    log_call = next(cmd for cmd in calls if "log" in cmd)
    assert log_call[:3] == ["git", "-c", "core.quotePath=false"]
    assert "-n" in log_call
    assert "2000" in log_call
