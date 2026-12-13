"""Tests for v2 agent-acceleration features (H1-H5):
- H1: Plain unwrapped stdout (--raw / non-TTY) with no 80-col Rich distortion
- H2: Fast default effort=low + max_output_tokens=2048 for map/audit modes
- H3: --mode map and --mode audit (--draft / --diff) structured prompts
- H4: Stateless fork from pinned base_response_id on NO_CHANGE (vs --chain)
- H5: Ancestor .gitignore resolution for subdirs + Cython artifact skip + `archivist warm`
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from subq_archivist.ast_parser import discover_source_files
from subq_archivist.cli import app
from subq_archivist.indexer import load_index
from subq_archivist.subq_client import SubQResponse

runner = CliRunner()


class RecordingSubQClient:
    calls: list[dict] = []
    next_text: str = "FILES & SYMBOLS:\n- a/very/long/path/that/should/never/wrap/at/eighty/columns/in_agent_mode.py:do_work -> core entry"

    def __init__(self, api_key=None, *, model="subq-savant-1.4", **_kwargs):
        self.model = model
        self.last_response_id = None
        self.conversation_id = None

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def reset_session(self):
        self.last_response_id = None
        self.conversation_id = None

    def create_response(self, prompt, *, effort="low", use_session=True, **kwargs):
        call_no = len(self.__class__.calls) + 1
        rid = f"resp-{call_no}"
        self.__class__.calls.append(
            {
                "prompt": prompt,
                "effort": effort,
                "use_session": use_session,
                "previous_response_id": kwargs.get("previous_response_id"),
                "max_output_tokens": kwargs.get("max_output_tokens"),
            }
        )
        self.last_response_id = rid
        self.conversation_id = "conv-v2"
        return SubQResponse(
            text=self.__class__.next_text,
            input_tokens=1000,
            prompt_tokens=1000,
            cached_tokens=1000 if use_session else 0,
            output_tokens=50,
            completion_tokens=50,
            reasoning_tokens=10,
            latency_ms=12.0,
            response_id=rid,
            conversation_id="conv-v2",
            finish_reason="stop",
            status="completed",
            incomplete=False,
        )


@pytest.fixture(autouse=True)
def reset_recording(monkeypatch):
    RecordingSubQClient.calls = []
    monkeypatch.setattr("subq_archivist.cli.SubQClient", RecordingSubQClient)
    yield
    RecordingSubQClient.calls = []


def test_h4_stateless_fork_from_pinned_base_response_id(tmp_path: Path):
    (tmp_path / "mod.py").write_text("def alpha():\n    return 42\n", encoding="utf-8")

    # Turn 0: warm pins base_response_id = resp-1
    r_warm = runner.invoke(app, ["warm", str(tmp_path), "--json"])
    assert r_warm.exit_code == 0, r_warm.output
    warm_data = json.loads(r_warm.stdout)
    assert warm_data["action"] == "cold_warm"
    assert warm_data["base_response_id"] == "resp-1"

    # Turn 1: map query forks from resp-1 (max_output_tokens omitted per SubQ >=16384 rule)
    r1 = runner.invoke(app, ["ask", "Map alpha", "--repo", str(tmp_path), "--mode", "map", "--json"])
    assert r1.exit_code == 0, r1.output
    assert RecordingSubQClient.calls[-1]["previous_response_id"] == "resp-1"
    assert RecordingSubQClient.calls[-1]["max_output_tokens"] is None
    assert "FILES & SYMBOLS" in RecordingSubQClient.calls[-1]["prompt"]

    # Turn 2: audit query ALSO forks from resp-1 (NOT resp-2!), preventing essay accumulation
    draft = tmp_path / "draft.md"
    draft.write_text("alpha returns 99", encoding="utf-8")
    r2 = runner.invoke(
        app,
        ["ask", "Check alpha", "--repo", str(tmp_path), "--mode", "audit", "--draft", str(draft), "--json"],
    )
    assert r2.exit_code == 0, r2.output
    assert RecordingSubQClient.calls[-1]["previous_response_id"] == "resp-1"
    assert "=== AGENT DRAFT ANSWER ===" in RecordingSubQClient.calls[-1]["prompt"]
    assert "alpha returns 99" in RecordingSubQClient.calls[-1]["prompt"]

    # Turn 3: --chain explicitly chains onto last_response_id (resp-3)
    r3 = runner.invoke(app, ["ask", "Follow up", "--repo", str(tmp_path), "--chain", "--json"])
    assert r3.exit_code == 0, r3.output
    assert RecordingSubQClient.calls[-1]["previous_response_id"] == "resp-3"

    # Keepalive warm reuses base_response_id = resp-1
    r_ka = runner.invoke(app, ["warm", str(tmp_path), "--json"])
    assert r_ka.exit_code == 0, r_ka.output
    assert json.loads(r_ka.stdout)["action"] == "keepalive"
    assert RecordingSubQClient.calls[-1]["previous_response_id"] == "resp-1"

    st = load_index(tmp_path)
    assert st is not None
    assert st.session.base_response_id == "resp-1"
    assert st.session.last_warm_at is not None


def test_h1_plain_unwrapped_output_no_80_col_wrap(tmp_path: Path):
    (tmp_path / "mod.py").write_text("def beta():\n    return 1\n", encoding="utf-8")
    r = runner.invoke(app, ["ask", "Map beta", "--repo", str(tmp_path), "--mode", "map", "--raw"])
    assert r.exit_code == 0, r.output
    # Long path must appear intact on a single line (no Rich 80-col line break)
    assert "a/very/long/path/that/should/never/wrap/at/eighty/columns/in_agent_mode.py:do_work" in r.stdout
    assert "telemetry mode=map" in r.stdout


def test_h5_ancestor_gitignore_and_cython_artifact_filter(tmp_path: Path):
    # Enclosing git repo with root .gitignore ignoring generated_*.c
    (tmp_path / ".git").mkdir()
    (tmp_path / ".gitignore").write_text("generated_*.c\nbuild_out/\n", encoding="utf-8")
    sub = tmp_path / "pkg"
    sub.mkdir()
    (sub / "real.py").write_text("def ok():\n    return True\n", encoding="utf-8")
    (sub / "real_helper.c").write_text("int add(int a, int b) { return a + b; }\n", encoding="utf-8")
    (sub / "generated_foo.c").write_text("int x = 1;\n", encoding="utf-8")
    (sub / "cython_mod.c").write_text("/* Generated by Cython 3.0.0 */\nint cy() { return 0; }\n", encoding="utf-8")
    (sub / "build_out").mkdir()
    (sub / "build_out" / "tmp.py").write_text("x = 1\n", encoding="utf-8")

    found = [p.relative_to(sub).as_posix() for p in discover_source_files(sub)]
    assert found == ["real.py", "real_helper.c"]
