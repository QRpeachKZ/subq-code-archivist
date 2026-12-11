import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from subq_archivist.cli import app

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.environ.get("SUBQ_API_KEY"), reason="SUBQ_API_KEY is not set"),
]

runner = CliRunner()


def invoke_json(*args: str) -> dict:
    result = runner.invoke(app, list(args))
    assert result.exit_code == 0, result.output
    return json.loads(result.output)


def large_cold_source() -> str:
    # Exceeds SubQ Savant 1.4's KV prefix-cache activation threshold (~16K-20K tokens)
    # so real cached_tokens > 0 hits are reliably observed on warm turns.
    return "\n".join(
        f"def cold_compute_{index}(x: int, y: int) -> int:\n    return x * {index + 1} + y * {(index % 17) + 1}\n"
        for index in range(1100)
    ) + "\n"


def test_live_index_ask_cache_delta_and_metrics(tmp_path: Path):
    (tmp_path / "a_cold.py").write_text(large_cold_source(), encoding="utf-8")
    tail = tmp_path / "zz_tail.py"
    tail.write_text("def tail_value():\n    return 1\n", encoding="utf-8")

    indexed = invoke_json("index", str(tmp_path), "--json")
    assert indexed["summary"]["files"] == 2

    first = invoke_json("ask", "In one sentence, what files are present?", "--repo", str(tmp_path), "--effort", "low", "--json")
    assert first["answer"].strip()
    assert first["error"] is None

    second = invoke_json("ask", "Again, in one sentence, what files are present?", "--repo", str(tmp_path), "--effort", "low", "--json")
    assert second["answer"].strip()
    assert second["strategy"] == "NO_CHANGE"

    tail.write_text("def tail_value():\n    return 2\n", encoding="utf-8")
    third = invoke_json("ask", "What does tail_value return now?", "--repo", str(tmp_path), "--effort", "low", "--json")
    assert third["strategy"] in {"APPEND_DELTA", "KEEP_ORDER", "REORDER"}
    assert "2" in third["answer"]

    fourth = invoke_json("ask", "Confirm tail_value return value in one word.", "--repo", str(tmp_path), "--effort", "low", "--json")
    assert "2" in fourth["answer"]
    assert any(turn["cached_tokens"] > 0 for turn in (second, third, fourth))
    assert max(turn["cache_hit_pct"] for turn in (second, third, fourth)) > 50.0

    metrics = invoke_json("metrics", str(tmp_path), "--json")
    assert metrics["aggregate"]["total_queries"] >= 4
    assert metrics["aggregate"]["total_cached_tokens"] > 0
