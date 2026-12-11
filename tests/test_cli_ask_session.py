import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from subq_archivist.cli import app
from subq_archivist.indexer import load_index
from subq_archivist.subq_client import SubQAPIError, SubQResponse

runner = CliRunner()


def invoke_json(*args: str) -> tuple[object, dict]:
    result = runner.invoke(app, list(args))
    assert result.exit_code == 0, result.output
    return result, json.loads(result.stdout)


def write_initial_repo(root: Path) -> None:
    cold_lines = "\n".join(f"COLD_VALUE_{index} = {index}" for index in range(260))
    (root / "a_cold.py").write_text(cold_lines + "\n", encoding="utf-8")
    (root / "z_tail.py").write_text("def tail_value():\n    return 1\n", encoding="utf-8")


class FakeSubQClient:
    instances = []
    fail_next: Exception | None = None
    always_fail: Exception | None = None
    incomplete_next = False

    def __init__(self, api_key=None, *, model="subq-savant-1.4", **_kwargs):
        self.model = model
        self.last_response_id = None
        self.conversation_id = None
        self.calls = []
        self.reset_count = 0
        self.__class__.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def reset_session(self):
        self.reset_count += 1
        self.last_response_id = None
        self.conversation_id = None

    def create_response(self, prompt, *, effort="low", use_session=True, **kwargs):
        inherited_response_id = self.last_response_id
        explicit_response_id = kwargs.get("previous_response_id")
        self.calls.append(
            {
                "prompt": prompt,
                "effort": effort,
                "use_session": use_session,
                "inherited_response_id": inherited_response_id,
                "previous_response_id": explicit_response_id,
            }
        )
        if self.__class__.always_fail is not None:
            raise self.__class__.always_fail
        if self.__class__.fail_next is not None:
            error = self.__class__.fail_next
            self.__class__.fail_next = None
            raise error
        response_number = sum(len(instance.calls) for instance in self.__class__.instances)
        response_id = f"resp-{response_number}"
        self.last_response_id = response_id
        self.conversation_id = "conv-test"
        incomplete = self.__class__.incomplete_next
        self.__class__.incomplete_next = False
        return SubQResponse(
            text="partial answer" if incomplete else "answer",
            input_tokens=max(10, len(prompt) // 4),
            prompt_tokens=max(10, len(prompt) // 4),
            cached_tokens=64 if use_session else 0,
            output_tokens=5,
            completion_tokens=5,
            reasoning_tokens=1,
            latency_ms=1.5,
            response_id=response_id,
            conversation_id="conv-test",
            finish_reason="length" if incomplete else "stop",
            status="incomplete" if incomplete else "completed",
            incomplete=incomplete,
        )

    def create_chat_completion(self, messages, *, effort="low", **_kwargs):
        prompt = messages[-1]["content"]
        return self.create_response(prompt, effort=effort, use_session=False)


@pytest.fixture(autouse=True)
def reset_fake():
    FakeSubQClient.instances = []
    FakeSubQClient.fail_next = None
    FakeSubQClient.always_fail = None
    FakeSubQClient.incomplete_next = False
    yield
    FakeSubQClient.instances = []
    FakeSubQClient.fail_next = None
    FakeSubQClient.always_fail = None
    FakeSubQClient.incomplete_next = False


@pytest.fixture
def fake_client(monkeypatch):
    monkeypatch.setattr("subq_archivist.cli.SubQClient", FakeSubQClient)
    return FakeSubQClient


def ask_json(root: Path, question="q"):
    result = runner.invoke(app, ["ask", question, "--repo", str(root), "--json"])
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def test_full_nochange_delta_compaction_and_stale_recovery_flow(tmp_path: Path, fake_client, monkeypatch):
    write_initial_repo(tmp_path)

    first = ask_json(tmp_path, "first")
    assert first["error"] is None
    first_client = FakeSubQClient.instances[-1]
    assert first_client.calls[0]["use_session"] is False
    assert first_client.calls[0]["inherited_response_id"] is None
    assert "COLD_VALUE_0" in first_client.calls[0]["prompt"]

    second = ask_json(tmp_path, "second")
    assert second["strategy"] == "NO_CHANGE"
    second_client = FakeSubQClient.instances[-1]
    assert second_client.calls[0]["use_session"] is True
    assert second_client.calls[0]["inherited_response_id"] is not None
    assert second_client.calls[0]["previous_response_id"] is not None
    assert "COLD_VALUE_0" not in second_client.calls[0]["prompt"]

    (tmp_path / "z_tail.py").write_text("def tail_value():\n    return 2\n", encoding="utf-8")
    third = ask_json(tmp_path, "third")
    assert third["strategy"] == "APPEND_DELTA", third["reason"]
    third_client = FakeSubQClient.instances[-1]
    assert third_client.calls[0]["use_session"] is True
    assert third_client.calls[0]["inherited_response_id"] is not None
    assert third_client.calls[0]["previous_response_id"] is not None
    assert "[DELTA UPDATE #" in third_client.calls[0]["prompt"]
    assert "COLD_VALUE_0" not in third_client.calls[0]["prompt"]
    state = load_index(tmp_path)
    assert state is not None
    assert len(state.delta_queue) == 1
    assert state.delta_queue[0].path == "z_tail.py"

    # A large head/base edit exceeds the delta bloat budget and compacts through a
    # full self-contained prompt instead of using the previous response chain.
    cold_lines = "\n".join(f"COLD_VALUE_{index} = {index + 1000}" for index in range(260))
    (tmp_path / "a_cold.py").write_text(cold_lines + "\n", encoding="utf-8")
    fourth = ask_json(tmp_path, "fourth")
    assert fourth["strategy"] in {"KEEP_ORDER", "REORDER"}
    fourth_client = FakeSubQClient.instances[-1]
    assert fourth_client.calls[0]["use_session"] is False
    assert "COLD_VALUE_0 = 1000" in fourth_client.calls[0]["prompt"]
    state = load_index(tmp_path)
    assert state is not None
    assert state.delta_queue == []

    # Expired response ids are cleared, persisted, and retried exactly once as a
    # full prompt. Intercept save_index so the intermediate cleared state is visible.
    real_save_index = __import__("subq_archivist.cli", fromlist=["save_index"]).save_index
    saved_states = []

    def recording_save(index, repo_path=None):
        saved_states.append((len(index.delta_queue), index.session.last_response_id, index.session.turn_count))
        return real_save_index(index, repo_path)

    monkeypatch.setattr("subq_archivist.cli.save_index", recording_save)
    FakeSubQClient.fail_next = SubQAPIError("SubQ API HTTP 400: previous_response_id expired")
    fifth = ask_json(tmp_path, "fifth")
    assert fifth["error"] is None
    fifth_client = FakeSubQClient.instances[-1]
    assert len(fifth_client.calls) == 2
    assert fifth_client.calls[0]["use_session"] is True
    assert fifth_client.calls[1]["use_session"] is False
    assert "COLD_VALUE_0" in fifth_client.calls[1]["prompt"]
    assert fifth_client.reset_count == 1
    assert any(delta_len == 0 and response_id is None and turn_count == 0 for delta_len, response_id, turn_count in saved_states)


def test_ask_json_api_error_exits_2_after_emitting_json(tmp_path: Path, fake_client):
    write_initial_repo(tmp_path)
    FakeSubQClient.always_fail = SubQAPIError("SubQ API HTTP 500: backend exploded")
    result = runner.invoke(app, ["ask", "q", "--repo", str(tmp_path), "--json"])
    assert result.exit_code == 2
    payload = json.loads(result.stdout)
    assert "backend exploded" in payload["error"]
    assert payload["answer"] == ""
    metric = json.loads((tmp_path / ".archivist" / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
    assert "backend exploded" in metric["error"]


def test_ask_json_non_empty_length_response_warns_and_records_incomplete(tmp_path: Path, fake_client):
    write_initial_repo(tmp_path)
    FakeSubQClient.incomplete_next = True
    result = runner.invoke(app, ["ask", "q", "--repo", str(tmp_path), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["answer"] == "partial answer"
    assert payload["incomplete"] is True
    assert payload["finish_reason"] == "length"
    assert payload["status"] == "incomplete"
    assert "truncated" in result.stderr

    metrics_text = (tmp_path / ".archivist" / "metrics.jsonl").read_text(encoding="utf-8")
    metric = json.loads(metrics_text.strip().splitlines()[-1])
    assert metric["incomplete"] is True
    assert metric["finish_reason"] == "length"
    assert metric["status"] == "incomplete"


def test_stale_append_delta_recovers_with_compacted_full_prompt(tmp_path: Path, fake_client):
    write_initial_repo(tmp_path)
    first = ask_json(tmp_path, "first")
    assert first["error"] is None

    (tmp_path / "z_tail.py").write_text("def tail_value():\n    return 2\n", encoding="utf-8")
    FakeSubQClient.fail_next = SubQAPIError("SubQ API HTTP 400: previous_response_id expired")
    result = runner.invoke(app, ["ask", "what changed", "--repo", str(tmp_path), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["error"] is None
    assert payload["session_recovered"] is True

    client = FakeSubQClient.instances[-1]
    assert len(client.calls) == 2
    assert client.calls[0]["use_session"] is True
    assert "[DELTA UPDATE #" in client.calls[0]["prompt"]
    assert client.calls[1]["use_session"] is False
    assert "[DELTA UPDATE #" not in client.calls[1]["prompt"]
    assert "COLD_VALUE_0" in client.calls[1]["prompt"]
    assert "return 2" in client.calls[1]["prompt"]

    state = load_index(tmp_path)
    assert state is not None
    assert state.delta_queue == []
    assert state.session.turn_count == 1
    assert state.session.last_response_id is not None


def test_ask_human_mode_api_error_exits_2(tmp_path: Path, fake_client):
    write_initial_repo(tmp_path)
    FakeSubQClient.always_fail = SubQAPIError("SubQ API HTTP 500: backend exploded")
    result = runner.invoke(app, ["ask", "q", "--repo", str(tmp_path)])
    assert result.exit_code == 2
    assert "telemetry" in result.stdout
    assert "backend exploded" in result.stderr
