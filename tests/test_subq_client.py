import pytest

from subq_archivist.subq_client import EmptyOrIncompleteResponseError, SubQClient


def responses_payload(response_id="resp_1", cached=0, input_tokens=100, output_tokens=20):
    return {
        "id": response_id,
        "status": "completed",
        "output": [{"type": "message", "content": [{"type": "output_text", "text": "answer"}]}],
        "usage": {
            "input_tokens": input_tokens,
            "input_tokens_details": {"cached_tokens": cached},
            "output_tokens": output_tokens,
            "output_tokens_details": {"reasoning_tokens": 7},
        },
    }


def test_responses_api_multi_turn_previous_response_id(httpx_mock):
    httpx_mock.add_response(json=responses_payload("resp_1"))
    httpx_mock.add_response(json=responses_payload("resp_2", cached=96))
    client = SubQClient(api_key="test", backoff_base=0)

    first = client.create_response("one", effort="low")
    second = client.create_response("two", effort="high")

    assert first.text == "answer"
    assert second.response_id == "resp_2"
    assert second.cached_tokens == 96
    assert second.reasoning_tokens == 7
    requests = httpx_mock.get_requests()
    assert len(requests) == 2
    first_json = requests[0].read().decode()
    second_json = requests[1].read().decode()
    assert '"temperature"' not in first_json
    assert '"effort":"low"' in first_json or '"effort": "low"' in first_json
    assert "previous_response_id" not in first_json
    assert "resp_1" in second_json
    assert "previous_response_id" in second_json


def test_chat_completions_usage_and_compliance(httpx_mock):
    httpx_mock.add_response(
        json={
            "id": "chatcmpl_1",
            "choices": [{"message": {"role": "assistant", "content": "chat answer"}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 200,
                "prompt_tokens_details": {"cached_tokens": 128},
                "completion_tokens": 30,
                "completion_tokens_details": {"reasoning_tokens": 9},
            },
        }
    )
    client = SubQClient(api_key="test", backoff_base=0)
    result = client.create_chat_completion([{"role": "user", "content": "hello"}], effort="max")

    assert result.text == "chat answer"
    assert result.prompt_tokens == 200
    assert result.input_tokens == 200
    assert result.cached_tokens == 128
    assert result.completion_tokens == 30
    assert result.reasoning_tokens == 9
    sent = httpx_mock.get_requests()[0].read().decode()
    assert '"temperature"' not in sent
    assert "reasoning_effort" in sent
    assert "max" in sent


def test_429_retry_backoff_then_success(httpx_mock):
    httpx_mock.add_response(status_code=429, json={"error": "rate limited"})
    httpx_mock.add_response(status_code=503, json={"error": "unavailable"})
    httpx_mock.add_response(json=responses_payload("retry-ok"))
    sleeps = []
    client = SubQClient(api_key="test", backoff_base=0.01, sleep_func=sleeps.append)
    result = client.create_response("hello")
    assert result.response_id == "retry-ok"
    assert len(httpx_mock.get_requests()) == 3
    assert len(sleeps) == 2
    assert sleeps[1] > sleeps[0]


def test_restricted_parameter_validation():
    client = SubQClient(api_key="test", backoff_base=0)
    with pytest.raises(ValueError, match="low, high, max"):
        client.create_response("x", effort="none")
    with pytest.raises(ValueError, match=">= 16384"):
        client.create_response("x", max_output_tokens=100)


def test_incomplete_empty_response_detected(httpx_mock):
    httpx_mock.add_response(
        json={
            "id": "bad",
            "status": "incomplete",
            "output": [],
            "usage": {"input_tokens": 10, "output_tokens": 0},
        }
    )
    client = SubQClient(api_key="test", backoff_base=0)
    with pytest.raises(EmptyOrIncompleteResponseError):
        client.create_response("x")


def test_reasoning_output_item_does_not_leak_into_answer(httpx_mock):
    payload = responses_payload("visible-only")
    payload["output"] = [
        {"type": "message", "content": [{"type": "output_text", "text": "older message"}]},
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "secret chain of thought"}]},
        {"type": "message", "content": [{"type": "output_text", "text": "visible answer"}]},
    ]
    httpx_mock.add_response(json=payload)
    client = SubQClient(api_key="test", backoff_base=0)
    result = client.create_response("x")
    assert result.text == "visible answer"
    assert "chain of thought" not in result.text
    assert "older message" not in result.text


def test_failed_responses_status_raises_api_error(httpx_mock):
    httpx_mock.add_response(
        json={
            "id": "failed-response",
            "status": "failed",
            "error": {"message": "model backend failed"},
            "output": [],
        }
    )
    client = SubQClient(api_key="test", backoff_base=0)
    from subq_archivist.subq_client import SubQAPIError

    with pytest.raises(SubQAPIError, match="response failed"):
        client.create_response("x")


def test_retry_after_header_extends_429_backoff(httpx_mock):
    httpx_mock.add_response(status_code=429, headers={"Retry-After": "2.5"}, json={"error": "rate limited"})
    httpx_mock.add_response(json=responses_payload("retry-after-ok"))
    sleeps = []
    client = SubQClient(api_key="test", backoff_base=0, sleep_func=sleeps.append)
    result = client.create_response("x")
    assert result.response_id == "retry-after-ok"
    assert sleeps == [2.5]


def test_api_error_redacts_secret_material(httpx_mock):
    secret = "subq_secret999"
    httpx_mock.add_response(status_code=400, json={"error": f"Bearer {secret} sk-test123 failed"})
    client = SubQClient(api_key=secret, backoff_base=0)
    from subq_archivist.subq_client import SubQAPIError

    with pytest.raises(SubQAPIError) as excinfo:
        client.create_response("x")
    rendered = str(excinfo.value)
    assert secret not in rendered
    assert "sk-test123" not in rendered
    assert "Bearer" not in rendered or "Bearer [REDACTED]" in rendered


def test_output_text_fallback_not_trusted_when_structured_output_has_no_message():
    from subq_archivist.subq_client import extract_response_text

    payload = {
        "output_text": "possibly aggregated reasoning",
        "output": [{"type": "reasoning", "content": [{"type": "reasoning_text", "text": "cot"}]}],
    }
    assert extract_response_text(payload) == ""


def test_top_level_output_text_is_not_used_as_response_text_fallback():
    from subq_archivist.subq_client import extract_response_text

    assert extract_response_text({"output_text": "unverified convenience text"}) == ""
