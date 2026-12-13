"""SubQ Savant 1.4 HTTP client with strict API-parameter compliance."""

from __future__ import annotations

import json
import os
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Literal

import httpx

from .tokenizer import total_cost_usd

DEFAULT_BASE_URL = "https://api.subq.ai/v1"
DEFAULT_MODEL = "subq-savant-1.4"
VALID_EFFORTS = {"low", "high", "max"}
RETRYABLE_STATUSES = {429, 502, 503, 504, 529}

_SECRET_PATTERNS = (
    re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE),
    re.compile(r"\b(?:sk|subq)[-_][A-Za-z0-9][A-Za-z0-9._-]*\b", re.IGNORECASE),
)


def redact_sensitive_text(text: object, api_key: str | None = None) -> str:
    """Redact API keys and bearer tokens before text reaches stderr/JSONL logs."""

    value = str(text)
    for pattern in _SECRET_PATTERNS:
        value = pattern.sub(lambda match: "Bearer [REDACTED]" if match.group(0).lower().startswith("bearer") else "[REDACTED_API_KEY]", value)
    if api_key:
        value = value.replace(api_key, "[REDACTED_API_KEY]")
    return value


def _retry_after_seconds(response: httpx.Response) -> float:
    value = response.headers.get("Retry-After", "")
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return 0.0


class SubQAPIError(RuntimeError):
    """HTTP or protocol error returned by the SubQ API."""


class EmptyOrIncompleteResponseError(SubQAPIError):
    """Visible content was empty because generation stopped incomplete/length-limited."""


@dataclass(slots=True)
class SubQResponse:
    """Normalized response and usage telemetry across Responses and Chat APIs."""

    text: str
    prompt_tokens: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    latency_ms: float = 0.0
    response_id: str | None = None
    conversation_id: str | None = None
    finish_reason: str | None = None
    status: str | None = None
    incomplete: bool = False
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def cost_usd(self) -> float:
        return total_cost_usd(self.input_tokens or self.prompt_tokens, self.cached_tokens, self.output_tokens or self.completion_tokens)


def _nested_int(mapping: dict[str, Any], *paths: str) -> int:
    """Fetch the first integer found at dotted paths such as ``a.b``."""

    for path in paths:
        value: Any = mapping
        for part in path.split("."):
            if not isinstance(value, dict) or part not in value:
                value = None
                break
            value = value[part]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return int(value)
    return 0


def normalize_usage(payload: dict[str, Any]) -> tuple[int, int, int, int, int]:
    """Normalize usage fields from either supported endpoint.

    Returns ``(input_tokens, cached_tokens, output_tokens, reasoning_tokens,
    prompt_tokens)``. The duplicated input/prompt values make downstream telemetry
    endpoint-agnostic while retaining the API's original terminology.
    """

    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    input_tokens = _nested_int(usage, "input_tokens", "prompt_tokens")
    cached = _nested_int(
        usage,
        "input_tokens_details.cached_tokens",
        "prompt_tokens_details.cached_tokens",
        "cached_tokens",
    )
    output_tokens = _nested_int(usage, "output_tokens", "completion_tokens")
    reasoning = _nested_int(
        usage,
        "output_tokens_details.reasoning_tokens",
        "completion_tokens_details.reasoning_tokens",
        "reasoning_tokens",
    )
    prompt_tokens = _nested_int(usage, "prompt_tokens", "input_tokens")
    return input_tokens, cached, output_tokens, reasoning, prompt_tokens


def extract_response_text(payload: dict[str, Any]) -> str:
    """Extract visible assistant text from a Responses API payload.

    Responses ``output`` arrays may contain reasoning items ahead of the actual
    assistant message. Only the final ``type == "message"`` item is visible answer
    text, and only textual content parts may be concatenated.
    """

    output = payload.get("output")
    if isinstance(output, list):
        message_items = [item for item in output if isinstance(item, dict) and item.get("type") == "message"]
        if message_items:
            item = message_items[-1]
            chunks: list[str] = []
            content = item.get("content")
            if isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    if part.get("type") in {"output_text", "text"} and isinstance(part.get("text"), str):
                        chunks.append(part["text"])
            return "".join(chunks)
        # Once a structured output array is present, never fall back to the
        # top-level convenience string: trusting it here could reintroduce
        # reasoning or other non-message output into the visible answer.
        return ""
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            return message["content"]
    return ""


class SubQClient:
    """Small synchronous client for SubQ Savant 1.4.

    The client intentionally omits restricted values instead of relying on server
    defaults being forgiving: no ``temperature`` key is ever emitted, effort is
    validated as low/high/max, and output token caps are either omitted or >=16384.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        timeout: float = 300.0,
        max_retries: int = 4,
        backoff_base: float = 0.5,
        client: httpx.Client | None = None,
        sleep_func: Callable[[float], None] = time.sleep,
    ) -> None:
        self.api_key = api_key or os.environ.get("SUBQ_API_KEY")
        if not self.api_key:
            raise ValueError("SUBQ_API_KEY is required (or pass api_key explicitly)")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_retries = max(0, max_retries)
        self.backoff_base = backoff_base
        self.sleep_func = sleep_func
        self.last_response_id: str | None = None
        self.conversation_id: str | None = None
        self._owns_client = client is None
        self.client = client or httpx.Client(
            base_url=self.base_url,
            timeout=timeout,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> "SubQClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def reset_session(self) -> None:
        self.last_response_id = None
        self.conversation_id = None

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def _redact(self, text: object) -> str:
        return redact_sensitive_text(text, self.api_key)

    def _request(self, method: str, path: str, json: dict[str, Any]) -> dict[str, Any]:
        attempts = self.max_retries + 1
        for attempt in range(attempts):
            started = time.perf_counter()
            try:
                response = self.client.request(method, path, json=json, headers=self._headers())
                if response.status_code in RETRYABLE_STATUSES and attempt < attempts - 1:
                    self._sleep_before_retry(attempt, response=response)
                    continue
                if response.status_code >= 400:
                    detail = self._redact(response.text[:500])
                    raise SubQAPIError(f"SubQ API HTTP {response.status_code}: {detail}")
                payload = response.json()
                if not isinstance(payload, dict):
                    raise SubQAPIError("SubQ API returned a non-object JSON payload")
                payload["_latency_ms"] = (time.perf_counter() - started) * 1000.0
                return payload
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt < attempts - 1:
                    self._sleep_before_retry(attempt)
                    continue
                raise SubQAPIError(f"SubQ API transport failure: {self._redact(exc)}") from exc

    def _request_stream_responses(self, path: str, json_payload: dict[str, Any]) -> dict[str, Any]:
        """Execute POST /responses over SSE stream to survive >100s cold 1M-4M prefills."""
        stream_payload = dict(json_payload)
        stream_payload["stream"] = True
        attempts = self.max_retries + 1
        for attempt in range(attempts):
            started = time.perf_counter()
            try:
                with self.client.stream("POST", path, json=stream_payload, headers=self._headers()) as response:
                    if response.status_code in RETRYABLE_STATUSES and attempt < attempts - 1:
                        response.read()
                        self._sleep_before_retry(attempt, response=response)
                        continue
                    if response.status_code >= 400:
                        detail = self._redact(response.read().decode("utf-8", errors="replace")[:500])
                        raise SubQAPIError(f"SubQ API HTTP {response.status_code}: {detail}")
                    completed_payload: dict[str, Any] | None = None
                    for line in response.iter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        raw_data = line[5:].strip()
                        if not raw_data or raw_data == "[DONE]":
                            continue
                        try:
                            event = json.loads(raw_data)
                        except json.JSONDecodeError:
                            continue
                        etype = event.get("type")
                        if etype in {"response.completed", "response.incomplete", "response.failed"}:
                            resp_obj = event.get("response")
                            if isinstance(resp_obj, dict):
                                completed_payload = resp_obj
                    if completed_payload is None:
                        raise SubQAPIError("SubQ SSE stream ended without a terminal response event")
                    completed_payload["_latency_ms"] = (time.perf_counter() - started) * 1000.0
                    return completed_payload
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt < attempts - 1:
                    self._sleep_before_retry(attempt)
                    continue
                raise SubQAPIError(f"SubQ API transport failure: {self._redact(exc)}") from exc
        raise SubQAPIError("SubQ API streaming request exhausted retries")

    def _sleep_before_retry(self, attempt: int, *, response: httpx.Response | None = None) -> None:
        computed = self.backoff_base * (2**attempt) + random.uniform(0.0, self.backoff_base / 2)
        server_delay = _retry_after_seconds(response) if response is not None and response.status_code == 429 else 0.0
        self.sleep_func(max(computed, server_delay))

    @staticmethod
    def _validate_effort(effort: str) -> str:
        normalized = effort.lower()
        if normalized not in VALID_EFFORTS:
            raise ValueError("reasoning effort must be one of: low, high, max")
        return normalized

    @staticmethod
    def _validate_max_tokens(value: int | None) -> int | None:
        if value is not None and value < 16384:
            raise ValueError("max output tokens must be omitted or >= 16384")
        return value

    def create_response(
        self,
        input_text: str | list[dict[str, Any]],
        *,
        model: str | None = None,
        effort: str = "low",
        max_output_tokens: int | None = None,
        previous_response_id: str | None = None,
        use_session: bool = True,
        temperature: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> SubQResponse:
        """Call ``POST /responses`` with optional stateful response chaining."""

        effort = self._validate_effort(effort)
        max_output_tokens = self._validate_max_tokens(max_output_tokens)
        payload: dict[str, Any] = {
            "model": model or self.model,
            "input": input_text,
            "reasoning": {"effort": effort},
        }
        if max_output_tokens is not None:
            payload["max_output_tokens"] = max_output_tokens
        previous = previous_response_id if previous_response_id is not None else (self.last_response_id if use_session else None)
        if previous:
            payload["previous_response_id"] = previous
        if extra:
            payload.update(extra)
        # Hard compliance invariant: never serialize temperature, even if supplied
        # through a caller's extra mapping by mistake.
        payload.pop("temperature", None)

        # Use SSE streaming for large (>500K-char) payloads or when SUBQ_STREAM_RESPONSES=1
        # so HTTP 200 headers arrive immediately instead of timing out idle on 1M-4M prefills.
        use_stream = (
            payload.get("stream") is not False
            and (
                os.environ.get("SUBQ_STREAM_RESPONSES") == "1"
                or (isinstance(input_text, str) and len(input_text) > 500_000)
            )
        )
        if use_stream:
            raw = self._request_stream_responses("/responses", payload)
        else:
            raw = self._request("POST", "/responses", payload)
        return self._normalize_response(raw, endpoint="responses", update_session=payload.get("store") is not False)

    def create_chat_completion(
        self,
        messages: Iterable[dict[str, str]],
        *,
        model: str | None = None,
        effort: str = "low",
        max_tokens: int | None = None,
        temperature: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> SubQResponse:
        """Call stateless ``POST /chat/completions``."""

        effort = self._validate_effort(effort)
        max_tokens = self._validate_max_tokens(max_tokens)
        payload: dict[str, Any] = {
            "model": model or self.model,
            "messages": list(messages),
            "reasoning_effort": effort,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if extra:
            payload.update(extra)
        payload.pop("temperature", None)
        raw = self._request("POST", "/chat/completions", payload)
        return self._normalize_response(raw, endpoint="chat")

    def ask(
        self,
        prompt: str,
        *,
        endpoint: Literal["responses", "chat"] = "responses",
        effort: str = "low",
        model: str | None = None,
        use_session: bool = True,
    ) -> SubQResponse:
        """Convenience method for one user prompt on either endpoint."""

        if endpoint == "responses":
            return self.create_response(prompt, model=model, effort=effort, use_session=use_session)
        if endpoint == "chat":
            return self.create_chat_completion([{"role": "user", "content": prompt}], model=model, effort=effort)
        raise ValueError("endpoint must be 'responses' or 'chat'")

    # Endpoint-named convenience aliases.
    responses = create_response
    chat_completions = create_chat_completion

    def _normalize_response(self, payload: dict[str, Any], *, endpoint: str, update_session: bool = True) -> SubQResponse:
        input_tokens, cached, output_tokens, reasoning, prompt_tokens = normalize_usage(payload)
        text = extract_response_text(payload)
        status = payload.get("status") if isinstance(payload.get("status"), str) else None
        finish_reason = None
        choices = payload.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            value = choices[0].get("finish_reason")
            finish_reason = value if isinstance(value, str) else None
        incomplete = status == "incomplete" or finish_reason == "length"
        if status == "failed":
            error_payload = payload.get("error")
            detail = json.dumps(error_payload, sort_keys=True) if isinstance(error_payload, dict) else str(error_payload or "unknown error")
            raise SubQAPIError(f"SubQ response failed: {self._redact(detail)}")
        response_id = payload.get("id") if isinstance(payload.get("id"), str) else None
        conversation_id = payload.get("conversation_id") if isinstance(payload.get("conversation_id"), str) else None
        if conversation_id is None:
            conversation_value = payload.get("conversation")
            if isinstance(conversation_value, dict):
                value = conversation_value.get("id")
                conversation_id = value if isinstance(value, str) else None
            elif isinstance(conversation_value, str):
                conversation_id = conversation_value
        if update_session and response_id and endpoint == "responses":
            self.last_response_id = response_id
        if update_session and conversation_id:
            self.conversation_id = conversation_id
        result = SubQResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            input_tokens=input_tokens,
            cached_tokens=cached,
            completion_tokens=output_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning,
            latency_ms=float(payload.get("_latency_ms", 0.0)),
            response_id=response_id,
            conversation_id=conversation_id,
            finish_reason=finish_reason,
            status=status,
            incomplete=incomplete,
            raw={key: value for key, value in payload.items() if key != "_latency_ms"},
        )
        if not text and incomplete:
            raise EmptyOrIncompleteResponseError(
                f"SubQ response was empty with status={status!r}, finish_reason={finish_reason!r}"
            )
        return result


# Compatibility/convenience aliases.
Client = SubQClient
SavantClient = SubQClient
