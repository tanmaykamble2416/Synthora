"""LLM provider abstraction (Day 9, Phase B). No network: every HTTP exchange goes through an
httpx MockTransport, and the responses below imitate an OpenAI-compatible server (Ollama's
/v1/chat/completions). These tests prove the adapter's contract, NOT real connectivity.
"""

import asyncio
import json
import logging
import time

import httpx2 as httpx
import pytest
from pydantic import SecretStr

from app.core.config import Settings
from app.services.llm_provider import (
    ChatMessage,
    DisabledLLMProvider,
    GenerationRequest,
    LLMInvalidResponse,
    LLMNotConfigured,
    LLMProvider,
    LLMTimeout,
    LLMUnavailable,
    OpenAICompatibleProvider,
    build_llm_provider,
)
from tests.fake_llm import FakeLLMProvider

BASE_URL = "http://127.0.0.1:11434/v1"
MODEL = "llama3.1:8b"
KEY = "sk-test-SECRET-key-123"
PROMPT_SECRET = "PROMPT-TEXT-MUST-NOT-BE-LOGGED"
ANSWER_SECRET = "ANSWER-TEXT-MUST-NOT-BE-LOGGED"
REQUEST = GenerationRequest((ChatMessage("system", "Follow the rules."), ChatMessage("user", PROMPT_SECRET)))


def _completion(content: object = f"{ANSWER_SECRET} [S1]", **overrides: object) -> dict:
    body: dict = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": MODEL,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 42, "completion_tokens": 7, "total_tokens": 49},
    }
    body.update(overrides)
    return body


class Recorder:
    """A MockTransport handler that records requests and returns a fixed response."""

    def __init__(self, response: httpx.Response | None = None) -> None:
        self.response = response or httpx.Response(200, json=_completion())
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.response


def _provider(handler, **kwargs) -> OpenAICompatibleProvider:
    kwargs.setdefault("base_url", BASE_URL)
    kwargs.setdefault("model", MODEL)
    return OpenAICompatibleProvider(transport=httpx.MockTransport(handler), **kwargs)


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {"postgres_user": "u", "postgres_password": "p", "postgres_db": "d",
                                 "jwt_secret_key": "a-valid-test-secret-that-is-long-enough-123456"}
    values.update(overrides)
    return Settings(_env_file=None, **values)


# --- the request ----------------------------------------------------------------------------------------


async def test_sends_an_openai_chat_completions_request() -> None:
    recorder = Recorder()
    result = await _provider(recorder, temperature=0.2, max_output_tokens=300).generate(REQUEST)

    (request,) = recorder.requests
    assert (request.method, str(request.url)) == ("POST", f"{BASE_URL}/chat/completions")
    assert request.headers["accept"] == "application/json"
    assert request.headers["content-type"] == "application/json"
    assert "authorization" not in request.headers  # Ollama: no key, no header
    assert json.loads(request.content) == {
        "model": MODEL,
        "messages": [{"role": "system", "content": "Follow the rules."}, {"role": "user", "content": PROMPT_SECRET}],
        "temperature": 0.2,
        "max_tokens": 300,
        "stream": False,
    }
    assert (result.text, result.provider, result.model, result.finish_reason) == (
        f"{ANSWER_SECRET} [S1]", "openai_compatible", MODEL, "stop"
    )
    assert (result.usage.input_tokens, result.usage.output_tokens) == (42, 7)
    assert result.latency_ms >= 0


async def test_per_request_values_override_the_configured_ones() -> None:
    recorder = Recorder()
    request = GenerationRequest(REQUEST.messages, temperature=0.0, max_output_tokens=50)
    await _provider(recorder, temperature=0.7, max_output_tokens=800).generate(request)
    body = json.loads(recorder.requests[0].content)
    assert (body["temperature"], body["max_tokens"]) == (0.0, 50)


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("https://api.example.com/v1/", "https://api.example.com/v1/chat/completions"),
        ("https://gateway.example.com/openai/v1", "https://gateway.example.com/openai/v1/chat/completions"),
        ("http://localhost:1234/v1", "http://localhost:1234/v1/chat/completions"),
    ],
)
async def test_the_endpoint_is_appended_to_the_base_url(base_url: str, expected: str) -> None:
    recorder = Recorder()
    await _provider(recorder, base_url=base_url).generate(REQUEST)
    assert str(recorder.requests[0].url) == expected


async def test_the_api_key_is_only_sent_as_a_bearer_header(caplog) -> None:
    caplog.set_level(logging.DEBUG)
    recorder = Recorder()
    provider = _provider(recorder, base_url="https://api.example.com/v1", api_key=SecretStr(KEY))
    await provider.generate(REQUEST)
    request = recorder.requests[0]
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert KEY not in request.content.decode()
    assert KEY not in repr(provider) and "api_key=set" in repr(provider)

    rejected = _provider(Recorder(httpx.Response(401, json={"error": f"bad key {KEY}"})),
                         base_url="https://api.example.com/v1", api_key=SecretStr(KEY))
    with pytest.raises(LLMUnavailable) as caught:
        await rejected.generate(REQUEST)
    assert KEY not in str(caught.value) and KEY not in caplog.text


# --- responses -------------------------------------------------------------------------------------------


async def test_content_parts_missing_usage_and_missing_model_are_handled() -> None:
    parts = [
        {"type": "text", "text": "Part one, "}, {"type": "image_url", "image_url": {}}, {"type": "text", "text": "two."}
    ]
    body = _completion(parts)
    del body["usage"], body["model"]
    body["choices"][0]["finish_reason"] = None
    result = await _provider(Recorder(httpx.Response(200, json=body))).generate(REQUEST)
    assert (result.text, result.model, result.finish_reason) == ("Part one, two.", MODEL, None)
    assert (result.usage.input_tokens, result.usage.output_tokens) == (None, None)


async def test_a_truncated_answer_reports_finish_reason_length() -> None:
    body = _completion("Cut off mid")
    body["choices"][0]["finish_reason"] = "length"
    result = await _provider(Recorder(httpx.Response(200, json=body))).generate(REQUEST)
    assert result.finish_reason == "length"


@pytest.mark.parametrize(
    ("status", "error", "reason"),
    [
        (400, LLMUnavailable, "request_rejected"),
        (401, LLMUnavailable, "auth_rejected"),
        (403, LLMUnavailable, "auth_rejected"),
        (404, LLMUnavailable, "not_found"),
        (408, LLMTimeout, "provider_timeout"),
        (422, LLMUnavailable, "request_rejected"),
        (429, LLMUnavailable, "rate_limited"),
        (500, LLMUnavailable, "server_error"),
        (502, LLMUnavailable, "server_error"),
        (503, LLMUnavailable, "server_error"),
        (504, LLMTimeout, "provider_timeout"),
    ],
)
async def test_http_errors_map_to_provider_independent_errors(status, error, reason) -> None:
    echo = {"error": {"message": f"model said: {PROMPT_SECRET}"}}  # providers may echo the prompt
    with pytest.raises(error) as caught:
        await _provider(Recorder(httpx.Response(status, json=echo))).generate(REQUEST)
    assert (caught.value.reason, caught.value.http_status) == (reason, status)
    assert PROMPT_SECRET not in str(caught.value)  # the body never reaches the message
    assert str(status) in str(caught.value)


@pytest.mark.parametrize("status", [301, 302, 307, 308])
async def test_redirects_are_refused_not_followed(status: int) -> None:
    recorder = Recorder(httpx.Response(status, headers={"Location": "https://elsewhere.example/steal"}))
    provider = _provider(recorder, base_url="https://api.example.com/v1", api_key=SecretStr(KEY))
    with pytest.raises(LLMUnavailable) as caught:
        await provider.generate(REQUEST)
    assert caught.value.reason == "redirect_refused"
    assert len(recorder.requests) == 1  # the key never travelled to the other host


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        (b"not json at all", "not_json"),
        (b"<html>502 Bad Gateway</html>", "not_json"),
        (b"\xff\xfe\x00", "not_json"),
        (b"[1, 2, 3]", "bad_shape"),
        (b'{"choices": []}', "no_choices"),
        (b'{"choices": "nope"}', "no_choices"),
        (b'{"choices": [1]}', "no_choices"),
        (b'{"choices": [{"message": "text"}]}', "no_message"),
        (b'{"choices": [{"message": {"content": null}}]}', "no_content"),
        (b'{"choices": [{"message": {"content": 42}}]}', "no_content"),
        (b'{"choices": [{"message": {"content": [{"type": "image_url"}]}}]}', "no_content"),
        (b'{"choices": [{"message": {"content": "   \\n "}}]}', "empty_content"),
    ],
)
async def test_unusable_200_responses_are_invalid(raw: bytes, reason: str) -> None:
    with pytest.raises(LLMInvalidResponse) as caught:
        await _provider(Recorder(httpx.Response(200, content=raw))).generate(REQUEST)
    assert caught.value.reason == reason


async def test_an_oversized_response_is_rejected() -> None:
    big = httpx.Response(200, json=_completion("x" * 5000))
    with pytest.raises(LLMInvalidResponse) as caught:
        await _provider(Recorder(big), max_response_bytes=1000).generate(REQUEST)
    assert caught.value.reason == "too_large"


# --- transport failures and timeouts ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("exc", "error", "reason"),
    [
        (httpx.ConnectError("connection refused"), LLMUnavailable, "connection_failed"),
        (httpx.RemoteProtocolError("server disconnected"), LLMUnavailable, "connection_failed"),
        (httpx.ConnectTimeout("connect timed out"), LLMTimeout, "timeout"),
        (httpx.ReadTimeout("read timed out"), LLMTimeout, "timeout"),
    ],
)
async def test_transport_failures(exc, error, reason) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise exc

    with pytest.raises(error) as caught:
        await _provider(fail).generate(REQUEST)
    assert caught.value.reason == reason


async def test_the_timeout_bounds_the_whole_request() -> None:
    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return httpx.Response(200, json=_completion())

    started = time.perf_counter()
    with pytest.raises(LLMTimeout) as caught:
        await _provider(slow, timeout_seconds=0.2).generate(REQUEST)
    assert time.perf_counter() - started < 2
    assert caught.value.reason == "timeout" and "0.2 s" in str(caught.value)


# --- logging ---------------------------------------------------------------------------------------------


async def test_logs_carry_metadata_only(caplog) -> None:
    caplog.set_level(logging.DEBUG)
    await _provider(Recorder(), api_key=SecretStr(KEY)).generate(REQUEST)
    with pytest.raises(LLMUnavailable):
        await _provider(Recorder(httpx.Response(500, text=ANSWER_SECRET))).generate(REQUEST)
    messages = [r.getMessage() for r in caplog.records if r.name == "app.services.llm_provider"]
    assert any(m.startswith("LLM generation provider=openai_compatible model=llama3.1:8b status=200") for m in messages)
    assert any("code=unavailable reason=server_error status=500" in m for m in messages)
    for secret in (KEY, PROMPT_SECRET, ANSWER_SECRET):
        assert secret not in caplog.text


# --- validation, the disabled default, the factory and the fake -----------------------------------------------


def test_invalid_requests_and_settings_are_rejected() -> None:
    with pytest.raises(ValueError, match="role"):
        ChatMessage("tool", "x")  # type: ignore[arg-type]
    for content in ("", "   ", None):
        with pytest.raises(ValueError, match="content"):
            ChatMessage("user", content)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="messages"):
        GenerationRequest(())
    for kwargs in ({"temperature": -0.1}, {"temperature": 2.5}, {"max_output_tokens": 0},
                   {"max_output_tokens": 8193}):
        with pytest.raises(ValueError):
            GenerationRequest(REQUEST.messages, **kwargs)
    for kwargs in ({"model": ""}, {"model": "m" * 201}, {"timeout_seconds": 0}, {"temperature": 3.0},
                   {"max_output_tokens": 0}):
        with pytest.raises(ValueError):
            _provider(Recorder(), **kwargs)


async def test_the_disabled_provider_never_touches_the_network() -> None:
    provider = DisabledLLMProvider()
    with pytest.raises(LLMNotConfigured) as caught:
        await provider.generate(REQUEST)
    assert (caught.value.code, caught.value.reason) == ("not_configured", "disabled")
    assert str(caught.value) == "LLM generation is not configured (LLM_PROVIDER=disabled)."


async def test_the_factory_defaults_to_disabled_and_builds_the_configured_provider() -> None:
    assert isinstance(build_llm_provider(_settings()), DisabledLLMProvider)  # the default: no calls

    recorder = Recorder()
    settings = _settings(llm_provider="openai_compatible", llm_model="qwen2.5:7b", llm_temperature=0.3,
                         llm_max_output_tokens=123, llm_timeout_seconds=9)
    provider = build_llm_provider(settings, transport=httpx.MockTransport(recorder))
    assert isinstance(provider, OpenAICompatibleProvider) and provider.model == "qwen2.5:7b"
    await provider.generate(REQUEST)
    request = recorder.requests[0]
    assert str(request.url) == "http://127.0.0.1:11434/v1/chat/completions"
    body = json.loads(request.content)
    assert (body["model"], body["temperature"], body["max_tokens"]) == ("qwen2.5:7b", 0.3, 123)


async def test_every_provider_satisfies_the_interface() -> None:
    fake = FakeLLMProvider(lambda request: f"echo {len(request.messages)}")
    for provider in (DisabledLLMProvider(), _provider(Recorder()), fake):
        assert isinstance(provider, LLMProvider)
    result = await fake.generate(REQUEST)
    assert (result.text, result.provider, result.model) == ("echo 2", "fake", "fake-model")
    assert fake.requests == [REQUEST]
    failing = FakeLLMProvider(error=LLMTimeout("timeout", "slow"))
    with pytest.raises(LLMTimeout):
        await failing.generate(REQUEST)
    assert failing.requests == [REQUEST]
