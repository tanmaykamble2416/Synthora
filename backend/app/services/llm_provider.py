"""LLM generation (Day 9, Phase B): a provider-independent interface and its implementations.

  LLMProvider                 the interface the RAG service depends on (name, model, generate()).
  DisabledLLMProvider         the default (LLM_PROVIDER=disabled): never makes a network call;
                              every generate() raises LLMNotConfigured.
  OpenAICompatibleProvider    POST {LLM_BASE_URL}/chat/completions, the OpenAI Chat Completions
                              format. Local Ollama first (http://127.0.0.1:11434/v1, no key);
                              hosted OpenAI-compatible services work by configuration alone.
  build_llm_provider()        picks one from the settings.

Safety:
  * Nothing calls out unless LLM_PROVIDER=openai_compatible is configured.
  * The API key is only ever sent as an Authorization header. It is never logged, never part
    of an error message and never shown by repr().
  * Prompts and generated text are never logged; logs carry provider, model, status, latency
    and token counts only.
  * Redirects are not followed (a key must not travel to another host), environment proxies
    and .netrc are not used, and the response body is capped at MAX_RESPONSE_BYTES.
  * LLM_TIMEOUT_SECONDS bounds the WHOLE request (connect, send, wait and read), not each phase.

Errors are provider-independent (LLMError subclasses, each with a fixed `code` and a `reason`);
their messages are fixed text plus an HTTP status at most, never a response body, which could
echo the prompt. Mapping them to HTTP responses is the RAG layer's job.
"""

import asyncio
import json
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

import httpx2 as httpx
from pydantic import SecretStr

from app.core.config import Settings

logger = logging.getLogger(__name__)

ChatRole = Literal["system", "user", "assistant"]
CHAT_ROLES: tuple[ChatRole, ...] = ("system", "user", "assistant")

TEMPERATURE_MIN, TEMPERATURE_MAX = 0.0, 2.0
MAX_OUTPUT_TOKENS_MIN, MAX_OUTPUT_TOKENS_MAX = 1, 8192
MAX_RESPONSE_BYTES = 2 * 1024 * 1024  # an 8192-token answer is far below this
CONNECT_TIMEOUT_SECONDS = 10.0
_MODEL_NAME_MAX = 200


# --- requests and results ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: ChatRole
    content: str

    def __post_init__(self) -> None:
        if self.role not in CHAT_ROLES:
            raise ValueError(f"role must be one of {CHAT_ROLES}")
        if not isinstance(self.content, str) or not self.content.strip():
            raise ValueError("message content must be a non-empty string")


@dataclass(frozen=True, slots=True)
class GenerationRequest:
    """One chat completion. temperature / max_output_tokens = None: the provider's configured value."""

    messages: tuple[ChatMessage, ...]
    temperature: float | None = None
    max_output_tokens: int | None = None

    def __post_init__(self) -> None:
        if not self.messages or not all(isinstance(m, ChatMessage) for m in self.messages):
            raise ValueError("messages must be a non-empty tuple of ChatMessage")
        if self.temperature is not None and not TEMPERATURE_MIN <= self.temperature <= TEMPERATURE_MAX:
            raise ValueError(f"temperature must be between {TEMPERATURE_MIN} and {TEMPERATURE_MAX}")
        if self.max_output_tokens is not None and not (
            MAX_OUTPUT_TOKENS_MIN <= self.max_output_tokens <= MAX_OUTPUT_TOKENS_MAX
        ):
            raise ValueError(f"max_output_tokens must be between {MAX_OUTPUT_TOKENS_MIN} and {MAX_OUTPUT_TOKENS_MAX}")


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """As REPORTED by the provider (None when it does not say)."""

    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class GenerationResult:
    text: str  # stripped, never empty
    provider: str  # e.g. "openai_compatible", "fake": never claims to be something it is not
    model: str  # as reported by the provider, else the configured model
    finish_reason: str | None  # "stop", "length" (output cut at max tokens), ... or None
    usage: TokenUsage = field(default_factory=TokenUsage)
    latency_ms: int = 0


# --- errors -----------------------------------------------------------------------------------------


class LLMError(Exception):
    """Base class. `code` is fixed per class; `reason` narrows it; `message` is safe to show."""

    code = "llm_error"

    def __init__(self, reason: str, message: str, *, http_status: int | None = None) -> None:
        super().__init__(message)
        self.reason = reason
        self.message = message
        self.http_status = http_status


class LLMNotConfigured(LLMError):
    code = "not_configured"


class LLMUnavailable(LLMError):
    """The provider could not be used: connection failed, authentication rejected, model or
    endpoint not found, rate limited, server error, redirect, or the request was rejected."""

    code = "unavailable"


class LLMTimeout(LLMError):
    code = "timeout"


class LLMInvalidResponse(LLMError):
    """The provider answered 200 but not with a usable chat completion."""

    code = "invalid_response"


# --- the interface ----------------------------------------------------------------------------------


@runtime_checkable
class LLMProvider(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def model(self) -> str: ...

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        """Raises LLMError subclasses only (and ValueError for an invalid request)."""
        ...


class DisabledLLMProvider:
    """LLM_PROVIDER=disabled: no network access at all."""

    name = "disabled"
    model = ""

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        raise LLMNotConfigured(
            "disabled", "LLM generation is not configured (LLM_PROVIDER=disabled)."
        )


class _ResponseTooLarge(Exception):
    pass


class OpenAICompatibleProvider:
    name = "openai_compatible"

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: SecretStr | None = None,
        temperature: float = 0.1,
        max_output_tokens: int = 800,
        timeout_seconds: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
    ) -> None:
        if not model or len(model) > _MODEL_NAME_MAX:
            raise ValueError("model must be a non-empty model name")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        GenerationRequest((ChatMessage("user", "x"),), temperature, max_output_tokens)  # validates both
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key
        self._temperature = float(temperature)
        self._max_output_tokens = int(max_output_tokens)
        self._timeout_seconds = float(timeout_seconds)
        self._transport = transport
        self._max_response_bytes = max_response_bytes

    @property
    def model(self) -> str:
        return self._model

    def __repr__(self) -> str:  # never the key
        key = "set" if self._api_key is not None else "none"
        return f"OpenAICompatibleProvider(base_url={self._base_url!r}, model={self._model!r}, api_key={key})"

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        body = {
            "model": self._model,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "temperature": self._temperature if request.temperature is None else request.temperature,
            "max_tokens": self._max_output_tokens if request.max_output_tokens is None else request.max_output_tokens,
            "stream": False,
        }
        started = time.perf_counter()
        try:
            async with asyncio.timeout(self._timeout_seconds):  # the whole request, not each phase
                status, raw = await self._post(body)
        except (TimeoutError, httpx.TimeoutException):
            raise self._failed(LLMTimeout("timeout", f"The LLM did not answer within {self._timeout_seconds:g} s."),
                               started) from None
        except _ResponseTooLarge:
            raise self._failed(LLMInvalidResponse("too_large", "The LLM response was too large."), started) from None
        except httpx.TransportError:
            raise self._failed(LLMUnavailable("connection_failed", "Could not connect to the LLM provider."),
                               started) from None

        if status != 200:
            raise self._failed(_status_error(status), started)
        try:
            result = self._parse(raw, started)
        except LLMInvalidResponse as exc:
            raise self._failed(exc, started) from None
        logger.info(
            "LLM generation provider=%s model=%s status=200 latency_ms=%d input_tokens=%s output_tokens=%s finish=%s",
            self.name, result.model, result.latency_ms, result.usage.input_tokens, result.usage.output_tokens,
            result.finish_reason,
        )
        return result

    async def _post(self, body: dict) -> tuple[int, bytes]:
        headers = {"Accept": "application/json"}
        if self._api_key is not None:
            headers["Authorization"] = f"Bearer {self._api_key.get_secret_value()}"
        async with httpx.AsyncClient(
            base_url=self._base_url,
            transport=self._transport,
            timeout=httpx.Timeout(self._timeout_seconds, connect=min(CONNECT_TIMEOUT_SECONDS, self._timeout_seconds)),
            trust_env=False,  # no environment proxies or .netrc credentials
            follow_redirects=False,  # never carry the key to another location
        ) as client:
            async with client.stream("POST", "/chat/completions", json=body, headers=headers) as response:
                size, parts = 0, []
                async for part in response.aiter_bytes():
                    size += len(part)
                    if size > self._max_response_bytes:
                        raise _ResponseTooLarge
                    parts.append(part)
                return response.status_code, b"".join(parts)

    def _parse(self, raw: bytes, started: float) -> GenerationResult:
        try:
            data = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            raise _invalid("not_json", "The LLM response was not JSON.") from None
        if not isinstance(data, dict):
            raise _invalid("bad_shape", "The LLM response had an unexpected shape.")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise _invalid("no_choices", "The LLM response contained no answer.")
        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise _invalid("no_message", "The LLM response contained no message.")
        text = _message_text(message.get("content"))
        if text is None:
            raise _invalid("no_content", "The LLM response contained no text.")
        if not text.strip():
            raise _invalid("empty_content", "The LLM returned an empty answer.")
        finish = choices[0].get("finish_reason")
        reported_model = data.get("model")
        return GenerationResult(
            text=text.strip(),
            provider=self.name,
            model=reported_model if isinstance(reported_model, str) and 0 < len(reported_model) <= _MODEL_NAME_MAX
            else self._model,
            finish_reason=finish if isinstance(finish, str) and len(finish) <= 50 else None,
            usage=_usage(data.get("usage")),
            latency_ms=_elapsed_ms(started),
        )

    def _failed(self, exc: LLMError, started: float) -> LLMError:
        logger.warning(
            "LLM generation failed provider=%s model=%s code=%s reason=%s status=%s latency_ms=%d",
            self.name, self._model, exc.code, exc.reason, exc.http_status, _elapsed_ms(started),
        )
        return exc


def build_llm_provider(settings: Settings, *, transport: httpx.AsyncBaseTransport | None = None) -> LLMProvider:
    """The configured provider. LLM_PROVIDER=disabled (the default) never touches the network."""
    if settings.llm_provider == "disabled":
        return DisabledLLMProvider()
    return OpenAICompatibleProvider(
        base_url=settings.llm_base_url,
        model=settings.llm_model or "",
        api_key=settings.llm_api_key,
        temperature=settings.llm_temperature,
        max_output_tokens=settings.llm_max_output_tokens,
        timeout_seconds=settings.llm_timeout_seconds,
        transport=transport,
    )


# --- helpers -------------------------------------------------------------------------------------------


def _status_error(status: int) -> LLMError:
    if status in (408, 504):
        return LLMTimeout("provider_timeout", f"The LLM provider timed out (HTTP {status}).", http_status=status)
    if status in (401, 403):
        return LLMUnavailable("auth_rejected", f"The LLM provider rejected the credentials (HTTP {status}).",
                              http_status=status)
    if status == 404:
        return LLMUnavailable("not_found", "The LLM endpoint or model was not found (HTTP 404); check LLM_BASE_URL "
                              "and LLM_MODEL.", http_status=status)
    if status == 429:
        return LLMUnavailable("rate_limited", "The LLM provider is rate limiting requests (HTTP 429).",
                              http_status=status)
    if 300 <= status < 400:
        return LLMUnavailable("redirect_refused", f"The LLM provider redirected the request (HTTP {status}); "
                              "redirects are not followed.", http_status=status)
    if status >= 500:
        return LLMUnavailable("server_error", f"The LLM provider failed (HTTP {status}).", http_status=status)
    return LLMUnavailable("request_rejected", f"The LLM provider rejected the request (HTTP {status}).",
                          http_status=status)


def _invalid(reason: str, message: str) -> LLMInvalidResponse:
    return LLMInvalidResponse(reason, message, http_status=200)


def _message_text(content: object) -> str | None:
    """content is a string, or (some providers) a list of parts of which the text parts count."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = [p["text"] for p in content if isinstance(p, dict) and p.get("type") == "text"
                 and isinstance(p.get("text"), str)]
        return "".join(texts) if texts else None
    return None


def _usage(usage: object) -> TokenUsage:
    if not isinstance(usage, dict):
        return TokenUsage()

    def count(key: str) -> int | None:
        value = usage.get(key)
        return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None

    return TokenUsage(input_tokens=count("prompt_tokens"), output_tokens=count("completion_tokens"))


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


__all__: Sequence[str] = (
    "CHAT_ROLES", "ChatMessage", "DisabledLLMProvider", "GenerationRequest", "GenerationResult", "LLMError",
    "LLMInvalidResponse", "LLMNotConfigured", "LLMProvider", "LLMTimeout", "LLMUnavailable",
    "OpenAICompatibleProvider", "TokenUsage", "build_llm_provider",
)
