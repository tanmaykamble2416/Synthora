"""A deterministic LLM for tests (Day 9). Never touches the network; says it is "fake".

  FakeLLMProvider("answer [S1]")              always returns that text
  FakeLLMProvider(lambda request: ...)        computes the text from the request
  FakeLLMProvider(error=LLMTimeout(...))      raises instead

Every request is recorded in `.requests`, so tests can inspect the exact prompt that was sent.
"""

from collections.abc import Callable

from app.services.llm_provider import GenerationRequest, GenerationResult, LLMError, TokenUsage


class FakeLLMProvider:
    name = "fake"

    def __init__(
        self,
        reply: str | Callable[[GenerationRequest], str] = "Fake answer.",
        *,
        error: LLMError | None = None,
        model: str = "fake-model",
        finish_reason: str | None = "stop",
    ) -> None:
        self._reply = reply
        self.error = error
        self._model = model
        self.finish_reason = finish_reason
        self.requests: list[GenerationRequest] = []

    @property
    def model(self) -> str:
        return self._model

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        text = self._reply(request) if callable(self._reply) else self._reply
        return GenerationResult(
            text=text.strip(), provider=self.name, model=self._model, finish_reason=self.finish_reason,
            usage=TokenUsage(input_tokens=None, output_tokens=None), latency_ms=0,
        )
