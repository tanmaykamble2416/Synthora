"""Deterministic stand-in for the embedding model, for tests that must not need ONNX files.

Tokens are whitespace words plus [CLS] and [SEP], so token counts are easy to reason about.
Vectors are a normalised bag of hashed words: texts sharing words point in similar directions,
which is enough to test ranking plumbing (it says nothing about real semantic quality).
"""

import hashlib
import math
from collections.abc import Callable, Sequence

from app.services.embedding_provider import (
    BGE_SMALL_EN_V1_5,
    EmbeddingInputError,
    EmbeddingModelSpec,
    TokenCheck,
)


def fake_vector(text: str, dimension: int = 384) -> list[float]:
    values = [0.0] * dimension
    for word in text.lower().split():
        slot = int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "big") % dimension
        values[slot] += 1.0
    if not any(values):
        values[0] = 1.0
    norm = math.sqrt(sum(v * v for v in values))
    return [v / norm for v in values]


class FakeEmbeddingProvider:
    def __init__(
        self,
        *,
        spec: EmbeddingModelSpec = BGE_SMALL_EN_V1_5,
        query_instruction: str = "",
        fail: Callable[[Sequence[str]], Exception | None] | None = None,
        vectors: Callable[[Sequence[str]], list[list[float]]] | None = None,
    ) -> None:
        self._spec = spec
        self._query_instruction = query_instruction
        self._fail = fail
        self._vectors = vectors
        self.calls: list[list[str]] = []

    @property
    def spec(self) -> EmbeddingModelSpec:
        return self._spec

    @property
    def query_instruction(self) -> str:
        return self._query_instruction

    def check_text(self, text: str) -> TokenCheck:
        words = len(text.split())
        if words == 0:
            return TokenCheck("empty", 0)
        tokens = words + 2
        if tokens > self._spec.max_input_tokens:
            return TokenCheck("too_long", tokens)
        return TokenCheck("ok", tokens)

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        for text in texts:
            check = self.check_text(text)
            if check.status != "ok":
                raise EmbeddingInputError(check.status, "rejected by the fake provider", check.token_count)
        if self._fail is not None and (error := self._fail(texts)) is not None:
            raise error
        if self._vectors is not None:
            return self._vectors(texts)
        return [fake_vector(t, self._spec.dimension) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_passages([self._query_instruction + text])[0]
