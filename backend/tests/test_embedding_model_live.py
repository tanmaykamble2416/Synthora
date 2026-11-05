"""Opt-in checks against the REAL pinned model files (Day 7, Phase D).

Run on a machine that has the model (never downloaded by tests):
    RUN_EMBEDDING_MODEL_TESTS=1 python -m pytest tests/test_embedding_model_live.py
The folder is EMBEDDING_MODEL_DIR (environment) or the default backend/models/bge-small-en-v1.5.
These tests use no database and change no files.
"""

import os
import time
from pathlib import Path

import pytest

from app.core.config import PROJECT_ROOT
from app.services.embedding_provider import BGE_SMALL_EN_V1_5, EmbeddingInputError, OnnxBgeProvider

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_EMBEDDING_MODEL_TESTS") != "1", reason="set RUN_EMBEDDING_MODEL_TESTS=1 to use the real model"
)

INSTRUCTION = "Represent this sentence for searching relevant passages: "


def _model_dir() -> Path:
    path = Path(os.getenv("EMBEDDING_MODEL_DIR", "backend/models/bge-small-en-v1.5")).expanduser()
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


@pytest.fixture(scope="module")
def provider() -> OnnxBgeProvider:
    return OnnxBgeProvider.load(_model_dir(), query_instruction=INSTRUCTION)  # verifies both sha256 checksums


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_pinned_model_loads_on_cpu_only(provider: OnnxBgeProvider) -> None:
    assert provider.spec == BGE_SMALL_EN_V1_5
    assert provider._session.get_providers() == ["CPUExecutionProvider"]


def test_vectors_are_384_dimensional_finite_and_unit_length(provider: OnnxBgeProvider) -> None:
    texts = ["Customer segmentation with K-Means clustering.", "A | B | C", "Résumé • naïve – “quotes”"]
    vectors = provider.embed_passages(texts)
    assert len(vectors) == 3
    for vector in vectors:
        assert len(vector) == 384
        assert all(v == v and abs(v) != float("inf") for v in vector)
        assert _dot(vector, vector) == pytest.approx(1.0, abs=1e-5)


def test_output_is_deterministic_and_independent_of_batch_padding(provider: OnnxBgeProvider) -> None:
    short, long_text = "Short text.", "A much longer text " * 20
    first = provider.embed_passages([short, long_text])
    again = provider.embed_passages([short, long_text])
    alone = provider.embed_passages([short])[0]
    assert first == again
    assert max(abs(a - b) for a, b in zip(first[0], alone, strict=True)) < 1e-5


def test_provider_matches_a_direct_onnxruntime_cls_computation(provider: OnnxBgeProvider) -> None:
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    text = "The recommendation engine maps each customer segment to a credit card."
    tokenizer = Tokenizer.from_file(str(_model_dir() / "tokenizer.json"))
    ids = np.array([tokenizer.encode(text).ids], dtype=np.int64)
    session = ort.InferenceSession(str(_model_dir() / "onnx" / "model.onnx"), providers=["CPUExecutionProvider"])
    feeds = {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)}
    hidden = session.run(None, feeds)[0]
    cls = hidden[0, 0] / np.linalg.norm(hidden[0, 0])
    assert max(abs(a - b) for a, b in zip(provider.embed_passages([text])[0], cls.tolist(), strict=True)) < 1e-5


def test_512_tokens_are_accepted_and_513_are_rejected_without_truncation(provider: OnnxBgeProvider) -> None:
    word = "paper"
    assert provider.count_tokens(word) == 3  # [CLS] paper [SEP]
    at_limit, over_limit = " ".join([word] * 510), " ".join([word] * 511)
    assert (provider.check_text(at_limit).status, provider.check_text(at_limit).token_count) == ("ok", 512)
    assert len(provider.embed_passages([at_limit])[0]) == 384
    assert (provider.check_text(over_limit).status, provider.check_text(over_limit).token_count) == ("too_long", 513)
    with pytest.raises(EmbeddingInputError):
        provider.embed_passages([over_limit])


def test_related_passage_scores_higher_than_unrelated_ones(provider: OnnxBgeProvider) -> None:
    query = provider.embed_query("How are credit cards recommended to customers?")
    related, unrelated_a, unrelated_b = provider.embed_passages(
        [
            "The recommendation engine maps each customer segment to the most suitable credit card.",
            "The sample was stained and observed under a fluorescence microscope.",
            "Rainfall in the region peaks during the monsoon months.",
        ]
    )
    assert _dot(query, related) > max(_dot(query, unrelated_a), _dot(query, unrelated_b))


def test_batch_latency_is_reported(provider: OnnxBgeProvider, capsys) -> None:
    texts = [("Financial behaviour features such as savings rate and debt-to-income ratio. " * 12)] * 16
    started = time.perf_counter()
    provider.embed_passages(texts)
    elapsed = time.perf_counter() - started
    tokens = provider.count_tokens(texts[0])
    with capsys.disabled():
        print(f"\n[live] 16 chunks x {tokens} tokens embedded in {elapsed:.2f} s on this CPU")
    assert tokens <= 512
