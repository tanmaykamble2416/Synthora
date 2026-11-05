"""embed_chunks(): one record per chunk, explicit skips, failure isolation (Day 7, Phase D)."""

import uuid

import pytest

from app.repositories.embedding_repository import PendingChunk, input_sha256, validate_record
from app.services.embedding_batch import embed_chunks
from app.services.embedding_provider import (
    EmbeddingInferenceError,
    EmbeddingModelUnavailable,
    EmbeddingOutputError,
)
from tests.fake_embeddings import FakeEmbeddingProvider, fake_vector

PAPER = uuid.uuid4()


def _chunk(text: str, index: int = 0) -> PendingChunk:
    return PendingChunk(uuid.uuid4(), PAPER, index, text)


def test_every_chunk_gets_one_valid_record_in_input_order() -> None:
    chunks = [
        _chunk("Credit products are recommended per customer segment.", 0),
        _chunk("   ", 1),
        _chunk("word " * 600, 2),
        _chunk("A | B | C table row", 3),
    ]
    provider = FakeEmbeddingProvider()
    records = embed_chunks(provider, chunks)

    assert [r.chunk_id for r in records] == [c.chunk_id for c in chunks]
    assert [(r.status, r.reason, r.input_token_count) for r in records] == [
        ("embedded", None, 9),
        ("skipped", "empty", 0),
        ("skipped", "too_long", 602),
        ("embedded", None, 9),  # 7 whitespace words + [CLS] + [SEP]
    ]
    assert records[0].embedding == fake_vector(chunks[0].text)
    for record, chunk in zip(records, chunks, strict=True):
        assert record.input_sha256 == input_sha256(chunk.text)
        validate_record(record)  # exactly what EmbeddingRepository.save_results accepts
    # Skipped chunks never reach the model; the others go in ONE batch call.
    assert provider.calls == [[chunks[0].text, chunks[3].text]]


def test_texts_are_never_modified() -> None:
    text = "  Leading and trailing spaces, tabs\tand é • are kept.  "
    chunk = _chunk(text)
    provider = FakeEmbeddingProvider()
    (record,) = embed_chunks(provider, [chunk])
    assert provider.calls == [[text]]
    assert chunk.text == text
    assert record.input_sha256 == input_sha256(text)


@pytest.mark.parametrize(
    ("error", "reason"),
    [(EmbeddingInferenceError("model_error", "boom"), "model_error"),
     (EmbeddingOutputError("invalid_output", "nan"), "invalid_output")],
)
def test_a_failing_batch_is_retried_chunk_by_chunk_and_only_the_bad_chunk_fails(error, reason) -> None:
    chunks = [_chunk("good one", 0), _chunk("poison chunk", 1), _chunk("good two", 2)]
    provider = FakeEmbeddingProvider(fail=lambda texts: error if any("poison" in t for t in texts) else None)
    records = embed_chunks(provider, chunks)

    assert [(r.status, r.reason) for r in records] == [("embedded", None), ("failed", reason), ("embedded", None)]
    assert records[1].embedding is None and records[1].input_token_count == 4
    assert len(provider.calls) == 4  # the batch, then each chunk alone
    for record in records:
        validate_record(record)


def test_wrong_number_of_vectors_is_treated_as_invalid_output() -> None:
    def vectors(texts):
        return [fake_vector(t) for t in texts][:1] if len(texts) > 1 else [fake_vector(texts[0])]

    chunks = [_chunk("one", 0), _chunk("two", 1)]
    records = embed_chunks(FakeEmbeddingProvider(vectors=vectors), chunks)
    assert [r.status for r in records] == ["embedded", "embedded"]  # recovered one by one


def test_model_unavailable_is_not_turned_into_failed_records() -> None:
    provider = FakeEmbeddingProvider(fail=lambda texts: EmbeddingModelUnavailable("model_files_missing", "missing"))
    with pytest.raises(EmbeddingModelUnavailable):
        embed_chunks(provider, [_chunk("anything")])


def test_only_skipped_chunks_means_no_model_call() -> None:
    provider = FakeEmbeddingProvider()
    records = embed_chunks(provider, [_chunk(""), _chunk("w " * 511)])
    assert [r.reason for r in records] == ["empty", "too_long"]
    assert provider.calls == []


def test_empty_batch() -> None:
    assert embed_chunks(FakeEmbeddingProvider(), []) == []
