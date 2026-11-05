"""Turn one batch of stored chunks into embedding records (Day 7). No database access.

This is the pure, CPU-bound middle step of an embedding run: the caller reads pending chunks in
one short transaction, calls embed_chunks() OUTSIDE any transaction (in a worker thread), then
saves the returned records in a second short transaction (EmbeddingRepository.save_results).

Every chunk gets exactly one record, in input order:
  skipped / empty      no text to embed (input_token_count = 0)
  skipped / too_long   more tokens than the model accepts (the real count is kept; the text is
                       never truncated)
  embedded             a validated 384-dimensional unit vector
  failed / model_error or invalid_output
                       only for a chunk that still fails when embedded on its own: if a whole
                       batch fails, each chunk is retried alone, so one bad chunk cannot fail
                       the others
EmbeddingModelUnavailable is NOT turned into records: when the model is missing, nothing is
recorded at all and the caller reports the model as unavailable.

The chunk text is only read, never changed; input_sha256 is computed from the exact text.
"""

import logging
from collections.abc import Sequence

from app.repositories.embedding_repository import EmbeddingRecord, PendingChunk, input_sha256
from app.services.embedding_provider import EmbeddingInferenceError, EmbeddingOutputError, EmbeddingProvider

logger = logging.getLogger(__name__)

_FAILURE_REASON = {EmbeddingInferenceError: "model_error", EmbeddingOutputError: "invalid_output"}


def embed_chunks(provider: EmbeddingProvider, chunks: Sequence[PendingChunk]) -> list[EmbeddingRecord]:
    records: dict[int, EmbeddingRecord] = {}
    ready: list[tuple[int, PendingChunk, int]] = []
    for position, chunk in enumerate(chunks):
        digest = input_sha256(chunk.text)
        check = provider.check_text(chunk.text)
        if check.status == "empty":
            records[position] = EmbeddingRecord(chunk.chunk_id, "skipped", "empty", None, 0, digest)
        elif check.status == "too_long":
            records[position] = EmbeddingRecord(chunk.chunk_id, "skipped", "too_long", None, check.token_count, digest)
        else:
            ready.append((position, chunk, check.token_count))

    if ready:
        try:
            vectors = _embed_checked(provider, [chunk.text for _, chunk, _ in ready])
        except (EmbeddingInferenceError, EmbeddingOutputError) as exc:
            logger.warning("Embedding batch of %d failed (%s); retrying each chunk alone", len(ready), exc.code)
            for position, chunk, tokens in ready:
                records[position] = _embed_one(provider, chunk, tokens)
        else:
            for (position, chunk, tokens), vector in zip(ready, vectors, strict=True):
                records[position] = EmbeddingRecord(
                    chunk.chunk_id, "embedded", None, vector, tokens, input_sha256(chunk.text)
                )
    return [records[position] for position in range(len(chunks))]


def _embed_checked(provider: EmbeddingProvider, texts: list[str]) -> list[list[float]]:
    vectors = provider.embed_passages(texts)
    if len(vectors) != len(texts):
        raise EmbeddingOutputError("invalid_output", f"{len(vectors)} vectors for {len(texts)} texts")
    return vectors


def _embed_one(provider: EmbeddingProvider, chunk: PendingChunk, tokens: int) -> EmbeddingRecord:
    digest = input_sha256(chunk.text)
    try:
        (vector,) = _embed_checked(provider, [chunk.text])
    except (EmbeddingInferenceError, EmbeddingOutputError) as exc:
        logger.warning("Embedding failed for chunk %s (%s)", chunk.chunk_id, exc.code)  # never logs the text
        return EmbeddingRecord(chunk.chunk_id, "failed", _FAILURE_REASON[type(exc)], None, tokens, digest)
    return EmbeddingRecord(chunk.chunk_id, "embedded", None, vector, tokens, digest)
