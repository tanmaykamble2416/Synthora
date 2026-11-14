"""Data access for chunk embeddings (Day 7).

Reads and writes are deliberately split so that model inference never runs inside a database
transaction: the caller reads a batch (pending_batch), commits, runs the model, then saves the
results in a new, short transaction (save_results).

save_results is guarded. A row is written only if, at that moment:
  * the chunk still exists, and its paper is 'processed' (a re-extraction may have replaced it);
  * the chunk's text still has the sha256 that was embedded;
and an existing row is updated only if it is NOT already 'embedded', so a valid embedding is
never overwritten. Nothing in paper_chunks is ever modified. The search query is added with the
search endpoint (Day 7, Phase F).
"""

import hashlib
import math
import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import CHAR, Integer, String, and_, cast, delete, func, literal, or_, select, tuple_
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.paper import Paper
from app.models.paper_chunk import PaperChunk
from app.models.paper_chunk_embedding import (
    EMBEDDING_DIMENSION,
    FAILURE_REASONS,
    SKIP_REASONS,
    PaperChunkEmbedding,
)
from app.repositories.paper_repository import owned_paper_ids


def input_sha256(text: str) -> str:
    """sha256 (lowercase hex) of the exact UTF-8 bytes of a text; matches the SQL guard."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class PendingChunk:
    chunk_id: uuid.UUID
    paper_id: uuid.UUID
    chunk_index: int
    text: str


@dataclass(frozen=True, slots=True)
class EmbeddingRecord:
    """The outcome for one chunk, as computed outside any transaction."""

    chunk_id: uuid.UUID
    status: str  # embedded | skipped | failed
    reason: str | None
    embedding: Sequence[float] | None
    input_token_count: int | None
    input_sha256: str


@dataclass(frozen=True, slots=True)
class SaveOutcome:
    written: int  # inserted, or a failed/skipped row replaced
    already_embedded: int  # a valid embedding existed and was kept unchanged
    vanished: int  # chunk deleted, text changed, or paper no longer 'processed'


@dataclass(frozen=True, slots=True)
class ProblemChunk:
    chunk_index: int
    status: str
    reason: str
    input_token_count: int | None
    attempts: int


@dataclass(frozen=True, slots=True)
class EmbeddingStatusCounts:
    total_chunks: int
    embedded: int
    skipped_too_long: int
    skipped_empty: int
    failed: int
    problems: list[ProblemChunk]

    @property
    def pending(self) -> int:
        return self.total_chunks - self.embedded - self.skipped_too_long - self.skipped_empty - self.failed


def validate_record(record: EmbeddingRecord) -> None:
    """Python-side check before anything reaches the database (which enforces the same rules)."""
    if record.status == "embedded":
        vector = record.embedding
        if record.reason is not None or vector is None:
            raise ValueError("an embedded record needs a vector and no reason")
        if len(vector) != EMBEDDING_DIMENSION:
            raise ValueError(f"embedding has {len(vector)} dimensions, expected {EMBEDDING_DIMENSION}")
        if not all(isinstance(x, float | int) and math.isfinite(x) for x in vector):
            raise ValueError("embedding contains a non-finite value")
        if not record.input_token_count or record.input_token_count <= 0:
            raise ValueError("an embedded record needs a positive input_token_count")
    elif record.status == "skipped":
        if record.reason not in SKIP_REASONS or record.embedding is not None:
            raise ValueError("a skipped record needs a skip reason and no vector")
    elif record.status == "failed":
        if record.reason not in FAILURE_REASONS or record.embedding is not None:
            raise ValueError("a failed record needs a failure reason and no vector")
    else:
        raise ValueError(f"unknown embedding status {record.status!r}")
    if record.input_token_count is not None and record.input_token_count < 0:
        raise ValueError("input_token_count must not be negative")
    if len(record.input_sha256) != 64:
        raise ValueError("input_sha256 must be 64 hex characters")


class EmbeddingRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def pending_batch(
        self,
        embedding_config: str,
        *,
        limit: int,
        after: tuple[uuid.UUID, int] | None = None,
        paper_id: uuid.UUID | None = None,
        owner_id: uuid.UUID | None = None,
        max_attempts: int | None = None,
    ) -> list[PendingChunk]:
        """Chunks of processed papers that have no row for this config, or a 'failed' row.

        Keyset-paginated by (paper_id, chunk_index), so a chunk that fails again is not
        returned twice in one run. paper_id and owner_id restrict the scope; the embedding
        coordinator always passes both (there is no all-papers execution path). With
        max_attempts, a 'failed' row is returned only while attempts < max_attempts (rows at the
        limit are exhausted); None = no limit.
        """
        retryable_failed = PaperChunkEmbedding.status == "failed"
        if max_attempts is not None:
            if max_attempts < 1:
                raise ValueError("max_attempts must be at least 1")
            retryable_failed = and_(retryable_failed, PaperChunkEmbedding.attempts < max_attempts)
        stmt = (
            select(PaperChunk.id, PaperChunk.paper_id, PaperChunk.chunk_index, PaperChunk.text)
            .join(Paper, Paper.id == PaperChunk.paper_id)
            .outerjoin(
                PaperChunkEmbedding,
                and_(
                    PaperChunkEmbedding.chunk_id == PaperChunk.id,
                    PaperChunkEmbedding.embedding_config == embedding_config,
                ),
            )
            .where(
                Paper.status == "processed",
                or_(PaperChunkEmbedding.chunk_id.is_(None), retryable_failed),
            )
            .order_by(PaperChunk.paper_id, PaperChunk.chunk_index)
            .limit(limit)
        )
        if paper_id is not None:
            stmt = stmt.where(PaperChunk.paper_id == paper_id)
        if owner_id is not None:
            stmt = stmt.where(PaperChunk.paper_id.in_(owned_paper_ids(owner_id)))
        if after is not None:
            stmt = stmt.where(tuple_(PaperChunk.paper_id, PaperChunk.chunk_index) > tuple_(*after))
        rows = (await self._session.execute(stmt)).all()
        return [PendingChunk(chunk_id=r[0], paper_id=r[1], chunk_index=r[2], text=r[3]) for r in rows]

    async def save_results(self, embedding_config: str, records: Sequence[EmbeddingRecord]) -> SaveOutcome:
        """Guarded upsert of one batch. The caller commits (one short transaction per batch)."""
        for record in records:
            validate_record(record)
        written = already = vanished = 0
        for record in records:
            if await self._save_one(embedding_config, record):
                written += 1
            elif await self._has_embedding(record.chunk_id, embedding_config):
                already += 1
            else:
                vanished += 1
        return SaveOutcome(written=written, already_embedded=already, vanished=vanished)

    async def _save_one(self, embedding_config: str, record: EmbeddingRecord) -> bool:
        table = PaperChunkEmbedding.__table__
        vector = list(map(float, record.embedding)) if record.embedding is not None else None
        source = (
            select(
                PaperChunk.id,
                literal(embedding_config, String(100)),
                literal(record.status, String(10)),
                literal(record.reason, String(30)),
                cast(literal(vector, VECTOR(EMBEDDING_DIMENSION)), VECTOR(EMBEDDING_DIMENSION)),
                literal(record.input_token_count, Integer),
                literal(record.input_sha256, CHAR(64)),
            )
            .join(Paper, Paper.id == PaperChunk.paper_id)
            .where(
                PaperChunk.id == record.chunk_id,
                Paper.status == "processed",
                func.encode(func.sha256(func.convert_to(PaperChunk.text, "UTF8")), "hex") == record.input_sha256,
            )
        )
        stmt = pg_insert(table).from_select(
            ["chunk_id", "embedding_config", "status", "reason", "embedding", "input_token_count", "input_sha256"],
            source,
        )
        stmt = stmt.on_conflict_do_update(
            index_elements=[table.c.chunk_id, table.c.embedding_config],
            set_={
                "status": stmt.excluded.status,
                "reason": stmt.excluded.reason,
                "embedding": stmt.excluded.embedding,
                "input_token_count": stmt.excluded.input_token_count,
                "input_sha256": stmt.excluded.input_sha256,
                "attempts": table.c.attempts + 1,
                "updated_at": func.now(),
            },
            where=table.c.status != "embedded",  # never overwrite a valid embedding
        ).returning(table.c.chunk_id)
        return (await self._session.execute(stmt)).first() is not None

    async def delete_exhausted(
        self, embedding_config: str, *, paper_id: uuid.UUID, owner_id: uuid.UUID, max_attempts: int
    ) -> int:
        """Delete the EXHAUSTED rows of one of the owner's papers for one embedding configuration:
        status 'failed' AND attempts >= max_attempts. Returns the number of rows deleted.

        Nothing else matches: not 'embedded' or 'skipped' rows, not 'failed' rows with attempts
        left, not other papers, owners or configurations, and never paper_chunks. The caller
        commits (and holds the paper's embedding lock).
        """
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        table = PaperChunkEmbedding.__table__
        owned_chunk_ids = select(PaperChunk.id).where(
            PaperChunk.paper_id == paper_id,
            PaperChunk.paper_id.in_(owned_paper_ids(owner_id)),
        )
        stmt = (
            delete(table)
            .where(
                table.c.embedding_config == embedding_config,
                table.c.status == "failed",
                table.c.attempts >= max_attempts,
                table.c.chunk_id.in_(owned_chunk_ids),
            )
            .returning(table.c.chunk_id)
        )
        return len((await self._session.execute(stmt)).all())

    async def _has_embedding(self, chunk_id: uuid.UUID, embedding_config: str) -> bool:
        stmt = select(PaperChunkEmbedding.chunk_id).where(
            PaperChunkEmbedding.chunk_id == chunk_id,
            PaperChunkEmbedding.embedding_config == embedding_config,
            PaperChunkEmbedding.status == "embedded",
        )
        return (await self._session.execute(stmt)).first() is not None

    async def status_counts_owned(
        self, paper_id: uuid.UUID, owner_id: uuid.UUID, embedding_config: str
    ) -> EmbeddingStatusCounts:
        """Counts for one of the owner's papers, plus every skipped or failed chunk."""
        owned = PaperChunk.paper_id.in_(owned_paper_ids(owner_id))
        total = (
            await self._session.execute(
                select(func.count()).select_from(PaperChunk).where(PaperChunk.paper_id == paper_id, owned)
            )
        ).scalar_one()
        rows = (
            await self._session.execute(
                select(
                    PaperChunk.chunk_index,
                    PaperChunkEmbedding.status,
                    PaperChunkEmbedding.reason,
                    PaperChunkEmbedding.input_token_count,
                    PaperChunkEmbedding.attempts,
                )
                .join(PaperChunk, PaperChunk.id == PaperChunkEmbedding.chunk_id)
                .where(
                    PaperChunk.paper_id == paper_id,
                    owned,
                    PaperChunkEmbedding.embedding_config == embedding_config,
                )
                .order_by(PaperChunk.chunk_index)
            )
        ).all()
        problems = [
            ProblemChunk(chunk_index=r[0], status=r[1], reason=r[2], input_token_count=r[3], attempts=r[4])
            for r in rows
            if r[1] != "embedded"
        ]
        return EmbeddingStatusCounts(
            total_chunks=total,
            embedded=sum(1 for r in rows if r[1] == "embedded"),
            skipped_too_long=sum(1 for r in rows if r[1] == "skipped" and r[2] == "too_long"),
            skipped_empty=sum(1 for r in rows if r[1] == "skipped" and r[2] == "empty"),
            failed=sum(1 for r in rows if r[1] == "failed"),
            problems=problems,
        )
