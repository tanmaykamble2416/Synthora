"""Retrieval queries (Day 8): vector search (pgvector cosine distance) and keyword search
(PostgreSQL full-text search) over paper chunks.

Ownership is enforced INSIDE every statement: each query joins
  paper_chunks -> papers -> workspaces  WHERE workspaces.owner_id = :owner_id
and only 'processed' papers are searched. The optional workspace and paper filters are added to
the same WHERE clause, so a filter can only ever narrow the owner's own data. Ordering and LIMIT
happen in PostgreSQL; no query returns more than `limit` rows.

  vector   joins paper_chunk_embeddings on (chunk_id, embedding_config) with status 'embedded':
           skipped and failed chunks have no vector and are never returned. score = cosine
           similarity = 1 - cosine distance (vectors are unit length, so it lies in [-1, 1]).
  keyword  needs no embedding row at all (skipped chunks stay searchable). The query goes through
           websearch_to_tsquery, which accepts any text without raising (quotes, OR and -word
           work; stop-word-only text matches nothing). The document side is the computed
           expression to_tsvector('english', text): no migration or stored column. score =
           ts_rank_cd(..., 32), i.e. rank / (rank + 1), in [0, 1).

Neither query uses an index today (there is no vector or text-search index): both read the
owner's processed chunks, which is fine at MVP scale. Embedding vectors are never selected.
"""

import math
import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import ColumnElement, Select, and_, cast, func, literal, select
from sqlalchemy.dialects.postgresql import REGCONFIG
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.paper import Paper
from app.models.paper_chunk import PaperChunk
from app.models.paper_chunk_embedding import EMBEDDING_DIMENSION, PaperChunkEmbedding
from app.models.paper_section import PaperSection
from app.models.workspace import Workspace

# Text-search configuration for both sides of the match. Explicit (not default_text_search_config)
# so results never depend on server settings, and so the expression stays IMMUTABLE (indexable).
TEXT_SEARCH_CONFIG = "english"
# ts_rank_cd normalisation 32: rank / (rank + 1), so keyword scores fall in [0, 1).
_RANK_NORMALIZATION = 32


@dataclass(frozen=True, slots=True)
class ChunkMatch:
    """One matching chunk with its citation metadata. Never carries a vector."""

    chunk_id: uuid.UUID
    paper_id: uuid.UUID
    workspace_id: uuid.UUID
    chunk_index: int
    text: str
    page_start: int
    page_end: int
    content_type: str | None
    paper_title: str | None
    paper_filename: str
    section_heading: str | None
    section_number: str | None
    score: float  # vector: cosine similarity; keyword: normalised ts_rank_cd


def _searchable_chunks(
    score: ColumnElement[float],
    *,
    owner_id: uuid.UUID,
    workspace_id: uuid.UUID | None,
    paper_id: uuid.UUID | None,
) -> Select:
    """The owner's chunks of processed papers, with citation columns and `score`."""
    stmt = (
        select(
            PaperChunk.id,
            PaperChunk.paper_id,
            Paper.workspace_id,
            PaperChunk.chunk_index,
            PaperChunk.text,
            PaperChunk.page_start,
            PaperChunk.page_end,
            PaperChunk.content_type,
            Paper.title,
            Paper.original_filename,
            PaperSection.heading,
            PaperSection.section_number,
            score.label("score"),
        )
        .join(Paper, Paper.id == PaperChunk.paper_id)
        .join(Workspace, Workspace.id == Paper.workspace_id)
        .outerjoin(
            PaperSection,
            and_(PaperSection.id == PaperChunk.section_id, PaperSection.paper_id == PaperChunk.paper_id),
        )
        .where(Workspace.owner_id == owner_id, Paper.status == "processed")
    )
    if workspace_id is not None:
        stmt = stmt.where(Paper.workspace_id == workspace_id)
    if paper_id is not None:
        stmt = stmt.where(PaperChunk.paper_id == paper_id)
    return stmt


def _matches(rows: Sequence) -> list[ChunkMatch]:
    return [
        ChunkMatch(
            chunk_id=r[0], paper_id=r[1], workspace_id=r[2], chunk_index=r[3], text=r[4], page_start=r[5],
            page_end=r[6], content_type=r[7], paper_title=r[8], paper_filename=r[9], section_heading=r[10],
            section_number=r[11], score=float(r[12]),
        )
        for r in rows
    ]


def _check_limit(limit: int) -> None:
    if limit < 1:
        raise ValueError("limit must be at least 1")


class RetrievalRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def vector_search(
        self,
        query_vector: Sequence[float],
        *,
        owner_id: uuid.UUID,
        embedding_config: str,
        limit: int,
        workspace_id: uuid.UUID | None = None,
        paper_id: uuid.UUID | None = None,
    ) -> list[ChunkMatch]:
        """The `limit` chunks closest to query_vector (cosine), best first; ties by chunk id."""
        _check_limit(limit)
        if len(query_vector) != EMBEDDING_DIMENSION or not all(math.isfinite(x) for x in query_vector):
            raise ValueError(f"query_vector must have {EMBEDDING_DIMENSION} finite values")
        distance = PaperChunkEmbedding.embedding.cosine_distance([float(x) for x in query_vector])
        stmt = (
            _searchable_chunks(1 - distance, owner_id=owner_id, workspace_id=workspace_id, paper_id=paper_id)
            .join(
                PaperChunkEmbedding,
                and_(
                    PaperChunkEmbedding.chunk_id == PaperChunk.id,
                    PaperChunkEmbedding.embedding_config == embedding_config,
                    PaperChunkEmbedding.status == "embedded",
                ),
            )
            .order_by(distance, PaperChunk.id)
            .limit(limit)
        )
        return _matches((await self._session.execute(stmt)).all())

    async def keyword_search(
        self,
        query: str,
        *,
        owner_id: uuid.UUID,
        limit: int,
        workspace_id: uuid.UUID | None = None,
        paper_id: uuid.UUID | None = None,
    ) -> list[ChunkMatch]:
        """The `limit` best full-text matches, best first; ties by chunk id. The query text is
        always a bound parameter, parsed by websearch_to_tsquery (never raises)."""
        _check_limit(limit)
        if not query or not query.strip():
            raise ValueError("query must not be empty")
        config = cast(literal(TEXT_SEARCH_CONFIG), REGCONFIG)
        ts_query = func.websearch_to_tsquery(config, query)
        document = func.to_tsvector(config, PaperChunk.text)
        rank = func.ts_rank_cd(document, ts_query, _RANK_NORMALIZATION)
        stmt = (
            _searchable_chunks(rank, owner_id=owner_id, workspace_id=workspace_id, paper_id=paper_id)
            .where(document.op("@@")(ts_query))
            .order_by(rank.desc(), PaperChunk.id)
            .limit(limit)
        )
        return _matches((await self._session.execute(stmt)).all())
