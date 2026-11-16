"""Search over the owner's paper chunks (Day 8): vector, keyword and hybrid retrieval.

  1. filters  (short transaction) a workspace or paper filter must be the owner's, else
              NotFoundError with the API's usual messages; a paper filter given together with a
              workspace filter must be in that workspace. Without filters, nothing to check.
  2. embed    (vector and hybrid only; NO transaction open) the query is embedded in a worker
              thread with the process-wide model holder: provider.embed_query() prepends the
              search instruction, and instruction + query must fit the model's 512 tokens.
              Keyword mode never touches the model.
  3. search   (one short REPEATABLE READ transaction: both searches see one snapshot) the
              repository's owner-scoped SQL, ordered and limited in PostgreSQL.
  4. rank     vector / keyword: the repository's order. hybrid: Reciprocal Rank Fusion of the two
              ranked lists, deduplicated by chunk.

Reciprocal Rank Fusion: score(chunk) = sum over the methods that returned it of 1 / (k + rank),
rank counted from 1, k = RRF_K = 60. It combines RANKS only: cosine similarity and ts_rank are
on different scales and are never compared. Each method contributes at most
HYBRID_CANDIDATE_POOL candidates. Ties are broken deterministically: higher fused score, then
the better (smaller) individual rank, then chunk id.

Search text is never logged.
"""

import asyncio
import logging
import math
import re
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.exceptions import EmbeddingUnavailableError, NotFoundError, SearchQueryError
from app.repositories.paper_repository import PaperRepository
from app.repositories.retrieval_repository import ChunkMatch, RetrievalRepository
from app.repositories.workspace_repository import WorkspaceRepository
from app.services.embedding_provider import (
    EmbeddingError,
    EmbeddingInputError,
    EmbeddingModelUnavailable,
    EmbeddingProviderHolder,
)
from app.services.paper_service import PAPER_NOT_FOUND, WORKSPACE_NOT_FOUND

logger = logging.getLogger(__name__)

SearchMode = Literal["vector", "keyword", "hybrid"]
SEARCH_MODES: tuple[SearchMode, ...] = ("vector", "keyword", "hybrid")

RRF_K = 60  # the constant from Cormack et al. (2009); larger k flattens the rank differences
HYBRID_CANDIDATE_POOL = 50  # candidates taken from EACH method before fusion
SEARCH_TOP_K_MAX = 50
SEARCH_QUERY_MAX_LENGTH = 1000  # characters; the model's token limit is checked separately

# Provider error codes are fixed identifiers; anything else is replaced before it reaches a response.
_SAFE_CODE = re.compile(r"^[a-z][a-z_]{0,39}$")


@dataclass(frozen=True, slots=True)
class FusedRank:
    chunk_id: uuid.UUID
    score: float
    ranks: Mapping[str, int]  # method -> 1-based rank in that method's list


@dataclass(frozen=True, slots=True)
class SearchHit:
    chunk: ChunkMatch
    score: float  # vector: cosine similarity; keyword: normalised ts_rank_cd; hybrid: RRF score
    vector_rank: int | None
    keyword_rank: int | None
    vector_similarity: float | None
    keyword_score: float | None


@dataclass(frozen=True, slots=True)
class SearchOutcome:
    mode: SearchMode
    embedding_config: str
    hits: list[SearchHit]


def reciprocal_rank_fusion(rankings: Mapping[str, Sequence[uuid.UUID]], *, k: int = RRF_K) -> list[FusedRank]:
    """Fuse ranked lists of chunk ids: score = sum of 1 / (k + rank) over the lists containing the
    chunk (rank from 1). A chunk repeated within one list counts once, at its best rank. Sorted
    by score (desc), then best individual rank (asc), then chunk id: fully deterministic."""
    if k < 1:
        raise ValueError("k must be at least 1")
    ranks: dict[uuid.UUID, dict[str, int]] = {}
    for method in sorted(rankings):  # sorted: the float sum is built in the same order every time
        for rank, chunk_id in enumerate(rankings[method], start=1):
            ranks.setdefault(chunk_id, {}).setdefault(method, rank)  # keep the first (best) rank
    fused = [
        FusedRank(chunk_id, math.fsum(1.0 / (k + by_method[m]) for m in sorted(by_method)), dict(by_method))
        for chunk_id, by_method in ranks.items()
    ]
    fused.sort(key=lambda f: (-f.score, min(f.ranks.values()), f.chunk_id))
    return fused


class RetrievalService:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession], holder: EmbeddingProviderHolder) -> None:
        self._session_factory = session_factory
        self._holder = holder
        self._config = holder.spec.config_key  # the stored embedding_config; no model load needed

    async def search(
        self,
        *,
        owner_id: uuid.UUID,
        query: str,
        mode: SearchMode,
        top_k: int,
        workspace_id: uuid.UUID | None = None,
        paper_id: uuid.UUID | None = None,
    ) -> SearchOutcome:
        """Raises NotFoundError (a filter that is missing or not the owner's), SearchQueryError
        (query the model cannot embed), EmbeddingUnavailableError (vector/hybrid without a usable
        model), ValueError (bad arguments: the API validates first). Empty result: hits == []."""
        query = query.strip() if isinstance(query, str) else query
        if not isinstance(query, str) or not query or len(query) > SEARCH_QUERY_MAX_LENGTH:
            raise ValueError(f"query must be 1-{SEARCH_QUERY_MAX_LENGTH} characters")
        if mode not in SEARCH_MODES:
            raise ValueError(f"mode must be one of {SEARCH_MODES}")
        if not 1 <= top_k <= SEARCH_TOP_K_MAX:
            raise ValueError(f"top_k must be between 1 and {SEARCH_TOP_K_MAX}")
        started = time.perf_counter()

        await self._check_filters(owner_id, workspace_id, paper_id)
        query_vector = await self._embed_query(query) if mode != "keyword" else None

        pool = HYBRID_CANDIDATE_POOL if mode == "hybrid" else top_k
        scope = {"owner_id": owner_id, "workspace_id": workspace_id, "paper_id": paper_id}
        async with self._session_factory() as session, session.begin():
            await session.connection(execution_options={"isolation_level": "REPEATABLE READ"})
            repository = RetrievalRepository(session)
            vector = (
                await repository.vector_search(query_vector, embedding_config=self._config, limit=pool, **scope)
                if query_vector is not None
                else []
            )
            keyword = await repository.keyword_search(query, limit=pool, **scope) if mode != "vector" else []

        hits = _rank(mode, vector, keyword)[:top_k]
        logger.info(
            "Search mode=%s top_k=%d vector_candidates=%d keyword_candidates=%d results=%d duration_ms=%d",
            mode, top_k, len(vector), len(keyword), len(hits), int((time.perf_counter() - started) * 1000),
        )
        return SearchOutcome(mode=mode, embedding_config=self._config, hits=hits)

    async def _check_filters(
        self, owner_id: uuid.UUID, workspace_id: uuid.UUID | None, paper_id: uuid.UUID | None
    ) -> None:
        if workspace_id is None and paper_id is None:
            return
        async with self._session_factory() as session, session.begin():
            if workspace_id is not None:
                if await WorkspaceRepository(session).get_owned(workspace_id, owner_id) is None:
                    raise NotFoundError(WORKSPACE_NOT_FOUND)
            if paper_id is not None:
                paper = await PaperRepository(session).get_owned(paper_id, owner_id)
                if paper is None or (workspace_id is not None and paper.workspace_id != workspace_id):
                    raise NotFoundError(PAPER_NOT_FOUND)

    async def _embed_query(self, query: str) -> list[float]:
        def embed() -> list[float]:
            return self._holder.get().embed_query(query)  # loads the model on first use

        try:
            return await asyncio.to_thread(embed)
        except EmbeddingInputError as exc:
            if exc.code == "too_long":
                raise SearchQueryError(
                    f"The query is too long for the embedding model ({exc.token_count} tokens including the "
                    f"search instruction; at most {self._holder.spec.max_input_tokens}). Shorten it, or use "
                    "keyword mode."
                ) from None
            raise SearchQueryError("The query has no searchable content.") from None
        except EmbeddingModelUnavailable as exc:
            raise EmbeddingUnavailableError(f"Embedding model is unavailable ({_safe_code(exc)}).") from None
        except EmbeddingError as exc:  # inference or output failure: the model is not usable right now
            raise EmbeddingUnavailableError(f"Embedding model failed to embed the query ({_safe_code(exc)}).") from None


def _safe_code(exc: EmbeddingError) -> str:
    return exc.code if isinstance(exc.code, str) and _SAFE_CODE.fullmatch(exc.code) else "unknown"


def _rank(mode: SearchMode, vector: list[ChunkMatch], keyword: list[ChunkMatch]) -> list[SearchHit]:
    if mode == "vector":
        return [SearchHit(m, m.score, i, None, m.score, None) for i, m in enumerate(vector, start=1)]
    if mode == "keyword":
        return [SearchHit(m, m.score, None, i, None, m.score) for i, m in enumerate(keyword, start=1)]
    by_id_vector = {m.chunk_id: m for m in vector}
    by_id_keyword = {m.chunk_id: m for m in keyword}
    fused = reciprocal_rank_fusion(
        {"vector": [m.chunk_id for m in vector], "keyword": [m.chunk_id for m in keyword]}
    )
    hits = []
    for item in fused:
        from_vector, from_keyword = by_id_vector.get(item.chunk_id), by_id_keyword.get(item.chunk_id)
        hits.append(
            SearchHit(
                chunk=from_vector or from_keyword,
                score=item.score,
                vector_rank=item.ranks.get("vector"),
                keyword_rank=item.ranks.get("keyword"),
                vector_similarity=from_vector.score if from_vector else None,
                keyword_score=from_keyword.score if from_keyword else None,
            )
        )
    return hits
