"""Day 8: search my papers (vector, keyword or hybrid). Routes only translate HTTP <-> RetrievalService."""

from fastapi import APIRouter

from app.api.deps import ReleasedUserId, RetrievalServiceDep
from app.schemas.error import ErrorResponse
from app.schemas.retrieval import SearchRequest, SearchResponse, SearchResult
from app.services.retrieval_service import SearchOutcome

router = APIRouter(
    prefix="/search",
    tags=["search"],
    responses={
        401: {"model": ErrorResponse, "description": "Not authenticated"},
        422: {"model": ErrorResponse, "description": "Invalid request, or a query the embedding model cannot take"},
    },
)


@router.post(
    "",
    response_model=SearchResponse,
    summary="Search the chunks of my processed papers",
    description=(
        "`keyword`: PostgreSQL full-text search (`websearch_to_tsquery`: quotes for phrases, `OR`, `-word`); "
        "it never loads the embedding model and also finds chunks that have no embedding. "
        "`vector`: cosine similarity between the query's embedding and the stored chunk embeddings "
        "(only embedded chunks). `hybrid` (default): both, fused by Reciprocal Rank Fusion (k = 60, "
        "50 candidates per method).\n\n"
        "Only your own processed papers are searched. `workspace_id` / `paper_id` narrow the search; "
        "a filter that is not yours returns 404, and a paper that is not in the given workspace "
        "returns 404. No matches: 200 with an empty list."
    ),
    responses={
        404: {"model": ErrorResponse, "description": "Workspace or paper filter not found, or owned by another user"},
        503: {"model": ErrorResponse, "description": "Embedding model unavailable (vector and hybrid modes)"},
    },
)
async def search(body: SearchRequest, owner_id: ReleasedUserId, service: RetrievalServiceDep) -> SearchResponse:
    outcome = await service.search(
        owner_id=owner_id,
        query=body.query,
        mode=body.mode,
        top_k=body.top_k,
        workspace_id=body.workspace_id,
        paper_id=body.paper_id,
    )
    return search_response(body.query, outcome)


def search_response(query: str, outcome: SearchOutcome) -> SearchResponse:
    results = [
        SearchResult(
            chunk_id=hit.chunk.chunk_id,
            paper_id=hit.chunk.paper_id,
            workspace_id=hit.chunk.workspace_id,
            paper_title=hit.chunk.paper_title,
            paper_filename=hit.chunk.paper_filename,
            section_heading=hit.chunk.section_heading,
            section_number=hit.chunk.section_number,
            chunk_index=hit.chunk.chunk_index,
            content_type=hit.chunk.content_type,
            text=hit.chunk.text,
            page_start=hit.chunk.page_start,
            page_end=hit.chunk.page_end,
            score=hit.score,
            retrieval_method=outcome.mode,
            vector_rank=hit.vector_rank,
            keyword_rank=hit.keyword_rank,
            vector_similarity=hit.vector_similarity,
            keyword_score=hit.keyword_score,
        )
        for hit in outcome.hits
    ]
    return SearchResponse(
        query=query,
        mode=outcome.mode,
        embedding_config=outcome.embedding_config,
        total_results=len(results),
        results=results,
    )
