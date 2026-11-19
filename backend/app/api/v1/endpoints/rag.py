"""Day 9, Phase G: ask a question about my papers. The route only translates HTTP <-> RagService."""

from fastapi import APIRouter

from app.api.deps import RagServiceDep, ReleasedUserId
from app.schemas.error import ErrorResponse
from app.schemas.rag import (
    RagAskRequest,
    RagAskResponse,
    RagCitation,
    RagCitationWarning,
    RagContextInfo,
    RagExcludedSource,
    RagGenerationInfo,
    RagRetrievalInfo,
    RagSource,
    RagTiming,
)
from app.services.rag_context import ContextSource
from app.services.rag_service import RagOutcome

router = APIRouter(
    prefix="/rag",
    tags=["rag"],
    responses={
        401: {"model": ErrorResponse, "description": "Not authenticated"},
        422: {
            "model": ErrorResponse,
            "description": "Invalid request (VALIDATION_ERROR), a query the embedding model cannot take "
            "(INVALID_SEARCH_QUERY), or no retrieved passage fits the context budget (RAG_CONTEXT_OVERFLOW)",
        },
    },
)


@router.post(
    "/ask",
    response_model=RagAskResponse,
    summary="Ask a question answered from my processed papers, with source citations",
    description=(
        "Retrieves passages from your own processed papers (Day 8 search: `vector`, `keyword` or `hybrid`; "
        "`workspace_id` / `paper_id` narrow it, and a filter that is not yours is 404), then asks the "
        "configured LLM to answer from those passages only, citing them as `[S1]`, `[S2]`, ...\n\n"
        "- Nothing usable retrieved: **200** with `status: no_relevant_sources`; the LLM is not called.\n"
        "- `status: insufficient_evidence`: the model said the passages are not enough.\n"
        "- Citations are checked against the passages actually sent: markers that name no such passage, "
        "ranges and malformed markers are removed and reported in `citation_warnings`. Citation metadata "
        "comes from your stored papers, never from the model.\n\n"
        "**A citation shows which passage a statement refers to; it does not prove the statement is correct "
        "or supported by that passage.** `answer` and warning `marker`s are model-generated text: render them "
        "as plain text."
    ),
    responses={
        404: {"model": ErrorResponse, "description": "Workspace or paper filter not found, or owned by another user"},
        502: {"model": ErrorResponse, "description": "The LLM provider returned an unusable response"},
        503: {
            "model": ErrorResponse,
            "description": "LLM not configured (LLM_PROVIDER=disabled) or unavailable, or the embedding model "
            "is unavailable (vector and hybrid modes)",
        },
        504: {"model": ErrorResponse, "description": "The LLM provider did not answer in time"},
    },
)
async def ask(body: RagAskRequest, owner_id: ReleasedUserId, service: RagServiceDep) -> RagAskResponse:
    outcome = await service.ask(
        owner_id=owner_id,
        question=body.query,
        mode=body.mode,
        top_k=body.top_k,
        workspace_id=body.workspace_id,
        paper_id=body.paper_id,
    )
    return rag_response(body.query, outcome)


def _source(source: ContextSource) -> RagSource:
    hit, chunk = source.hit, source.hit.chunk
    return RagSource(
        label=source.label,
        retrieval_rank=source.retrieval_rank,
        chunk_id=chunk.chunk_id,
        paper_id=chunk.paper_id,
        workspace_id=chunk.workspace_id,
        paper_title=chunk.paper_title,
        paper_filename=chunk.paper_filename,
        section_heading=chunk.section_heading,
        section_number=chunk.section_number,
        chunk_index=chunk.chunk_index,
        content_type=chunk.content_type,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        text=chunk.text,
        score=hit.score,
        vector_rank=hit.vector_rank,
        keyword_rank=hit.keyword_rank,
        token_count=source.token_count,
    )


def rag_response(query: str, outcome: RagOutcome) -> RagAskResponse:
    """RagOutcome -> response. All metadata comes from the outcome's context (retrieval), none from model text."""
    context, generation = outcome.context, outcome.generation
    citations = [
        RagCitation(
            citation_id=c.citation_id,
            occurrences=c.occurrences,
            first_position=c.first_position,
            chunk_id=c.source.hit.chunk.chunk_id,
            paper_id=c.source.hit.chunk.paper_id,
            paper_title=c.source.hit.chunk.paper_title,
            section_heading=c.source.hit.chunk.section_heading,
            page_start=c.source.hit.chunk.page_start,
            page_end=c.source.hit.chunk.page_end,
        )
        for c in outcome.citations
    ]
    return RagAskResponse(
        query=query,
        status=outcome.status,
        answer=outcome.answer,
        insufficient_evidence=outcome.insufficient_evidence,
        llm_called=outcome.llm_called,
        citations=citations,
        sources=[_source(s) for s in context.sources] if context else [],
        uncited_labels=list(outcome.uncited_labels),
        citation_warnings=[
            RagCitationWarning(code=w.code, marker=w.marker, label=w.label, message=w.message)
            for w in outcome.citation_warnings
        ],
        retrieval=RagRetrievalInfo(
            mode=outcome.mode,
            top_k=outcome.top_k,
            embedding_config=outcome.embedding_config,
            hits_retrieved=outcome.hits_retrieved,
        ),
        context=(
            RagContextInfo(
                token_budget=context.token_budget,
                tokens_used=context.tokens_used,
                token_method=context.token_method,
                tokens_estimated=context.tokens_estimated,
                excluded=[
                    RagExcludedSource(
                        chunk_id=e.chunk_id,
                        paper_id=e.paper_id,
                        retrieval_rank=e.retrieval_rank,
                        reason=e.reason,
                        token_count=e.token_count,
                        duplicate_of=e.duplicate_of,
                    )
                    for e in context.excluded
                ],
            )
            if context
            else None
        ),
        generation=(
            RagGenerationInfo(
                provider=generation.provider,
                model=generation.model,
                finish_reason=generation.finish_reason,
                prompt_version=outcome.prompt_version,
                prompt_tokens_estimate=outcome.prompt_tokens_estimate,
                reported_input_tokens=generation.usage.input_tokens,
                reported_output_tokens=generation.usage.output_tokens,
                latency_ms=generation.latency_ms,
            )
            if generation
            else None
        ),
        timing=RagTiming(
            retrieval_ms=outcome.retrieval_ms, generation_ms=outcome.generation_ms, total_ms=outcome.total_ms
        ),
    )
