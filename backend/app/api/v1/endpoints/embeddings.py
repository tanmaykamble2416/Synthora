"""Day 7, Phase E8: embed one of my papers, and read its embedding status. Owner-only.

Routes only translate HTTP <-> EmbeddingService. The service checks ownership BEFORE the paper's
lock, holds no transaction open while the model runs, and reports model and database failures as
stop reasons; this module turns those two into 503 errors and maps the rest to the responses.
"""

import re
import uuid
from typing import Annotated

from fastapi import APIRouter, Query

from app.api.deps import CurrentUser, EmbeddingServiceDep, ReleasedUserId
from app.core.exceptions import DatabaseUnavailableError, EmbeddingUnavailableError
from app.schemas.embedding import (
    EmbeddingRunResponse,
    EmbeddingRunStats,
    EmbeddingStateAfterRun,
    EmbeddingStatusResponse,
    EmbeddingStopDetail,
)
from app.schemas.error import ErrorResponse
from app.services.embedding_service import EmbeddingRunResult, EmbeddingStatus

MAX_BATCHES_LIMIT = 1000

# Model error codes are fixed identifiers (model_files_missing, checksum_mismatch, ...). Anything
# else is replaced, so no free text can reach a response through this path.
_SAFE_CODE = re.compile(r"^[a-z][a-z_]{0,39}$")

router = APIRouter(
    prefix="/papers/{paper_id}",
    tags=["embeddings"],
    responses={
        401: {"model": ErrorResponse, "description": "Not authenticated"},
        404: {"model": ErrorResponse, "description": "Paper not found, or owned by another user"},
        422: {"model": ErrorResponse, "description": "Invalid paper id or query parameter"},
    },
)


@router.post(
    "/embeddings",
    response_model=EmbeddingRunResponse,
    summary="Embed (or resume embedding) the pending chunks of one of my processed papers",
    description=(
        "Runs synchronously with the local embedding model. Chunks are embedded in batches; every "
        "batch is committed on its own, so a later request resumes where this one stopped. Chunks "
        "too long for the model (512 tokens) or empty are saved as `skipped`, never truncated. A "
        "chunk whose embedding fails is retried by later requests up to `EMBEDDING_MAX_ATTEMPTS` "
        "times, then counted as `exhausted`.\n\n"
        "`max_batches` (1-1000) bounds the work done by one request; omit it to process every "
        "pending chunk. Poll `GET` on the same path to watch progress while a request runs.\n\n"
        "**200** for `completed`, `batch_limit` and `paper_changed` (the paper was deleted or "
        "re-extracted during the run; batches saved before that are kept, and `stop_detail` says "
        "what changed). A paper with nothing pending returns 200 `completed` without loading the "
        "model. `run` counts only this request's committed work; `paper` holds the paper's "
        "remaining and exhausted chunks when the run ended."
    ),
    responses={
        409: {
            "model": ErrorResponse,
            "description": "Paper not processed, or an embedding run for it is already active",
        },
        503: {
            "model": ErrorResponse,
            "description": (
                "Embedding model unavailable (EMBEDDING_MODEL_UNAVAILABLE) or a database error stopped "
                "the run (DATABASE_UNAVAILABLE); batches saved before it are kept"
            ),
        },
    },
)
async def embed_paper(
    paper_id: uuid.UUID,
    owner_id: ReleasedUserId,
    service: EmbeddingServiceDep,
    max_batches: Annotated[
        int | None,
        Query(ge=1, le=MAX_BATCHES_LIMIT, description="Stop after this many committed batches (1-1000)."),
    ] = None,
) -> EmbeddingRunResponse:
    result = await service.run_for_paper(paper_id, owner_id, max_batches=max_batches)
    return run_response(result)


@router.get(
    "/embeddings",
    response_model=EmbeddingStatusResponse,
    summary="Embedding status of one of my papers (read-only; does not load the model)",
    description=(
        "Counts by state, what the next `POST` would process (`would_process`, 0 unless the paper "
        "is `processed`), whether a run is active right now, and whether the model files are "
        "installed. Never loads the model, never waits for or takes the run lock, never writes."
    ),
)
async def get_embedding_status(
    paper_id: uuid.UUID, user: CurrentUser, service: EmbeddingServiceDep
) -> EmbeddingStatusResponse:
    return status_response(await service.status(paper_id, user.id))


# --- service dataclasses -> HTTP --------------------------------------------------------------------


def run_response(result: EmbeddingRunResult) -> EmbeddingRunResponse:
    """Raises for the two failure stop reasons; maps every other result to the POST response."""
    if result.stopped_reason == "model_unavailable":
        code = result.error.code if result.error and _SAFE_CODE.fullmatch(result.error.code) else "unknown"
        raise EmbeddingUnavailableError(
            f"Embedding model is unavailable ({code}); batches saved before it stopped are kept."
        )
    if result.stopped_reason == "database_error":
        raise DatabaseUnavailableError(
            "A database error stopped the embedding run; batches saved before it are kept. Retry to resume."
        )
    stop_detail = None
    if result.stopped_reason == "paper_changed" and result.error is not None:
        error = result.error
        stop_detail = EmbeddingStopDetail(stage=error.stage, code=error.code, message=error.message)
    return EmbeddingRunResponse(
        paper_id=result.paper_id,
        embedding_config=result.embedding_config,
        run=EmbeddingRunStats(
            discovered=result.discovered,
            embedded=result.embedded,
            skipped=result.skipped,
            failed=result.failed,
            already_embedded=result.already_embedded,
            vanished=result.vanished,
            batches_processed=result.batches_processed,
            duration_ms=result.duration_ms,
            stopped_reason=result.stopped_reason,
            stop_detail=stop_detail,
        ),
        paper=EmbeddingStateAfterRun(remaining_pending=result.remaining_pending, exhausted=result.exhausted),
    )


def status_response(status: EmbeddingStatus) -> EmbeddingStatusResponse:
    return EmbeddingStatusResponse(
        paper_id=status.paper_id,
        embedding_config=status.embedding_config,
        paper_status=status.paper_status,
        total_chunks=status.total_chunks,
        embedded=status.embedded,
        skipped=status.skipped,
        skipped_too_long=status.skipped_too_long,
        skipped_empty=status.skipped_empty,
        failed=status.failed,
        retryable_failed=status.retryable_failed,
        exhausted=status.exhausted,
        not_attempted=status.not_attempted,
        remaining_pending=status.remaining_pending,
        would_process=status.would_process,
        max_attempts=status.max_attempts,
        run_in_progress=status.run_in_progress,
        model_files_present=status.model_files_present,
    )
