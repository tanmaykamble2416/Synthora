"""Day 10, Phase F: background jobs (extraction, embedding) for one of my papers. Owner-only.

Routes only translate HTTP <-> JobService. The owner is ALWAYS the authenticated user; no request
field can name an owner, a workspace or a paper other than the one in the path. The synchronous
POST /papers/{id}/extract and POST /papers/{id}/embeddings are separate and unchanged.

Submit status codes come from the service's SubmittedJob.http_status (JobService.submit_http_status),
which is decided by the job's PERSISTED state, never by whether the request created the row:

    202  queued or running (accepted for execution; also a re-submit returning the active job)
    200  succeeded, or failed with any code except dispatch_failed (the body carries the error_code)
    503  BROKER_UNAVAILABLE (failed / dispatch_failed), JOBS_UNAVAILABLE (JOBS_ENABLED=false),
         EMBEDDING_MODEL_UNAVAILABLE (embedding without model files)
    404  paper (or job) not found, or not mine (also: deleted in the meantime)
    409  JOB_CONFLICT (the other kind is active), PAPER_NOT_PROCESSED, PAPER_BUSY, EMBEDDING_RUN_ACTIVE

Responses contain ids, fixed labels, counts and timestamps only: never lease or task ids, owner
ids, broker URLs or internal error text.
"""

import uuid
from typing import Annotated

from fastapi import APIRouter, Query, Response, status

from app.api.deps import CurrentUser, JobServiceDep, SettingsDep
from app.schemas.common import Page
from app.schemas.error import ErrorResponse
from app.schemas.job import JobCreate, JobKind, JobRead

router = APIRouter(
    tags=["jobs"],
    responses={
        401: {"model": ErrorResponse, "description": "Not authenticated"},
        404: {"model": ErrorResponse, "description": "Paper or job not found, or owned by another user"},
        422: {"model": ErrorResponse, "description": "Invalid id, body or query parameter"},
    },
)


@router.post(
    "/papers/{paper_id}/jobs",
    response_model=JobRead,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Queue a background extraction or embedding job for one of my papers",
    description=(
        "Runs the same work as the synchronous `POST .../extract` or `POST .../embeddings`, in a worker. "
        "Disabled unless the server sets `JOBS_ENABLED=true` (then **503** `JOBS_UNAVAILABLE`).\n\n"
        "A paper has at most one active job, of either kind. Submitting the **same** kind again returns "
        "that job (idempotent; it also re-dispatches it if it stalled); the **other** kind gets **409** "
        "`JOB_CONFLICT`. Embedding needs a processed paper (**409** `PAPER_NOT_PROCESSED`); neither kind "
        "starts while a synchronous extraction (**409** `PAPER_BUSY`) or embedding run (**409** "
        "`EMBEDDING_RUN_ACTIVE`) is in progress.\n\n"
        "**202** when the job is queued or running; **200** when it has already succeeded or ended with "
        "an `error_code`. **503** `BROKER_UNAVAILABLE` when it could not be queued. Poll `GET /jobs/{id}` "
        "(see `Location`)."
    ),
    responses={
        200: {"model": JobRead, "description": "The job already finished (succeeded, or failed with an error_code)"},
        409: {"model": ErrorResponse, "description": "JOB_CONFLICT, PAPER_NOT_PROCESSED, PAPER_BUSY or EMBEDDING_RUN_ACTIVE"},
        503: {"model": ErrorResponse, "description": "JOBS_UNAVAILABLE, BROKER_UNAVAILABLE or EMBEDDING_MODEL_UNAVAILABLE"},
    },
)
async def submit_paper_job(
    paper_id: uuid.UUID,
    data: JobCreate,
    response: Response,
    user: CurrentUser,
    service: JobServiceDep,
    settings: SettingsDep,
) -> JobRead:
    submitted = await service.submit(user.id, paper_id, data.kind)
    response.status_code = submitted.http_status  # from the persisted state, never from `created`
    response.headers["Location"] = f"{settings.api_v1_prefix}/jobs/{submitted.job.id}"
    return submitted.job


@router.get(
    "/papers/{paper_id}/jobs",
    response_model=Page[JobRead],
    summary="List the background jobs of one of my papers (newest first)",
)
async def list_paper_jobs(
    paper_id: uuid.UUID,
    user: CurrentUser,
    service: JobServiceDep,
    kind: Annotated[JobKind | None, Query(description="Only jobs of this kind.")] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0, le=100_000)] = 0,
) -> Page[JobRead]:
    return await service.list_for_paper(user.id, paper_id, limit=limit, offset=offset, kind=kind)


@router.get(
    "/jobs/{job_id}",
    response_model=JobRead,
    summary="Get one of my background jobs (its current, persisted state)",
    description=(
        "`dispatched` says whether the job's current message was confirmed as queued; `stalled` means it "
        "was not picked up in time, and submitting the same kind again re-dispatches it. Embedding "
        "progress per chunk is on `GET /papers/{paper_id}/embeddings`."
    ),
)
async def get_job(job_id: uuid.UUID, user: CurrentUser, service: JobServiceDep) -> JobRead:
    return await service.get(user.id, job_id)
