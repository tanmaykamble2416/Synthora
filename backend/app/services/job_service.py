"""Submitting and reading background jobs (Day 10, Phase D); used by the job endpoints (Phase F).

submit() order (approved architecture, issues 2 and 3, final review):

  1 JOBS_ENABLED, else 503 JOBS_UNAVAILABLE (nothing is read or written)
  2 an ACTIVE job for the paper?  same kind -> scoped recovery nudge, return it (200)
                                  other kind -> 409 JOB_CONFLICT
  3 EmbeddingService.status (read-only; owner check -> 404; pg_locks only, never takes the lock):
      a synchronous embedding run holds the paper's lock -> 409 EMBEDDING_RUN_ACTIVE (both kinds)
      embedding requested and the model files are missing -> 503 EMBEDDING_MODEL_UNAVAILABLE
  4 JobRepository.submit: ONE INSERT ... SELECT ... ON CONFLICT DO NOTHING, then COMMIT
      paper missing / not owned -> 404, embedding on an unprocessed paper -> 409 PAPER_NOT_PROCESSED,
      extraction while an extraction claim is live -> 409 PAPER_BUSY, lost a race -> as in step 2
  5 publish (no transaction open), then confirm (dispatched_at = now())
      published, confirmation failed -> the job WILL run: non-fatal, returned as created with
          dispatched=false (never marked failed); a duplicate message from recovery is a no-op
      publish failed -> mark_dispatch_failed (only while queued AND unconfirmed):
          marked        -> failed / dispatch_failed (frees the paper) -> 503 BROKER_UNAVAILABLE
          matched no row -> the job moved on (re-published by recovery, claimed by a worker, ...):
                           answer from its PERSISTED state (submit_http_status):
                             queued / running -> 202, succeeded -> 200,
                             failed with another code -> 200 (status 'failed' + error_code; never 202),
                             failed / dispatch_failed -> 503, deleted -> 404
          database down -> 503, logged; the job stays queued and unconfirmed, i.e. recoverable
                           (worker startup, the CLI, or the client's re-submit, which returns it)

Steps 2 and 3 are early refusals only: the partial unique index (step 4), the extraction claim and
the embedding advisory lock (in the worker) are what actually serialise work. The owner always
comes from the authenticated user; no client-supplied owner id exists anywhere.
"""

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.exceptions import (
    BrokerUnavailableError,
    EmbeddingRunActiveError,
    EmbeddingUnavailableError,
    JobConflictError,
    JobsUnavailableError,
    NotFoundError,
    PaperBusyError,
    PaperNotProcessedError,
)
from app.models.processing_job import JOB_KINDS, ProcessingJob
from app.repositories.job_repository import JobRepository
from app.repositories.paper_repository import PaperRepository
from app.schemas.common import Page
from app.schemas.job import JobRead
from app.services.embedding_service import EmbeddingService
from app.services.job_dispatch import JobDispatcher, confirm_dispatched, publish
from app.services.job_recovery import recover_jobs

logger = logging.getLogger(__name__)

JOB_NOT_FOUND = "Job not found."
PAPER_NOT_FOUND = "Paper not found."
BROKER_UNAVAILABLE = "The job could not be queued (message broker unavailable); try again later."
# Errors meaning "the database could not be reached" while recording a dispatch outcome.
_DATABASE_ERRORS = (SQLAlchemyError, OSError)


HTTP_ACCEPTED = 202  # the job is accepted for execution: queued or running
HTTP_OK = 200  # the response describes a job that is not (or no longer) waiting to execute
# Statuses that mean "accepted for execution". A terminal job is never reported with 202.
ACCEPTED_STATUSES = ("queued", "running")


@dataclass(frozen=True, slots=True)
class SubmittedJob:
    job: JobRead
    created: bool  # True: this request created the job row; False: an active job of the same kind existed
    http_status: int  # the status the job endpoint returns: see submit_http_status()


def submit_http_status(job: JobRead) -> int:
    """HTTP status for a successful submit response, decided ONLY by the job's persisted state:

        queued, running       -> 202 Accepted   (accepted for execution)
        succeeded             -> 200 OK         (already finished; nothing is pending)
        failed (any code but  -> 200 OK         (already ran and ended; the body carries status
          dispatch_failed)                        'failed' and its error_code; never 202)

    Not returned here, raised instead by submit():
        failed / dispatch_failed -> 503 BROKER_UNAVAILABLE
        deleted (with its paper) -> 404 NOT_FOUND
    The same mapping applies to a new job and to the existing active job of the same kind."""
    return HTTP_ACCEPTED if job.status in ACCEPTED_STATUSES else HTTP_OK


def _submitted(job: JobRead, *, created: bool) -> SubmittedJob:
    return SubmittedJob(job=job, created=created, http_status=submit_http_status(job))


def is_stalled(job: ProcessingJob, now: datetime, settings: Settings) -> bool:
    """Queued but not picked up in time: never published, or published long ago (lost message)."""
    if job.status != "queued":
        return False
    if job.dispatched_at is None:
        return job.next_attempt_at < now - timedelta(seconds=settings.job_dispatch_grace_seconds)
    return job.next_attempt_at < now - timedelta(minutes=settings.job_requeue_grace_minutes)


def to_read(job: ProcessingJob, now: datetime, settings: Settings) -> JobRead:
    return JobRead(
        id=job.id,
        paper_id=job.paper_id,
        kind=job.kind,
        status=job.status,
        error_code=job.error_code,
        result=job.result,
        retry_count=job.retry_count,
        slices_completed=job.slices_completed,
        dispatched=job.dispatched_at is not None,
        stalled=is_stalled(job, now, settings),
        next_attempt_at=job.next_attempt_at,
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
    )


class JobService:
    def __init__(
        self,
        session: AsyncSession,
        session_factory: async_sessionmaker[AsyncSession],
        settings: Settings,
        dispatcher: JobDispatcher,
        embedding_service: EmbeddingService,
    ) -> None:
        self._session = session
        self._factory = session_factory
        self._settings = settings
        self._dispatcher = dispatcher
        self._embedding = embedding_service
        self._jobs = JobRepository(session)

    # --- submit -----------------------------------------------------------------------------------

    async def submit(self, owner_id: uuid.UUID, paper_id: uuid.UUID, kind: str) -> SubmittedJob:
        if kind not in JOB_KINDS:
            raise ValueError(f"unknown job kind: {kind!r}")
        if not self._settings.jobs_enabled:
            raise JobsUnavailableError("Background jobs are disabled on this server (JOBS_ENABLED=false).")

        active = await self._jobs.active_for_paper_owned(paper_id, owner_id)
        await self._session.commit()  # end the read: nothing stays 'idle in transaction'
        if active is not None:
            return await self._active_job(active, kind)

        status = await self._embedding.status(paper_id, owner_id)  # NotFoundError (404) for strangers
        if status.run_in_progress:
            raise EmbeddingRunActiveError("An embedding run for this paper is in progress; try again when it ends.")
        if kind == "embedding" and not status.model_files_present:
            raise EmbeddingUnavailableError("The embedding model is not installed on this server.")

        outcome = await self._jobs.submit(
            paper_id=paper_id,
            owner_id=owner_id,
            kind=kind,
            extraction_stale_after=timedelta(minutes=self._settings.extraction_stale_minutes),
        )
        await self._session.commit()  # the job exists in PostgreSQL BEFORE any message is sent
        if outcome.status == "created":
            assert outcome.job is not None
            return _submitted(await self._dispatch_new(outcome.job), created=True)
        if outcome.status in ("existing", "job_conflict"):
            assert outcome.job is not None
            return await self._active_job(outcome.job, kind)
        if outcome.status == "paper_not_found":
            raise NotFoundError(PAPER_NOT_FOUND)
        if outcome.status == "paper_not_processed":
            raise PaperNotProcessedError("Only processed papers can be embedded; extract the paper first.")
        if outcome.status == "paper_busy":
            raise PaperBusyError("An extraction of this paper is already in progress.")
        raise JobConflictError("Another job for this paper was submitted at the same time; try again.")

    async def _dispatch_new(self, job: ProcessingJob) -> JobRead:
        """Step 5 for a newly created (committed, unconfirmed) job. Returns the job's persisted state (its
        HTTP status follows from submit_http_status), or raises BrokerUnavailableError (503) /
        NotFoundError (404)."""
        if await publish(self._dispatcher, job.kind, job.id):
            # Published: the job WILL run. Confirmation is non-fatal (it only logs on a database error):
            # an unconfirmed job may be re-published by recovery, and the lease makes that a no-op.
            await confirm_dispatched(self._factory, job.id)
            return await self._read_after_publish(job)
        return await self._after_publish_failure(job)

    async def _after_publish_failure(self, job: ProcessingJob) -> JobRead:
        try:
            marked = await self._jobs.mark_dispatch_failed(job.id)
            await self._session.commit()
        except _DATABASE_ERRORS as exc:
            await self._rollback_quietly()
            # Class name only. Nothing was marked: the job is still queued with dispatched_at NULL, so
            # recovery (worker startup, the CLI) or the client's re-submit will dispatch it.
            logger.error("Job %s: publishing failed and recording the failure failed too (%s); "
                         "the job stays queued and recoverable", job.id, type(exc).__name__)
            raise BrokerUnavailableError(BROKER_UNAVAILABLE) from None
        if marked:
            # The paper is free again. If a late message reaches a worker anyway, it finds a terminal job.
            raise BrokerUnavailableError(BROKER_UNAVAILABLE)
        # The guarded UPDATE matched no row: the job is no longer 'queued and unconfirmed' (recovery
        # published and confirmed it, a worker claimed or finished it, or it was deleted with its paper).
        current = await self._read(job.id)
        if current.status == "failed" and current.error_code == "dispatch_failed":
            raise BrokerUnavailableError(BROKER_UNAVAILABLE)
        logger.info("Job %s: publishing failed but the job had already progressed (%s); reporting it",
                    job.id, current.status)
        return current

    async def _read_after_publish(self, job: ProcessingJob) -> JobRead:
        """The persisted job; if the database cannot be read right now, the job as created (queued,
        dispatched=false). Never an error: the message is already with the broker."""
        try:
            return await self._read(job.id)
        except _DATABASE_ERRORS as exc:
            await self._rollback_quietly()
            logger.warning("Job %s was published but could not be re-read (%s); reporting it as created",
                           job.id, type(exc).__name__)
            return to_read(job, job.next_attempt_at, self._settings)

    async def _rollback_quietly(self) -> None:
        try:
            await self._session.rollback()
        except _DATABASE_ERRORS:  # the connection is gone; the session is discarded with the request
            pass

    async def _active_job(self, active: ProcessingJob, kind: str) -> SubmittedJob:
        if active.kind != kind:
            raise JobConflictError(
                f"A {active.kind} job is already active for this paper.",
                details=[{"job_id": str(active.id), "kind": active.kind, "status": active.status}],
            )
        # Idempotent re-submit doubles as the recovery nudge for this one job (no Beat in Day 10).
        await recover_jobs(self._factory, self._settings, self._dispatcher, job_id=active.id)
        return _submitted(await self._read(active.id), created=False)

    # --- reads ------------------------------------------------------------------------------------

    async def get(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> JobRead:
        job = await self._jobs.get_owned(job_id, owner_id)
        if job is None:
            raise NotFoundError(JOB_NOT_FOUND)
        now = await self._now()
        await self._session.commit()
        return to_read(job, now, self._settings)

    async def list_for_paper(
        self, owner_id: uuid.UUID, paper_id: uuid.UUID, *, limit: int, offset: int, kind: str | None = None
    ) -> Page[JobRead]:
        if await PaperRepository(self._session).get_owned(paper_id, owner_id) is None:
            raise NotFoundError(PAPER_NOT_FOUND)
        items, total = await self._jobs.list_for_paper_owned(paper_id, owner_id, limit=limit, offset=offset, kind=kind)
        now = await self._now()
        await self._session.commit()
        return Page[JobRead](
            items=[to_read(j, now, self._settings) for j in items], total=total, limit=limit, offset=offset
        )

    async def _read(self, job_id: uuid.UUID) -> JobRead:
        # Fresh read: the row may have been changed by recovery or confirmation in other sessions.
        job = (
            await self._session.execute(
                select(ProcessingJob).where(ProcessingJob.id == job_id).execution_options(populate_existing=True)
            )
        ).scalar_one_or_none()
        if job is None:  # deleted with its paper in the meantime
            await self._session.commit()
            raise NotFoundError(JOB_NOT_FOUND)
        now = await self._now()
        await self._session.commit()
        return to_read(job, now, self._settings)

    async def _now(self) -> datetime:
        return (await self._session.execute(select(func.now()))).scalar_one()
