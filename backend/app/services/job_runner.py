"""Executes ONE delivery of a background job (Day 10, Phase D). No Celery imports here.

The Celery task (Phase E) only calls JobRunner.run(job_id, task_id=..., attempt=...) and turns the
returned RunOutcome into "return" or "self.retry(countdown=...)". Everything else is here, on top of
the existing services, which are called unchanged:

  extraction  ExtractionService.extract(owner_id, paper_id)      (claim, T2, T3 and fencing as Day 6)
  embedding   EmbeddingService.run_for_paper(..., max_batches=N)  (advisory lock, guarded writes as Day 7)

One delivery:

  1 claim      short transaction: JobRepository.claim (new lease)          -> COMMIT
               claim missed -> classify_claim_miss -> ack / retry after the lease / fail at the cap
  2 context    short transaction: the job and its paper's OWNER, read from PostgreSQL
  3 work       with a heartbeat renewing the lease (own short transactions), NO transaction of ours open:
               pre-checks, then the existing service call; its outcome becomes a Decision
  4 record     short transaction, fenced by the lease: finish / release for retry / next slice -> COMMIT
               next slice: then publish the next message (job_dispatch.dispatch_and_confirm)

Retry and claim safety (approved architecture, issue 1):
  * failure before the claim       nothing changed; the job stays queued       -> retry with backoff
  * failure right after the claim  lease released (queued, retry_count + 1)    -> retry with backoff;
                                   if the release fails too, the lease stays and the retry waits for
                                   it to expire (own_live_lease), then takes it over
  * failure during extraction      transient DB errors -> release + retry; a live extraction claim
                                   (sync /extract, or our own orphaned claim) -> 'paper_busy' deferral
                                   of EXTRACTION_STALE_MINUTES + 1 min; handled PDF failures,
                                   'superseded' and unexpected errors are terminal
  * failure during an embedding    'database_error' -> release + retry (committed batches are kept);
    batch                          lock held -> 'embedding_run_active' deferral; model unavailable and
                                   paper changed are terminal
  * worker killed / redelivered    the lease expires; the redelivery (or recovery) takes it over and
                                   the existing paper claim / advisory lock / guarded writes keep the
                                   data consistent; extraction is not repeated if an extraction already
                                   SUCCEEDED after the job was submitted

Logs carry ids, kinds and fixed labels only: never chunk text, paths or driver messages.
"""

import asyncio
import contextlib
import logging
import random
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from sqlalchemy.exc import DBAPIError, InterfaceError, OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.exceptions import ConflictError, DatabaseUnavailableError, NotFoundError
from app.models.paper import Paper
from app.repositories.job_repository import (
    OWN_LEASE_RETRY_MARGIN_SECONDS,
    ExecutionContext,
    JobRepository,
    Lease,
    classify_claim_miss,
)
from app.repositories.paper_repository import PaperRepository
from app.schemas.extraction import ExtractionSummary
from app.services.embedding_service import EmbeddingRunResult, EmbeddingService
from app.services.extraction_service import ALREADY_PROCESSING, SUPERSEDED, ExtractionService
from app.services.job_dispatch import JobDispatcher, dispatch_and_confirm

logger = logging.getLogger(__name__)

# Exponential backoff for transient database errors: 30 s, 60 s, 120 s, ... capped, plus 0-10 % jitter.
BACKOFF_BASE_SECONDS = 30.0
BACKOFF_MAX_SECONDS = 600.0
BACKOFF_JITTER = 0.1
# Deferral while a (synchronous) embedding run holds the paper's lock.
EMBEDDING_LOCK_RETRY_SECONDS = 30.0

# Counters summed across embedding slices into processing_jobs.result (informational: the paper's
# authoritative embedding state is paper_chunk_embeddings, reported by GET /papers/{id}/embeddings).
_EMBEDDING_COUNTERS = ("discovered", "embedded", "skipped", "failed", "already_embedded", "vanished", "batches_processed")


# --- decisions (pure; unit-tested) --------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Finish:
    status: Literal["succeeded", "failed"]
    error_code: str | None = None
    result: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class Release:
    """Give the lease back and retry later (counts toward JOB_MAX_RETRIES)."""

    countdown_seconds: float
    error_code: str


@dataclass(frozen=True, slots=True)
class NextSlice:
    result: dict[str, Any]


@dataclass(frozen=True, slots=True)
class Skip:
    """Nothing to record: the job is gone with its paper."""

    reason: str


Decision = Finish | Release | NextSlice | Skip


@dataclass(frozen=True, slots=True)
class RunOutcome:
    """What the task does next. action: done (job terminal) | continued (next slice queued) |
    retry (self.retry after countdown_seconds) | ack (nothing to do; another execution or nobody
    owns the job)."""

    action: Literal["done", "continued", "retry", "ack"]
    reason: str
    countdown_seconds: float | None = None
    job_status: str | None = None
    error_code: str | None = None


def backoff_seconds(attempt: int, rng: random.Random | None = None) -> float:
    base = min(BACKOFF_BASE_SECONDS * (2 ** max(attempt, 0)), BACKOFF_MAX_SECONDS)
    return base * (1 + (rng or random).random() * BACKOFF_JITTER)


def is_transient_error(exc: BaseException) -> bool:
    """Errors worth a retry: the database (or the connection to it) was unavailable."""
    if isinstance(exc, DatabaseUnavailableError | OperationalError | InterfaceError):
        return True
    if isinstance(exc, DBAPIError) and exc.connection_invalidated:
        return True
    return isinstance(exc, OSError | TimeoutError)  # ConnectionError is an OSError


def paper_busy_countdown(settings: Settings) -> float:
    """Long enough for a live extraction claim to become stale (and reclaimable)."""
    return float((settings.extraction_stale_minutes + 1) * 60)


def map_extraction_summary(summary: ExtractionSummary) -> Finish:
    result = summary.model_dump(mode="json")
    if summary.status == "processed":
        return Finish("succeeded", result=result)
    return Finish("failed", "extraction_failed", result)


def map_extraction_error(
    exc: BaseException, *, settings: Settings, attempt: int, paper_processing: bool | None = None,
    rng: random.Random | None = None,
) -> Decision:
    if isinstance(exc, ConflictError):
        if exc.message == ALREADY_PROCESSING:
            return Release(paper_busy_countdown(settings), "paper_busy")
        if exc.message == SUPERSEDED:
            return Finish("failed", "superseded")
        # Unknown conflict text: decide from the paper itself.
        if paper_processing:
            return Release(paper_busy_countdown(settings), "paper_busy")
        return Finish("failed", "superseded")
    if isinstance(exc, NotFoundError):
        return Skip("paper_missing")
    if is_transient_error(exc):
        return Release(backoff_seconds(attempt, rng), "database_error")
    return Finish("failed", "internal_error")


def embedding_progress(previous: dict[str, Any] | None, run: EmbeddingRunResult) -> dict[str, Any]:
    previous = previous or {}
    totals: dict[str, Any] = {name: int(previous.get(name, 0)) + getattr(run, name) for name in _EMBEDDING_COUNTERS}
    totals.update(
        embedding_config=run.embedding_config,
        stopped_reason=run.stopped_reason,
        remaining_pending=run.remaining_pending,
        exhausted=run.exhausted,
    )
    return totals


def map_embedding_result(
    run: EmbeddingRunResult, *, previous: dict[str, Any] | None, attempt: int, rng: random.Random | None = None
) -> Decision:
    progress = embedding_progress(previous, run)
    if run.stopped_reason == "completed":
        return Finish("succeeded", result=progress)
    if run.stopped_reason == "batch_limit":
        if run.remaining_pending == 0:
            return Finish("succeeded", result=progress)
        return NextSlice(progress)
    if run.stopped_reason == "paper_changed":
        return Finish("failed", "paper_changed", progress)
    if run.stopped_reason == "model_unavailable":
        return Finish("failed", "model_unavailable", progress)
    # database_error: this slice's uncommitted batch was rolled back; committed ones are kept.
    return Release(backoff_seconds(attempt, rng), "database_error")


def map_embedding_error(
    exc: BaseException, *, paper_processed: bool | None, attempt: int, rng: random.Random | None = None
) -> Decision:
    if isinstance(exc, ConflictError):
        if paper_processed is False:
            return Finish("failed", "paper_not_processed")
        return Release(EMBEDDING_LOCK_RETRY_SECONDS, "embedding_run_active")
    if isinstance(exc, NotFoundError):
        return Skip("paper_missing")
    if is_transient_error(exc):
        return Release(backoff_seconds(attempt, rng), "database_error")
    return Finish("failed", "internal_error")


# --- heartbeat ------------------------------------------------------------------------------------------


class _Heartbeat:
    """Renews the lease every `interval` seconds in its own short transactions. `lost` becomes True
    when a renewal finds the lease no longer ours; a renewal that fails (DB down) is retried at the
    next tick, and if renewals keep failing the lease simply expires (another delivery may then take
    over; this execution's final write is fenced out)."""

    def __init__(
        self, session_factory: async_sessionmaker[AsyncSession], lease: Lease, *, lease_seconds: float, interval: float
    ) -> None:
        self._factory = session_factory
        self._lease = lease
        self._lease_seconds = lease_seconds
        self._interval = interval
        self.lost = False
        self.renewals = 0
        self._task: asyncio.Task[None] | None = None

    async def __aenter__(self) -> "_Heartbeat":
        self._task = asyncio.create_task(self._loop())
        return self

    async def __aexit__(self, *_: object) -> None:
        assert self._task is not None
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._task

    async def _loop(self) -> None:
        while True:
            await asyncio.sleep(self._interval)
            try:
                async with self._factory() as session:
                    renewed = await JobRepository(session).heartbeat(
                        self._lease.job_id, self._lease.lease_id, lease_seconds=self._lease_seconds
                    )
                    await session.commit()
            except Exception as exc:  # noqa: BLE001 - never let the heartbeat kill the work
                logger.warning("Heartbeat of job %s failed (%s); retrying", self._lease.job_id, type(exc).__name__)
                continue
            if renewed is None:
                self.lost = True
                logger.warning("Job %s lost its lease while running; its result will not be recorded",
                               self._lease.job_id)
                return
            self.renewals += 1


# --- the runner -----------------------------------------------------------------------------------------


class JobRunner:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        settings: Settings,
        dispatcher: JobDispatcher,
        *,
        extraction_service: Callable[[AsyncSession], ExtractionService],
        embedding_service: EmbeddingService,
        rng: random.Random | None = None,
        heartbeat_seconds: float | None = None,
    ) -> None:
        self._factory = session_factory
        self._settings = settings
        self._dispatcher = dispatcher
        self._extraction_service = extraction_service
        self._embedding = embedding_service
        self._rng = rng
        self._lease_seconds = float(settings.job_lease_seconds)
        self._heartbeat_seconds = heartbeat_seconds if heartbeat_seconds is not None else settings.job_heartbeat_seconds
        self._max_retries = settings.job_max_retries

    # --- one delivery -----------------------------------------------------------------------------

    async def run(self, job_id: uuid.UUID, *, task_id: str, attempt: int = 0) -> RunOutcome:
        """Execute one delivery of the job. `attempt` = Celery's request.retries (backoff only)."""
        try:
            lease = await self._claim(job_id, task_id)
        except Exception as exc:
            if is_transient_error(exc):  # nothing changed: the job is still queued
                return self._log(job_id, RunOutcome("retry", "claim_failed", backoff_seconds(attempt, self._rng)))
            raise
        if lease is None:
            return self._log(job_id, await self._claim_missed(job_id, task_id, attempt))

        try:
            context = await self._context(job_id)
        except Exception as exc:
            decision: Decision = (
                Release(backoff_seconds(attempt, self._rng), "database_error")
                if is_transient_error(exc) else Finish("failed", "internal_error")
            )
            if not is_transient_error(exc):
                logger.error("Job %s: reading its context failed unexpectedly (%s)", job_id, type(exc).__name__)
            return self._log(job_id, await self._record(lease, decision, lost=False))
        if context is None:
            return self._log(job_id, RunOutcome("ack", "job_missing"))

        async with _Heartbeat(self._factory, lease, lease_seconds=self._lease_seconds,
                              interval=self._heartbeat_seconds) as heartbeat:
            try:
                if lease.kind == "extraction":
                    decision = await self._extraction(context, attempt)
                else:
                    decision = await self._embedding_slice(context, attempt)
            except Exception as exc:  # safety net: the handlers map every expected error themselves
                logger.error("Job %s failed unexpectedly (%s)", job_id, type(exc).__name__)
                decision = Finish("failed", "internal_error")
        return self._log(job_id, await self._record(lease, decision, lost=heartbeat.lost))

    # --- steps --------------------------------------------------------------------------------------

    async def _claim(self, job_id: uuid.UUID, task_id: str) -> Lease | None:
        async with self._factory() as session:
            lease = await JobRepository(session).claim(
                job_id, task_id=task_id, lease_seconds=self._lease_seconds, max_retries=self._max_retries
            )
            await session.commit()
            return lease

    async def _claim_missed(self, job_id: uuid.UUID, task_id: str, attempt: int) -> RunOutcome:
        try:
            async with self._factory() as session:
                state = await JobRepository(session).job_state(job_id)
                await session.commit()
        except Exception as exc:
            if is_transient_error(exc):
                return RunOutcome("retry", "claim_check_failed", backoff_seconds(attempt, self._rng))
            raise
        miss = classify_claim_miss(state, task_id=task_id, max_retries=self._max_retries)
        if miss.reason in ("missing", "terminal", "foreign_live_lease"):
            return RunOutcome("ack", miss.reason)
        if miss.reason in ("own_live_lease", "claimable"):
            return RunOutcome("retry", miss.reason, miss.retry_in_seconds)
        # exhausted: no execution may claim it any more -> make that visible.
        try:
            async with self._factory() as session:
                code = await JobRepository(session).fail_exhausted(job_id, max_retries=self._max_retries)
                await session.commit()
        except Exception as exc:
            if is_transient_error(exc):
                return RunOutcome("retry", "exhausted_record_failed", backoff_seconds(attempt, self._rng))
            raise
        if code is None:
            return RunOutcome("ack", "exhausted_already_recorded")
        return RunOutcome("done", "exhausted", job_status="failed", error_code=code)

    async def _context(self, job_id: uuid.UUID) -> ExecutionContext | None:
        async with self._factory() as session:
            context = await JobRepository(session).get_execution_context(job_id)
            await session.commit()
            return context

    async def _paper(self, paper_id: uuid.UUID, owner_id: uuid.UUID) -> Paper | None:
        async with self._factory() as session:
            paper = await PaperRepository(session).get_owned(paper_id, owner_id)
            await session.commit()
            return paper

    async def _extraction(self, context: ExecutionContext, attempt: int) -> Decision:
        job, owner_id = context.job, context.owner_id
        try:
            paper = await self._paper(job.paper_id, owner_id)
        except Exception as exc:
            return map_extraction_error(exc, settings=self._settings, attempt=attempt, rng=self._rng)
        if paper is None:
            return Skip("paper_missing")
        # Idempotency: an extraction that SUCCEEDED after this job was submitted already did the work
        # (e.g. a crash after T2 committed, or a synchronous /extract in between). Not re-run.
        if (
            paper.status == "processed"
            and paper.last_extraction_failure_code is None
            and paper.last_extraction_attempt_at is not None
            and paper.last_extraction_attempt_at > job.created_at
        ):
            return Finish("succeeded", result=_satisfied_result(paper))
        # A synchronous embedding run holds the paper's lock: defer (an extraction would only make it
        # stop with paper_changed). Read-only, never loads the model.
        try:
            embedding_status = await self._embedding.status(job.paper_id, owner_id)
        except Exception as exc:
            return map_extraction_error(exc, settings=self._settings, attempt=attempt, rng=self._rng)
        if embedding_status.run_in_progress:
            return Release(EMBEDDING_LOCK_RETRY_SECONDS, "embedding_run_active")
        try:
            async with self._factory() as session:
                summary = await self._extraction_service(session).extract(owner_id, job.paper_id)
        except Exception as exc:
            processing = None
            if isinstance(exc, ConflictError) and exc.message not in (ALREADY_PROCESSING, SUPERSEDED):
                processing = await self._paper_status_is(job.paper_id, owner_id, "processing")
            if not isinstance(exc, ConflictError | NotFoundError) and not is_transient_error(exc):
                logger.error("Extraction job %s failed unexpectedly (%s)", job.id, type(exc).__name__)
            return map_extraction_error(exc, settings=self._settings, attempt=attempt, paper_processing=processing,
                                        rng=self._rng)
        return map_extraction_summary(summary)

    async def _embedding_slice(self, context: ExecutionContext, attempt: int) -> Decision:
        job, owner_id = context.job, context.owner_id
        try:
            paper = await self._paper(job.paper_id, owner_id)
        except Exception as exc:
            return map_embedding_error(exc, paper_processed=None, attempt=attempt, rng=self._rng)
        if paper is None:
            return Skip("paper_missing")
        if paper.status != "processed":
            return Finish("failed", "paper_not_processed", job.result)
        if paper.processed_at != job.paper_processed_at:
            # Re-extracted since submission: never continue into the new chunks.
            return Finish("failed", "paper_changed", job.result)
        try:
            run = await self._embedding.run_for_paper(
                job.paper_id, owner_id, max_batches=self._settings.embedding_job_batches_per_slice
            )
        except Exception as exc:
            processed = None
            if isinstance(exc, ConflictError):
                processed = await self._paper_status_is(job.paper_id, owner_id, "processed")
            elif not isinstance(exc, NotFoundError) and not is_transient_error(exc):
                logger.error("Embedding job %s failed unexpectedly (%s)", job.id, type(exc).__name__)
            return map_embedding_error(exc, paper_processed=processed, attempt=attempt, rng=self._rng)
        return map_embedding_result(run, previous=job.result, attempt=attempt, rng=self._rng)

    async def _paper_status_is(self, paper_id: uuid.UUID, owner_id: uuid.UUID, status: str) -> bool | None:
        try:
            paper = await self._paper(paper_id, owner_id)
        except Exception:  # noqa: BLE001 - unknown: the mapping treats None conservatively
            return None
        return None if paper is None else paper.status == status

    # --- recording the decision (fenced by the lease) ----------------------------------------------------

    async def _record(self, lease: Lease, decision: Decision, *, lost: bool) -> RunOutcome:
        if isinstance(decision, Skip):
            return RunOutcome("ack", decision.reason)
        if lost:
            # Our lease was taken over while we worked: the new owner records the outcome. (Data is safe:
            # the paper claim, the advisory lock and the guarded writes fenced this execution too.)
            return RunOutcome("ack", "lease_lost")
        # If the database is unavailable for the record step, our lease stays until it expires; the
        # retry then takes it over and repeats the (idempotent) work or the pre-checks finish it.
        lease_wait = self._lease_seconds + OWN_LEASE_RETRY_MARGIN_SECONDS
        try:
            async with self._factory() as session:
                repository = JobRepository(session)
                if isinstance(decision, Finish):
                    written = await repository.finish(
                        lease.job_id, lease.lease_id, status=decision.status, error_code=decision.error_code,
                        result=decision.result, count_slice=lease.kind == "embedding" and decision.status == "succeeded",
                    )
                    await session.commit()
                    if not written:
                        return RunOutcome("ack", "lease_lost")
                    return RunOutcome("done", "finished", job_status=decision.status, error_code=decision.error_code)
                if isinstance(decision, Release):
                    released = await repository.release_for_retry(
                        lease.job_id, lease.lease_id, countdown_seconds=decision.countdown_seconds,
                        error_code=decision.error_code, max_retries=self._max_retries,
                    )
                    await session.commit()
                    if released is None:
                        return RunOutcome("ack", "lease_lost")
                    if released == "exhausted":
                        return RunOutcome("done", "retries_exhausted", job_status="failed", error_code="retries_exhausted")
                    return RunOutcome("retry", decision.error_code, decision.countdown_seconds)
                continued = await repository.continue_slice(lease.job_id, lease.lease_id, result=decision.result)
                await session.commit()
        except Exception as exc:
            if not is_transient_error(exc):
                raise
            wait = lease_wait
            if isinstance(decision, Release):
                wait = max(decision.countdown_seconds, lease_wait)
            return RunOutcome("retry", "record_failed", wait)
        if not continued:
            return RunOutcome("ack", "lease_lost")
        published = await dispatch_and_confirm(self._factory, self._dispatcher, lease.kind, lease.job_id)
        # Not published: the job is queued with dispatched_at NULL, and job recovery re-dispatches it.
        return RunOutcome("continued", "next_slice_dispatched" if published else "next_slice_awaiting_recovery",
                          job_status="queued")

    def _log(self, job_id: uuid.UUID, outcome: RunOutcome) -> RunOutcome:
        log = logger.warning if outcome.action == "retry" or outcome.error_code else logger.info
        log("Job %s delivery: %s (%s)%s", job_id, outcome.action, outcome.reason,
            "" if outcome.countdown_seconds is None else f", retry in {outcome.countdown_seconds:.0f}s")
        return outcome


def _satisfied_result(paper: Paper) -> dict[str, Any]:
    return {
        "satisfied_by_other_attempt": True,
        "paper_status": paper.status,
        "page_count": paper.page_count,
        "structure_source": paper.structure_source,
        "grobid_outcome": paper.grobid_outcome,
        "processed_at": None if paper.processed_at is None else paper.processed_at.isoformat(),
    }
