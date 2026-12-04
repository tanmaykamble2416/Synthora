"""Data access for background jobs (Day 10). PostgreSQL is the only source of job state.

Every method is ONE statement (or one short, explicitly described sequence) and never commits:
the caller owns the transaction and keeps it short (no transaction is ever open while a job's
work runs). All timing uses the DATABASE clock (now()), so app/worker clock skew cannot matter.

Ownership. Owner-facing reads take owner_id and filter by workspaces.owner_id inside the same
statement (as PaperRepository does). Worker-side methods take only a job id: the owner is READ
from the database (get_execution_context), never taken from a message or a client.

Lifecycle (all transitions are conditional UPDATEs; a transition that does not apply changes nothing):

  submit            INSERT ... SELECT FROM papers ... ON CONFLICT (paper_id) WHERE active DO NOTHING
                    -> queued, dispatched_at NULL
  mark_dispatched   queued & dispatched_at NULL                 -> dispatched_at = now()
  mark_dispatch_failed  queued & dispatched_at NULL             -> failed / dispatch_failed
  claim             queued & retry_count < max
                    | running & lease expired & retry_count+1 < max (takeover; retry_count + 1)
                                                                -> running, NEW lease
  heartbeat         running & lease_id = mine                   -> lease_expires_at = now() + ttl
  release_for_retry running & lease_id = mine                   -> queued (retry_count + 1), or
                                                                   failed / retries_exhausted at the cap
  continue_slice    running & lease_id = mine                   -> queued, next slice (retry_count = 0)
  finish            running & lease_id = mine                   -> succeeded | failed / <code>
  fail_exhausted    queued at the cap | running, expired, at the cap
                                                                -> failed / retries_exhausted | worker_lost
  recover           undispatched | presumed lost | expired lease -> queued for (re)dispatch, or failed at the cap

Fencing: every write of an execution carries `lease_id = :mine AND status = 'running'`. Once the
lease has been taken over (or the job finished, or the paper was deleted), such a write matches no
row and returns None/False; it never changes another execution's job.

One active job per paper (both kinds): enforced by the partial unique index
uq_processing_jobs_active_paper. submit() relies on it, not on a prior SELECT.
"""

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal

from sqlalchemy import ColumnElement, and_, case, func, literal, or_, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.paper import Paper
from app.models.processing_job import (
    ACTIVE_JOB_STATUSES,
    JOB_ERROR_CODES,
    JOB_KINDS,
    LEASE_TASK_ID_MAX_LENGTH,
    TERMINAL_JOB_STATUSES,
    ProcessingJob,
)
from app.models.workspace import Workspace
from app.repositories.paper_repository import CLAIMABLE_STATUSES, owned_paper_ids

SUBMIT_ATTEMPTS = 3

SubmitStatus = Literal[
    "created",  # a new queued job (to be dispatched by the caller after COMMIT)
    "existing",  # an active job of the SAME kind already exists (idempotent submit)
    "job_conflict",  # an active job of the OTHER kind exists
    "paper_not_found",  # missing, or not the owner's
    "paper_not_processed",  # embedding requested for a paper that is not 'processed'
    "paper_busy",  # extraction requested while an extraction claim is live (not stale)
    "contended",  # the active job kept changing under us; the caller may retry later
]
ClaimMissReason = Literal[
    "missing",  # no such job (its paper was deleted): acknowledge, nothing to do
    "terminal",  # already succeeded/failed: a duplicate delivery, acknowledge
    "own_live_lease",  # held by THIS message's earlier attempt: retry after the lease expires
    "foreign_live_lease",  # held by another live execution: acknowledge (that execution owns it)
    "exhausted",  # at the retry cap: mark failed (fail_exhausted), acknowledge
    "claimable",  # became claimable between the claim and this check: retry shortly
]
ReleaseOutcome = Literal["requeued", "exhausted"]

_ACTIVE = ProcessingJob.status.in_(ACTIVE_JOB_STATUSES)
_ACTIVE_INDEX_WHERE = text("status IN ({})".format(", ".join(f"'{s}'" for s in ACTIVE_JOB_STATUSES)))


@dataclass(frozen=True, slots=True)
class SubmitOutcome:
    status: SubmitStatus
    # The created job (created), or the active job (existing / job_conflict); else None.
    job: ProcessingJob | None = None


@dataclass(frozen=True, slots=True)
class Lease:
    """What a successful claim hands to the execution. lease_id fences all its later writes."""

    job_id: uuid.UUID
    lease_id: uuid.UUID
    task_id: str
    kind: str
    paper_id: uuid.UUID
    workspace_id: uuid.UUID
    expires_at: datetime
    retry_count: int  # after this claim (a takeover of an expired lease counts the dead execution)


@dataclass(frozen=True, slots=True)
class JobState:
    """A job's lease-relevant state, read with the database clock."""

    status: str
    lease_task_id: str | None
    lease_remaining_seconds: float | None  # > 0: live lease; <= 0: expired; None: no lease
    retry_count: int


@dataclass(frozen=True, slots=True)
class ClaimMiss:
    reason: ClaimMissReason
    retry_in_seconds: float | None = None  # set for own_live_lease and claimable


@dataclass(frozen=True, slots=True)
class ExecutionContext:
    """A job plus its paper's owner, both read from PostgreSQL (never from the task message)."""

    job: ProcessingJob
    owner_id: uuid.UUID


@dataclass(frozen=True, slots=True)
class RecoveryResult:
    to_dispatch: list[uuid.UUID]  # now queued with dispatched_at NULL: publish, then mark_dispatched
    failed: list[tuple[uuid.UUID, str]]  # (job id, error_code) marked failed at the retry cap


# Lease margins (seconds) used when a delivery must wait for an earlier lease.
OWN_LEASE_RETRY_MARGIN_SECONDS = 5.0
CLAIMABLE_RETRY_SECONDS = 1.0


def extraction_claimable(stale_after: timedelta) -> ColumnElement[bool]:
    """EXACTLY the condition of PaperRepository.claim_for_extraction: a paper can be claimed when its
    status is claimable, or it is 'processing' and its stale-recovery clock (papers.updated_at, the
    clock claim_for_extraction itself uses) is older than stale_after. Kept identical on purpose
    (a parity test compares the two); it is an early refusal only, never an authorisation."""
    return or_(
        Paper.status.in_(CLAIMABLE_STATUSES),
        and_(Paper.status == "processing", Paper.updated_at < func.now() - stale_after),
    )


def classify_claim_miss(
    state: JobState | None, *, task_id: str, max_retries: int, margin_seconds: float = OWN_LEASE_RETRY_MARGIN_SECONDS
) -> ClaimMiss:
    """Why claim() returned None, and what the delivery should do. Pure function (unit-tested).

    A delivery never silently drops a job that has no live owner: every non-terminal outcome is
    either a scheduled retry, a job marked failed, or a live lease whose own message is unacked."""
    if state is None:
        return ClaimMiss("missing")
    if state.status in TERMINAL_JOB_STATUSES:
        return ClaimMiss("terminal")
    if state.status == "queued":
        if state.retry_count >= max_retries:
            return ClaimMiss("exhausted")
        return ClaimMiss("claimable", CLAIMABLE_RETRY_SECONDS)
    # running
    remaining = state.lease_remaining_seconds if state.lease_remaining_seconds is not None else 0.0
    if remaining > 0:
        if state.lease_task_id == task_id:
            return ClaimMiss("own_live_lease", remaining + margin_seconds)
        return ClaimMiss("foreign_live_lease")
    if state.retry_count + 1 >= max_retries:
        return ClaimMiss("exhausted")
    return ClaimMiss("claimable", CLAIMABLE_RETRY_SECONDS)


def _check_error_code(code: str) -> None:
    if code not in JOB_ERROR_CODES:
        raise ValueError(f"unknown job error code: {code!r}")


def _check_positive(name: str, value: float) -> None:
    if not value > 0:
        raise ValueError(f"{name} must be positive")


def _owned_job(owner_id: uuid.UUID) -> ColumnElement[bool]:
    return ProcessingJob.workspace_id.in_(select(Workspace.id).where(Workspace.owner_id == owner_id))


def _fenced(job_id: uuid.UUID, lease_id: uuid.UUID) -> tuple[ColumnElement[bool], ...]:
    return (ProcessingJob.id == job_id, ProcessingJob.lease_id == lease_id, ProcessingJob.status == "running")


_CLEAR_LEASE: dict[str, Any] = {"lease_id": None, "lease_task_id": None, "lease_expires_at": None}


class JobRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    # --- owner-facing reads -----------------------------------------------------------------------

    async def get_owned(self, job_id: uuid.UUID, owner_id: uuid.UUID) -> ProcessingJob | None:
        stmt = select(ProcessingJob).where(ProcessingJob.id == job_id, _owned_job(owner_id))
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def active_for_paper_owned(self, paper_id: uuid.UUID, owner_id: uuid.UUID) -> ProcessingJob | None:
        stmt = select(ProcessingJob).where(ProcessingJob.paper_id == paper_id, _ACTIVE, _owned_job(owner_id))
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def list_for_paper_owned(
        self, paper_id: uuid.UUID, owner_id: uuid.UUID, *, limit: int, offset: int, kind: str | None = None
    ) -> tuple[list[ProcessingJob], int]:
        criteria = [ProcessingJob.paper_id == paper_id, _owned_job(owner_id)]
        if kind is not None:
            criteria.append(ProcessingJob.kind == kind)
        total = (await self._session.execute(select(func.count()).select_from(ProcessingJob).where(*criteria))).scalar_one()
        stmt = (
            select(ProcessingJob)
            .where(*criteria)
            .order_by(ProcessingJob.created_at.desc(), ProcessingJob.id.desc())
            .limit(limit)
            .offset(offset)
        )
        return list((await self._session.execute(stmt)).scalars().all()), total

    # --- submission ---------------------------------------------------------------------------------

    async def submit(
        self,
        *,
        paper_id: uuid.UUID,
        owner_id: uuid.UUID,
        kind: str,
        extraction_stale_after: timedelta,
        job_id: uuid.UUID | None = None,
    ) -> SubmitOutcome:
        """Create a queued job unless the paper already has an active job (either kind).

        Existence, ownership, the paper precondition and the one-active-job rule are decided by ONE
        INSERT ... SELECT ... ON CONFLICT DO NOTHING, so there is no check-then-insert window. A
        concurrent submission waits on the unique index entry and then inserts nothing. When nothing
        was inserted, follow-up reads classify why; if the active job vanished in between (it just
        finished), the insert is retried (at most SUBMIT_ATTEMPTS times). READ COMMITTED isolation is
        required: each statement must see rows committed by concurrent submissions. The caller
        commits, THEN publishes the message."""
        if kind not in JOB_KINDS:
            raise ValueError(f"unknown job kind: {kind!r}")
        new_id = job_id or uuid.uuid4()
        if kind == "embedding":
            precondition: ColumnElement[bool] = Paper.status == "processed"
            snapshot: Any = Paper.processed_at
        else:
            precondition = extraction_claimable(extraction_stale_after)
            snapshot = literal(None, ProcessingJob.paper_processed_at.type)
        source = select(
            literal(new_id, ProcessingJob.id.type),
            Paper.id,
            Paper.workspace_id,
            literal(kind, ProcessingJob.kind.type),
            snapshot,
        ).where(Paper.id == paper_id, Paper.id.in_(owned_paper_ids(owner_id)), precondition)
        stmt = (
            pg_insert(ProcessingJob)
            .from_select(["id", "paper_id", "workspace_id", "kind", "paper_processed_at"], source)
            .on_conflict_do_nothing(index_elements=[ProcessingJob.paper_id], index_where=_ACTIVE_INDEX_WHERE)
            .returning(ProcessingJob.id)
        )
        for _ in range(SUBMIT_ATTEMPTS):
            created = (await self._session.execute(stmt)).scalar_one_or_none()
            if created is not None:
                job = (await self._session.execute(select(ProcessingJob).where(ProcessingJob.id == created))).scalar_one()
                return SubmitOutcome("created", job)
            active = await self.active_for_paper_owned(paper_id, owner_id)
            if active is not None:
                return SubmitOutcome("existing" if active.kind == kind else "job_conflict", active)
            refusal = await self._paper_refusal(paper_id, owner_id, kind, extraction_stale_after)
            if refusal is not None:
                return SubmitOutcome(refusal)
            # Nothing blocks any more: the active job finished between the INSERT and the reads.
        return SubmitOutcome("contended")

    async def _paper_refusal(
        self, paper_id: uuid.UUID, owner_id: uuid.UUID, kind: str, stale_after: timedelta
    ) -> SubmitStatus | None:
        stmt = select(Paper.status, extraction_claimable(stale_after).label("claimable")).where(
            Paper.id == paper_id, Paper.id.in_(owned_paper_ids(owner_id))
        )
        row = (await self._session.execute(stmt)).one_or_none()
        if row is None:
            return "paper_not_found"
        if kind == "embedding" and row.status != "processed":
            return "paper_not_processed"
        if kind == "extraction" and not row.claimable:
            return "paper_busy"
        return None

    # --- dispatch state -----------------------------------------------------------------------------

    async def mark_dispatched(self, job_id: uuid.UUID) -> bool:
        """After the broker accepted the message: dispatched_at = now(). Only for a queued job whose
        publish is not yet confirmed (idempotent; a no-op once the job has moved on)."""
        stmt = (
            update(ProcessingJob)
            .where(ProcessingJob.id == job_id, ProcessingJob.status == "queued", ProcessingJob.dispatched_at.is_(None))
            .values(dispatched_at=func.now())
            .returning(ProcessingJob.id)
        )
        return (await self._session.execute(stmt)).first() is not None

    async def mark_dispatch_failed(self, job_id: uuid.UUID) -> bool:
        """The first publish failed: free the paper's slot (failed / dispatch_failed). Only while the
        publish is still unconfirmed; if a late message is delivered anyway it finds a terminal job."""
        stmt = (
            update(ProcessingJob)
            .where(ProcessingJob.id == job_id, ProcessingJob.status == "queued", ProcessingJob.dispatched_at.is_(None))
            .values(status="failed", error_code="dispatch_failed", finished_at=func.now())
            .returning(ProcessingJob.id)
        )
        return (await self._session.execute(stmt)).first() is not None

    # --- execution (worker side) --------------------------------------------------------------------

    async def get_execution_context(self, job_id: uuid.UUID) -> ExecutionContext | None:
        """The job and its paper's owner, joined in one statement (job -> workspace -> owner)."""
        stmt = (
            select(ProcessingJob, Workspace.owner_id)
            .join(Workspace, Workspace.id == ProcessingJob.workspace_id)
            .where(ProcessingJob.id == job_id)
        )
        row = (await self._session.execute(stmt)).one_or_none()
        return None if row is None else ExecutionContext(job=row[0], owner_id=row[1])

    async def claim(self, job_id: uuid.UUID, *, task_id: str, lease_seconds: float, max_retries: int) -> Lease | None:
        """Take the job: a queued job below the retry cap, or a running job whose lease EXPIRED
        (takeover of a dead execution, counted in retry_count). A live lease is never taken.
        Returns None if nothing was claimed; classify with job_state() + classify_claim_miss()."""
        if not task_id or len(task_id) > LEASE_TASK_ID_MAX_LENGTH:
            raise ValueError("task_id must be a non-empty Celery task id")
        _check_positive("lease_seconds", lease_seconds)
        if max_retries < 1:
            raise ValueError("max_retries must be at least 1")
        lease_id = uuid.uuid4()
        is_takeover = ProcessingJob.status == "running"
        stmt = (
            update(ProcessingJob)
            .where(
                ProcessingJob.id == job_id,
                or_(
                    and_(ProcessingJob.status == "queued", ProcessingJob.retry_count < max_retries),
                    and_(
                        is_takeover,
                        ProcessingJob.lease_expires_at < func.now(),
                        ProcessingJob.retry_count + 1 < max_retries,
                    ),
                ),
            )
            # In UPDATE ... SET, column references are the row's OLD values (status before the claim).
            .values(
                status="running",
                lease_id=lease_id,
                lease_task_id=task_id,
                lease_expires_at=func.now() + timedelta(seconds=lease_seconds),
                started_at=func.coalesce(ProcessingJob.started_at, func.now()),
                retry_count=ProcessingJob.retry_count + case((is_takeover, 1), else_=0),
                last_error_code=case((is_takeover, "worker_lost"), else_=ProcessingJob.last_error_code),
            )
            .returning(
                ProcessingJob.kind,
                ProcessingJob.paper_id,
                ProcessingJob.workspace_id,
                ProcessingJob.lease_expires_at,
                ProcessingJob.retry_count,
            )
        )
        row = (await self._session.execute(stmt)).one_or_none()
        if row is None:
            return None
        return Lease(
            job_id=job_id,
            lease_id=lease_id,
            task_id=task_id,
            kind=row.kind,
            paper_id=row.paper_id,
            workspace_id=row.workspace_id,
            expires_at=row.lease_expires_at,
            retry_count=row.retry_count,
        )

    async def job_state(self, job_id: uuid.UUID) -> JobState | None:
        stmt = select(
            ProcessingJob.status,
            ProcessingJob.lease_task_id,
            func.extract("epoch", ProcessingJob.lease_expires_at - func.now()).label("remaining"),
            ProcessingJob.retry_count,
        ).where(ProcessingJob.id == job_id)
        row = (await self._session.execute(stmt)).one_or_none()
        if row is None:
            return None
        remaining = None if row.remaining is None else float(row.remaining)
        return JobState(row.status, row.lease_task_id, remaining, row.retry_count)

    async def heartbeat(self, job_id: uuid.UUID, lease_id: uuid.UUID, *, lease_seconds: float) -> datetime | None:
        """Renew MY lease. None = the lease is no longer mine (taken over, finished, or deleted)."""
        _check_positive("lease_seconds", lease_seconds)
        stmt = (
            update(ProcessingJob)
            .where(*_fenced(job_id, lease_id))
            .values(lease_expires_at=func.now() + timedelta(seconds=lease_seconds))
            .returning(ProcessingJob.lease_expires_at)
        )
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def release_for_retry(
        self,
        job_id: uuid.UUID,
        lease_id: uuid.UUID,
        *,
        countdown_seconds: float,
        error_code: str,
        max_retries: int,
    ) -> ReleaseOutcome | None:
        """Give MY lease back before a Celery retry: queued again with retry_count + 1 and
        next_attempt_at = now() + countdown (the retry message is published by Celery right after;
        dispatched_at is set accordingly, and a lost retry message is found by recover()). At the
        retry cap the job is marked failed / retries_exhausted instead. None = not my lease."""
        _check_error_code(error_code)
        if countdown_seconds < 0:
            raise ValueError("countdown_seconds must not be negative")
        exhausted = ProcessingJob.retry_count + 1 >= max_retries
        stmt = (
            update(ProcessingJob)
            .where(*_fenced(job_id, lease_id))
            .values(
                status=case((exhausted, "failed"), else_="queued"),
                error_code=case((exhausted, "retries_exhausted"), else_=None),
                finished_at=case((exhausted, func.now()), else_=None),
                dispatched_at=case((exhausted, ProcessingJob.dispatched_at), else_=func.now()),
                next_attempt_at=func.now() + timedelta(seconds=countdown_seconds),
                last_error_code=error_code,
                retry_count=ProcessingJob.retry_count + 1,
                **_CLEAR_LEASE,
            )
            .returning(ProcessingJob.status)
        )
        status = (await self._session.execute(stmt)).scalar_one_or_none()
        if status is None:
            return None
        return "exhausted" if status == "failed" else "requeued"

    async def continue_slice(self, job_id: uuid.UUID, lease_id: uuid.UUID, *, result: dict[str, Any] | None) -> bool:
        """MY slice committed its work: queued for the next slice (the paper stays reserved), progress
        resets retry_count, and the next message must be published (dispatched_at NULL)."""
        stmt = (
            update(ProcessingJob)
            .where(*_fenced(job_id, lease_id))
            .values(
                status="queued",
                slices_completed=ProcessingJob.slices_completed + 1,
                retry_count=0,
                last_error_code=None,
                result=result,
                dispatched_at=None,
                next_attempt_at=func.now(),
                **_CLEAR_LEASE,
            )
            .returning(ProcessingJob.id)
        )
        return (await self._session.execute(stmt)).first() is not None

    async def finish(
        self,
        job_id: uuid.UUID,
        lease_id: uuid.UUID,
        *,
        status: str,
        error_code: str | None = None,
        result: dict[str, Any] | None = None,
        count_slice: bool = False,
    ) -> bool:
        """Terminal transition of MY job: succeeded (no error_code) or failed (with one)."""
        if status not in TERMINAL_JOB_STATUSES:
            raise ValueError(f"not a terminal status: {status!r}")
        if (status == "failed") != (error_code is not None):
            raise ValueError("a failed job needs an error_code, and only a failed job has one")
        if error_code is not None:
            _check_error_code(error_code)
        values: dict[str, Any] = {
            "status": status,
            "error_code": error_code,
            "result": result,
            "finished_at": func.now(),
            **_CLEAR_LEASE,
        }
        if count_slice:
            values["slices_completed"] = ProcessingJob.slices_completed + 1
        stmt = update(ProcessingJob).where(*_fenced(job_id, lease_id)).values(**values).returning(ProcessingJob.id)
        return (await self._session.execute(stmt)).first() is not None

    async def fail_exhausted(self, job_id: uuid.UUID, *, max_retries: int) -> str | None:
        """A job no execution may claim any more: queued at the cap -> retries_exhausted; running
        with an expired lease at the cap -> worker_lost. A live lease is never touched. Returns
        the error_code written, or None if the job was not in such a state."""
        queued_capped = and_(ProcessingJob.status == "queued", ProcessingJob.retry_count >= max_retries)
        running_capped = and_(
            ProcessingJob.status == "running",
            ProcessingJob.lease_expires_at < func.now(),
            ProcessingJob.retry_count + 1 >= max_retries,
        )
        was_running = ProcessingJob.status == "running"
        stmt = (
            update(ProcessingJob)
            .where(ProcessingJob.id == job_id, or_(queued_capped, running_capped))
            .values(
                status="failed",
                error_code=case((was_running, "worker_lost"), else_="retries_exhausted"),
                retry_count=ProcessingJob.retry_count + case((was_running, 1), else_=0),
                finished_at=func.now(),
                **_CLEAR_LEASE,
            )
            .returning(ProcessingJob.error_code)
        )
        return (await self._session.execute(stmt)).scalar_one_or_none()

    # --- recovery (no Celery Beat: called at worker startup, on a re-submit, or from the CLI) ---------

    async def recover(
        self,
        *,
        dispatch_grace: timedelta,
        requeue_grace: timedelta,
        max_retries: int,
        limit: int = 100,
        job_id: uuid.UUID | None = None,
    ) -> RecoveryResult:
        """Find jobs a worker will never pick up on its own, and make them dispatchable again:

          A  queued, publish never confirmed (dispatched_at NULL), next_attempt_at older than dispatch_grace
             (e.g. the API process died between COMMIT and publish)
          B  queued, published, but not picked up requeue_grace after next_attempt_at (message lost)
          C  running with an EXPIRED lease (the execution died)
          D  queued at the retry cap

        A/B -> dispatched_at NULL, next_attempt_at now(); C -> queued (retry_count + 1, lease
        cleared); C or D at the cap -> failed (worker_lost / retries_exhausted). Returned
        to_dispatch ids must be published after COMMIT, then mark_dispatched().

        Rows are locked with FOR UPDATE SKIP LOCKED, so concurrent recoverers and a claim in flight
        never block each other or double-process a row in this transaction; a second recoverer
        after COMMIT skips the job for dispatch_grace (next_attempt_at was reset). A duplicate
        publish is harmless anyway: the claim rules make extra deliveries no-ops. It never creates
        jobs and never reads papers, chunks or embeddings."""
        if limit < 1:
            raise ValueError("limit must be at least 1")
        queued = ProcessingJob.status == "queued"
        undispatched = and_(
            queued, ProcessingJob.dispatched_at.is_(None), ProcessingJob.next_attempt_at < func.now() - dispatch_grace
        )
        lost = and_(
            queued, ProcessingJob.dispatched_at.is_not(None), ProcessingJob.next_attempt_at < func.now() - requeue_grace
        )
        expired = and_(ProcessingJob.status == "running", ProcessingJob.lease_expires_at < func.now())
        capped_queued = and_(queued, ProcessingJob.retry_count >= max_retries)
        locked = select(ProcessingJob.id).where(or_(undispatched, lost, expired, capped_queued))
        if job_id is not None:
            locked = locked.where(ProcessingJob.id == job_id)
        locked = locked.order_by(ProcessingJob.next_attempt_at).limit(limit).with_for_update(skip_locked=True)
        ids = list((await self._session.execute(locked)).scalars().all())
        if not ids:
            return RecoveryResult(to_dispatch=[], failed=[])
        in_batch = ProcessingJob.id.in_(ids)

        failed: list[tuple[uuid.UUID, str]] = []
        failed_stmt = (
            update(ProcessingJob)
            .where(
                in_batch,
                or_(capped_queued, and_(expired, ProcessingJob.retry_count + 1 >= max_retries)),
            )
            .values(
                status="failed",
                error_code=case((ProcessingJob.status == "running", "worker_lost"), else_="retries_exhausted"),
                retry_count=ProcessingJob.retry_count + case((ProcessingJob.status == "running", 1), else_=0),
                finished_at=func.now(),
                **_CLEAR_LEASE,
            )
            .returning(ProcessingJob.id, ProcessingJob.error_code)
        )
        failed.extend((row.id, row.error_code) for row in (await self._session.execute(failed_stmt)).all())

        requeue_expired = (
            update(ProcessingJob)
            .where(in_batch, expired)  # the capped ones are already failed above
            .values(
                status="queued",
                retry_count=ProcessingJob.retry_count + 1,
                last_error_code="worker_lost",
                dispatched_at=None,
                next_attempt_at=func.now(),
                **_CLEAR_LEASE,
            )
            .returning(ProcessingJob.id)
        )
        to_dispatch = list((await self._session.execute(requeue_expired)).scalars().all())

        redispatch = (
            update(ProcessingJob)
            .where(in_batch, or_(undispatched, lost), ProcessingJob.retry_count < max_retries)
            .values(dispatched_at=None, next_attempt_at=func.now())
            .returning(ProcessingJob.id)
        )
        to_dispatch.extend((await self._session.execute(redispatch)).scalars().all())
        return RecoveryResult(to_dispatch=sorted(set(to_dispatch)), failed=failed)
