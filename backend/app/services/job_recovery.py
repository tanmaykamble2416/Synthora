"""Job recovery without Celery Beat (Day 10, Phase D).

Finds jobs no worker would pick up on its own and re-dispatches them (or marks them failed at the
retry cap): see JobRepository.recover for the four cases. Triggers in Day 10:

  * worker startup (Phase E, Celery's worker_ready signal)   global scan, bounded by `limit`
  * a re-submit of the same kind (JobService.submit)          scoped to that one job
  * the operator CLI (Phase E, python -m app.worker.recover_jobs [--dry-run])

It only re-dispatches jobs a user explicitly submitted: it never creates a job and never reads
papers, chunks or embeddings. The candidate selection and state changes are ONE short transaction;
publishing happens only after its COMMIT, each job confirmed in its own short transaction.
"""

import logging
import uuid
from dataclasses import dataclass, field
from datetime import timedelta

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.models.processing_job import ProcessingJob
from app.repositories.job_repository import JobRepository
from app.services.job_dispatch import JobDispatcher, dispatch_and_confirm

logger = logging.getLogger(__name__)

DEFAULT_RECOVERY_LIMIT = 100


@dataclass(frozen=True, slots=True)
class RecoveryReport:
    dry_run: bool
    # Jobs made dispatchable again (in a dry run: those that WOULD be).
    candidates: list[uuid.UUID] = field(default_factory=list)
    dispatched: list[uuid.UUID] = field(default_factory=list)
    # Publish failed: still queued with dispatched_at NULL, picked up by the next recovery.
    not_dispatched: list[uuid.UUID] = field(default_factory=list)
    # (job id, error_code) marked failed at the retry cap (in a dry run: would be).
    failed: list[tuple[uuid.UUID, str]] = field(default_factory=list)


async def recover_jobs(
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    dispatcher: JobDispatcher,
    *,
    job_id: uuid.UUID | None = None,
    limit: int = DEFAULT_RECOVERY_LIMIT,
    dry_run: bool = False,
) -> RecoveryReport:
    async with session_factory() as session:
        repository = JobRepository(session)
        result = await repository.recover(
            dispatch_grace=timedelta(seconds=settings.job_dispatch_grace_seconds),
            requeue_grace=timedelta(minutes=settings.job_requeue_grace_minutes),
            max_retries=settings.job_max_retries,
            limit=limit,
            job_id=job_id,
        )
        kinds: dict[uuid.UUID, str] = {}
        if result.to_dispatch:
            rows = await session.execute(
                select(ProcessingJob.id, ProcessingJob.kind).where(ProcessingJob.id.in_(result.to_dispatch))
            )
            kinds = {row.id: row.kind for row in rows}
        if dry_run:
            await session.rollback()  # nothing changes in a dry run
            return RecoveryReport(dry_run=True, candidates=list(result.to_dispatch), failed=list(result.failed))
        await session.commit()

    dispatched: list[uuid.UUID] = []
    not_dispatched: list[uuid.UUID] = []
    for recovered_id in result.to_dispatch:
        if await dispatch_and_confirm(session_factory, dispatcher, kinds[recovered_id], recovered_id):
            dispatched.append(recovered_id)
        else:
            not_dispatched.append(recovered_id)
    if result.to_dispatch or result.failed:
        logger.info(
            "Job recovery: %d re-dispatched, %d not dispatched (broker unavailable), %d failed at the retry cap",
            len(dispatched), len(not_dispatched), len(result.failed),
        )
    return RecoveryReport(
        dry_run=False,
        candidates=list(result.to_dispatch),
        dispatched=dispatched,
        not_dispatched=not_dispatched,
        failed=list(result.failed),
    )
