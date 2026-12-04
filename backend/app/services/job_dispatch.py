"""How job messages reach the broker (Day 10), as seen by the service layer.

The service layer never imports Celery: it talks to a JobDispatcher. The Celery implementation
lives in app/worker/dispatcher.py (Phase E); tests use tests/fake_dispatcher.py.

Every job message is sent the same way:

  1. the job is already COMMITTED as queued with dispatched_at NULL (by the caller);
  2. publish() (in a worker thread: publishing blocks), with no database transaction open;
  3. a new short transaction confirms it: dispatched_at = now() (confirm_dispatched).

What a FAILED publish (step 2) does depends on the caller:

  * Initial API submission (JobService._dispatch_new, using publish() and confirm_dispatched()
    directly): a client is waiting, so the failure is reported. The job is marked failed /
    dispatch_failed (only while still queued and unconfirmed), which frees the paper, and the API
    answers 503. Only if that marking cannot be written (database down) does the job stay queued
    and unconfirmed for recovery. A failed CONFIRMATION (step 3) after a successful publish is
    never an error there: the job will run, and is reported with dispatched=false.
  * dispatch_and_confirm() callers (the next embedding slice in JobRunner, re-dispatch in
    job_recovery): no client is waiting, so the job is NEVER marked failed. It stays queued with
    dispatched_at NULL, and the next job recovery re-dispatches it.

A crash between 1 and 2 leaves the job queued with dispatched_at NULL on every path, which job
recovery re-dispatches. A crash between 2 and 3 can at worst cause a second message: the job
lease makes the duplicate delivery a no-op.
"""

import asyncio
import logging
import uuid
from typing import Protocol

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.repositories.job_repository import JobRepository

logger = logging.getLogger(__name__)


class DispatchError(Exception):
    """The message could not be handed to the broker. Carries no broker URL or driver text."""


class JobDispatcher(Protocol):
    def dispatch(self, kind: str, job_id: uuid.UUID) -> None:
        """Publish one message carrying ONLY the job id. Blocking; raises DispatchError."""
        ...


async def publish(dispatcher: JobDispatcher, kind: str, job_id: uuid.UUID) -> bool:
    """Publish outside the event loop. False (logged, class name only) when the broker refused."""
    try:
        await asyncio.to_thread(dispatcher.dispatch, kind, job_id)
    except DispatchError as exc:
        logger.warning("Could not publish %s job %s (%s)", kind, job_id, type(exc).__name__)
        return False
    return True


async def confirm_dispatched(session_factory: async_sessionmaker[AsyncSession], job_id: uuid.UUID) -> bool:
    """Step 3. A failure here is harmless (recovery may publish a duplicate), so it is only logged."""
    try:
        async with session_factory() as session:
            confirmed = await JobRepository(session).mark_dispatched(job_id)
            await session.commit()
            return confirmed
    except SQLAlchemyError as exc:
        logger.warning("Could not confirm the dispatch of job %s (%s)", job_id, type(exc).__name__)
        return False


async def dispatch_and_confirm(
    session_factory: async_sessionmaker[AsyncSession], dispatcher: JobDispatcher, kind: str, job_id: uuid.UUID
) -> bool:
    """Steps 2-3 for a job already committed as queued with dispatched_at NULL. True = published.
    On a failed publish the job is left untouched (queued, unconfirmed) for job recovery; it is
    never marked failed here. Not used for the initial API submission (see the module docstring)."""
    if not await publish(dispatcher, kind, job_id):
        return False
    await confirm_dispatched(session_factory, job_id)
    return True
