"""Worker process runtime (Day 10, Phase E): what one task delivery and one recovery need.

Per worker PROCESS (created lazily, on first use, never before a fork):
  * the embedding model holder: EmbeddingProviderHolder.from_settings, exactly like the API's
    lifespan. Created, NOT loaded: the model loads (and is checksum-verified) on the first embedding
    batch, once per process, and stays loaded; extraction tasks never load it.

Per task DELIVERY (inside one asyncio.run):
  * a fresh database engine + session factory, disposed when the delivery ends. asyncpg connections
    are bound to an event loop, so they are never shared across deliveries.
  * the existing services, built exactly as the API builds them (StorageService, the GROBID client
    from the settings, EmbeddingService.from_settings), wrapped by JobRunner.

Worker startup (Celery's worker_ready signal): ONE bounded recovery scan (JobRepository.recover via
job_recovery.recover_jobs), only when JOBS_ENABLED=true. It re-dispatches jobs users submitted; it
never creates jobs, never scans papers or chunks, and never processes anything itself. A failure is
logged and the worker keeps running. There is no Celery Beat: this is the only automatic trigger.

Nothing here connects to Redis or the database at import time.
"""

import asyncio
import logging
import threading
import uuid
from collections.abc import Callable
from typing import Any

from celery.signals import worker_ready
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api.deps import get_grobid_client, get_storage
from app.core.config import Settings, get_settings
from app.db.session import create_db_engine, create_session_factory
from app.services.embedding_provider import EmbeddingProviderHolder
from app.services.embedding_service import EmbeddingService
from app.services.extraction_service import ExtractionService
from app.services.job_dispatch import JobDispatcher
from app.services.job_recovery import RecoveryReport, recover_jobs
from app.services.job_runner import JobRunner, RunOutcome

logger = logging.getLogger(__name__)

# Upper bound of one automatic (worker startup) recovery scan; the CLI can choose its own (<= 1000).
STARTUP_RECOVERY_LIMIT = 100

_holder: EmbeddingProviderHolder | None = None
_holder_lock = threading.Lock()


def embedding_holder(settings: Settings) -> EmbeddingProviderHolder:
    """The process-wide holder (created once, lazily; the model itself loads on first use)."""
    global _holder
    if _holder is None:
        with _holder_lock:
            if _holder is None:
                _holder = EmbeddingProviderHolder.from_settings(
                    settings.embedding_model_path,
                    num_threads=settings.embedding_num_threads,
                    query_instruction=settings.embedding_query_instruction,
                )
    return _holder


def job_dispatcher() -> JobDispatcher:
    """Publishes continuation and recovery messages. Imported lazily: building it never connects."""
    from app.worker.celery_app import get_celery_app
    from app.worker.dispatcher import CeleryJobDispatcher

    return CeleryJobDispatcher(get_celery_app())


def extraction_service_factory(settings: Settings) -> Callable[[AsyncSession], ExtractionService]:
    storage = get_storage(settings)
    grobid = get_grobid_client(settings)  # None when GROBID_ENABLED=false (page fallback)

    def build(session: AsyncSession) -> ExtractionService:
        return ExtractionService(session, storage, settings, grobid)

    return build


def build_runner(session_factory: async_sessionmaker[AsyncSession], settings: Settings) -> JobRunner:
    return JobRunner(
        session_factory,
        settings,
        job_dispatcher(),
        extraction_service=extraction_service_factory(settings),
        embedding_service=EmbeddingService.from_settings(settings, session_factory, embedding_holder(settings)),
    )


async def execute_job(job_id: uuid.UUID, *, task_id: str, attempt: int) -> RunOutcome:
    settings = get_settings()
    engine = create_db_engine(settings)
    try:
        return await build_runner(create_session_factory(engine), settings).run(job_id, task_id=task_id, attempt=attempt)
    finally:
        await engine.dispose()


def run_job(job_id: uuid.UUID, *, task_id: str, attempt: int) -> RunOutcome:
    """One delivery, from a (synchronous) Celery task."""
    return asyncio.run(execute_job(job_id, task_id=task_id, attempt=attempt))


async def execute_recovery(
    *, job_id: uuid.UUID | None = None, limit: int = STARTUP_RECOVERY_LIMIT, dry_run: bool = False,
    dispatcher: JobDispatcher | None = None,
) -> RecoveryReport:
    settings = get_settings()
    engine = create_db_engine(settings)
    try:
        return await recover_jobs(
            create_session_factory(engine), settings, dispatcher or job_dispatcher(),
            job_id=job_id, limit=limit, dry_run=dry_run,
        )
    finally:
        await engine.dispose()


def run_recovery(**kwargs: Any) -> RecoveryReport:
    return asyncio.run(execute_recovery(**kwargs))


def on_worker_ready(**_: Any) -> None:
    """Worker startup: one bounded recovery scan. Never raises (the worker must start regardless)."""
    if not get_settings().jobs_enabled:
        logger.warning("JOBS_ENABLED=false: the worker will acknowledge job messages without running them; "
                       "startup recovery skipped")
        return
    try:
        report = run_recovery(limit=STARTUP_RECOVERY_LIMIT)
    except Exception as exc:  # noqa: BLE001 - logged; recovery can be repeated with the CLI
        logger.error("Startup job recovery failed (%s); run `python -m app.worker.recover_jobs` later",
                     type(exc).__name__)
        return
    logger.info("Startup job recovery: %d re-dispatched, %d not dispatched, %d failed at the retry cap",
                len(report.dispatched), len(report.not_dispatched), len(report.failed))


worker_ready.connect(on_worker_ready, weak=False)
