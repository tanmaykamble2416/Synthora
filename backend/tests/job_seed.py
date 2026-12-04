"""Day 10: shared helpers for background-job tests (test database and tmp storage only).

Builds owners, papers (optionally with a real stored PDF), chunks, a JobRunner wired to fakes
(FakeDispatcher, FakeEmbeddingProvider; GROBID off), and a session factory that can be told to fail.
"""

import hashlib
import random
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from sqlalchemy import func, select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.models import Paper, PaperChunk, ProcessingJob, User, Workspace
from app.repositories.job_repository import JobRepository, Lease
from app.services.embedding_provider import BGE_SMALL_EN_V1_5, EmbeddingProvider, EmbeddingProviderHolder
from app.services.embedding_service import EmbeddingService
from app.services.extraction_service import ExtractionService
from app.services.job_runner import JobRunner
from app.services.storage_service import StorageService
from tests.fake_dispatcher import FakeDispatcher
from tests.fake_embeddings import FakeEmbeddingProvider
from tests.pdf_factory import build_pdf, paragraph

Factory = async_sessionmaker[AsyncSession]
PDF = build_pdf([paragraph(f"Page{i}", 120) for i in range(1, 4)])
EMBEDDING_LOCK_SQL = "SELECT pg_advisory_lock(hashtextextended('synthora:embedding-run:' || CAST(:p AS text), 0))"
EMBEDDING_UNLOCK_SQL = "SELECT pg_advisory_unlock(hashtextextended('synthora:embedding-run:' || CAST(:p AS text), 0))"


def job_settings(base: Settings, test_db_name: str, storage_root: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "postgres_db": test_db_name,
        "paper_storage_dir": storage_root,
        "grobid_enabled": False,
        "jobs_enabled": True,
        "embedding_job_batches_per_slice": 1,
    }
    values.update(overrides)
    settings = base.model_copy(update=values)
    assert settings.postgres_db.endswith("_test")
    return settings


def fake_holder(provider: EmbeddingProvider | None = None, *, error: Exception | None = None,
                model_dir: Path = Path("unused")) -> EmbeddingProviderHolder:
    def loader() -> EmbeddingProvider:
        if error is not None:
            raise error
        return provider or FakeEmbeddingProvider()

    return EmbeddingProviderHolder(loader, spec=BGE_SMALL_EN_V1_5, model_dir=model_dir)


async def sql(factory: Factory, statement: str, **params: Any) -> list[Any]:
    async with factory() as session:
        assert (await session.execute(text("SELECT current_database()"))).scalar_one().endswith("_test")
        result = await session.execute(text(statement), params)
        rows = list(result.all()) if result.returns_rows else []
        await session.commit()
        return rows


async def make_owner(factory: Factory, email: str) -> tuple[uuid.UUID, uuid.UUID]:
    async with factory() as session:
        user = User(email=email.lower(), hashed_password="x")
        session.add(user)
        await session.flush()
        workspace = Workspace(owner_id=user.id, name="WS")
        session.add(workspace)
        await session.commit()
        return user.id, workspace.id


async def make_paper(
    factory: Factory, workspace_id: uuid.UUID, *, storage: StorageService | None = None, pdf: bytes | None = None,
    status: str = "uploaded",
) -> Paper:
    """A paper row; with storage + pdf, the PDF is really stored under a server-generated key."""
    key = StorageService.new_key()
    data = pdf if pdf is not None else uuid.uuid4().bytes
    if storage is not None:
        path = storage.resolve(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    async with factory() as session:
        paper = Paper(workspace_id=workspace_id, original_filename="p.pdf", storage_key=key,
                      sha256=hashlib.sha256(data + uuid.uuid4().bytes).hexdigest(), file_size_bytes=len(data),
                      status=status)
        if status == "processed":
            paper.processed_at = func.now()
        session.add(paper)
        await session.commit()
        await session.refresh(paper)
        return paper


async def make_chunks(factory: Factory, paper: Paper, count: int) -> list[uuid.UUID]:
    async with factory() as session:
        chunks = [
            PaperChunk(paper_id=paper.id, workspace_id=paper.workspace_id, chunk_index=i,
                       text=f"chunk {i} about retrieval augmented generation and embeddings",
                       token_count=8, token_count_method="word_proxy", content_type="text", page_start=1, page_end=1)
            for i in range(count)
        ]
        session.add_all(chunks)
        await session.commit()
        return [c.id for c in chunks]


async def submit_job(factory: Factory, owner: uuid.UUID, paper_id: uuid.UUID, kind: str, settings: Settings) -> ProcessingJob:
    from datetime import timedelta

    async with factory() as session:
        outcome = await JobRepository(session).submit(
            paper_id=paper_id, owner_id=owner, kind=kind,
            extraction_stale_after=timedelta(minutes=settings.extraction_stale_minutes),
        )
        await session.commit()
    assert outcome.status == "created", outcome
    return outcome.job


async def load_job(factory: Factory, job_id: uuid.UUID) -> ProcessingJob | None:
    async with factory() as session:
        return (await session.execute(select(ProcessingJob).where(ProcessingJob.id == job_id))).scalar_one_or_none()


async def claim_directly(factory: Factory, job_id: uuid.UUID, task_id: str, settings: Settings) -> Lease | None:
    async with factory() as session:
        lease = await JobRepository(session).claim(
            job_id, task_id=task_id, lease_seconds=settings.job_lease_seconds, max_retries=settings.job_max_retries
        )
        await session.commit()
        return lease


async def expire_lease(factory: Factory, job_id: uuid.UUID) -> None:
    await sql(factory, "UPDATE processing_jobs SET lease_expires_at = now() - interval '1 second' WHERE id = :j", j=job_id)


class FlakyFactory:
    """Wraps a session factory. Sessions are numbered in creation order; a session whose number is in
    `fail_on` raises a connection-level OperationalError on every execute (the database 'is down' for
    that step). Exposes .kw like async_sessionmaker (EmbeddingService reads kw['bind'])."""

    def __init__(self, real: Factory, fail_on: set[int]) -> None:
        self._real = real
        self._fail_on = set(fail_on)
        self.count = 0

    @property
    def kw(self) -> dict[str, Any]:
        return self._real.kw

    def __call__(self) -> AsyncSession:
        number = self.count
        self.count += 1
        session = self._real()
        if number in self._fail_on:
            async def broken(*_: Any, **__: Any) -> Any:
                raise OperationalError("SELECT 1", {}, ConnectionRefusedError("database unavailable (test)"))

            session.execute = broken  # type: ignore[method-assign]
        return session


def make_runner(
    factory: Any,
    settings: Settings,
    *,
    storage: StorageService,
    dispatcher: FakeDispatcher | None = None,
    holder: EmbeddingProviderHolder | None = None,
    embedding_service: Any = None,
    extraction_service: Callable[[AsyncSession], Any] | None = None,
    heartbeat_seconds: float | None = None,
    embedding_factory: Factory | None = None,
    batch_size: int = 2,
) -> JobRunner:
    """embedding_factory: the factory EmbeddingService uses (defaults to `factory`)."""
    if embedding_service is None:
        embedding_service = EmbeddingService(embedding_factory or factory, holder or fake_holder(),
                                             batch_size=batch_size, max_attempts=3)
    if extraction_service is None:
        def extraction_service(session: AsyncSession) -> ExtractionService:
            return ExtractionService(session, storage, settings, grobid=None)
    return JobRunner(
        factory, settings, dispatcher or FakeDispatcher(),
        extraction_service=extraction_service, embedding_service=embedding_service,
        rng=random.Random(0), heartbeat_seconds=heartbeat_seconds,
    )
