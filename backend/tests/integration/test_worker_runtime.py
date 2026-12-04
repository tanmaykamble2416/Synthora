"""Day 10, Phase E: the worker runtime, task shell and recovery CLI on the real test database.

Each delivery goes through the production path: tasks.execute_delivery -> runtime.run_job ->
asyncio.run -> a fresh engine -> JobRunner -> the existing services -> engine disposed.

Isolation: the settings point at TEST_POSTGRES_DB and a tmp storage root; CELERY_BROKER_URL points at
a CLOSED port (127.0.0.1:1), so even an accidental real publish could never reach Redis; the
dispatcher is replaced by FakeDispatcher and the embedding model by FakeEmbeddingProvider. No worker
process is started.
"""

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, TypeVar

import pytest
from celery.exceptions import Retry
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.config import Settings, get_settings
from app.services.storage_service import StorageService
from app.worker import recover_jobs as cli
from app.worker import runtime
from app.worker.tasks import execute_delivery
from tests.conftest import TEST_JWT_SECRET
from tests.fake_dispatcher import FakeDispatcher
from tests.fake_embeddings import FakeEmbeddingProvider
from tests.job_seed import (
    PDF,
    Factory,
    claim_directly,
    expire_lease,
    fake_holder,
    load_job,
    make_chunks,
    make_owner,
    make_paper,
    sql,
    submit_job,
)

T = TypeVar("T")


class FakeRequest:
    def __init__(self, task_id: str, retries: int) -> None:
        self.id, self.retries = task_id, retries


class FakeTask:
    """Stand-in for a bound Celery task: retry() raises Retry like Celery does."""

    def __init__(self, task_id: str, retries: int = 0) -> None:
        self.request = FakeRequest(task_id, retries)
        self.retries: list[dict] = []

    def retry(self, **kwargs: Any):
        self.retries.append(kwargs)
        raise Retry("retry", when=kwargs.get("countdown"))


@pytest.fixture
def worker_settings(monkeypatch: pytest.MonkeyPatch, test_db_name: str, storage_root: Path) -> Settings:
    env = {
        "POSTGRES_DB": test_db_name,
        "JWT_SECRET_KEY": TEST_JWT_SECRET,
        "ENVIRONMENT": "test",
        "PAPER_STORAGE_DIR": str(storage_root),
        "GROBID_ENABLED": "false",
        "JOBS_ENABLED": "true",
        "EMBEDDING_MODEL_DIR": str(storage_root.parent / "no-embedding-model"),
        "CELERY_BROKER_URL": "redis://127.0.0.1:1/0",  # closed port: nothing can reach the real Redis
        "EMBEDDING_BATCH_SIZE": "2",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    settings = get_settings()
    assert settings.postgres_db.endswith("_test") and settings.paper_storage_root == storage_root
    yield settings
    get_settings.cache_clear()


@pytest.fixture
def dispatcher(monkeypatch: pytest.MonkeyPatch) -> FakeDispatcher:
    fake = FakeDispatcher()
    monkeypatch.setattr(runtime, "job_dispatcher", lambda: fake)
    return fake


@pytest.fixture(autouse=True)
def fake_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime, "_holder", fake_holder(FakeEmbeddingProvider()))


def db(url: URL, work: Callable[[Factory], Awaitable[T]]) -> T:
    """Run test-side database work on its own loop and engine (the runtime uses asyncio.run too)."""

    async def run() -> T:
        engine = create_async_engine(url, poolclass=NullPool)
        try:
            return await work(async_sessionmaker(engine, expire_on_commit=False))
        finally:
            await engine.dispose()

    return asyncio.run(run())


def other_connections(url: URL) -> int:
    rows = db(url, lambda f: sql(f, "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() "
                                    "AND pid <> pg_backend_pid()"))
    return rows[0][0]


def extraction_job(url: URL, settings: Settings, email: str):
    async def work(f: Factory):
        owner, workspace = await make_owner(f, email)
        storage = StorageService(settings.paper_storage_root)
        settings.paper_storage_root.mkdir(parents=True, exist_ok=True)
        paper = await make_paper(f, workspace, storage=storage, pdf=PDF)
        return owner, paper, await submit_job(f, owner, paper.id, "extraction", settings)

    return db(url, work)


def job_row(url: URL, job_id: uuid.UUID):
    return db(url, lambda f: load_job(f, job_id))


# --- deliveries through the task shell and the runtime -----------------------------------------------------


def test_a_delivery_runs_the_job_and_leaves_no_connection_open(worker_settings, dispatcher, test_db_url) -> None:
    _, paper, job = extraction_job(test_db_url, worker_settings, "runtime@example.com")
    before = other_connections(test_db_url)
    result = execute_delivery(FakeTask("task-1"), "extraction", str(job.id))
    assert (result["action"], result["job_status"]) == ("done", "succeeded")
    assert other_connections(test_db_url) <= before  # the per-delivery engine was disposed
    assert job_row(test_db_url, job.id).status == "succeeded"
    assert db(test_db_url, lambda f: sql(f, "SELECT status FROM papers WHERE id = :p", p=paper.id)) == [("processed",)]
    assert dispatcher.sent == []  # extraction publishes nothing (no automatic embedding)


def test_a_duplicate_delivery_is_acknowledged_without_running_again(worker_settings, dispatcher, test_db_url) -> None:
    _, paper, job = extraction_job(test_db_url, worker_settings, "duplicate@example.com")
    assert execute_delivery(FakeTask("task-1"), "extraction", str(job.id))["action"] == "done"
    processed_at = db(test_db_url, lambda f: sql(f, "SELECT processed_at FROM papers WHERE id = :p", p=paper.id))
    for task_id in ("task-1", "task-duplicate"):  # the same message redelivered, and a second message
        assert execute_delivery(FakeTask(task_id), "extraction", str(job.id)) == {
            "action": "ack", "reason": "terminal", "job_status": None, "error_code": None}
    assert db(test_db_url, lambda f: sql(f, "SELECT processed_at FROM papers WHERE id = :p", p=paper.id)) == processed_at


def test_an_earlier_attempt_holding_the_lease_makes_the_message_retry(worker_settings, dispatcher, test_db_url) -> None:
    _, _, job = extraction_job(test_db_url, worker_settings, "ownlease@example.com")
    db(test_db_url, lambda f: claim_directly(f, job.id, "task-1", worker_settings))
    task = FakeTask("task-1", retries=1)
    with pytest.raises(Retry):
        execute_delivery(task, "extraction", str(job.id))
    (call,) = task.retries
    assert call["countdown"] > worker_settings.job_lease_seconds - 5  # waits for the lease, never acks
    other = FakeTask("task-other")
    assert execute_delivery(other, "extraction", str(job.id))["reason"] == "foreign_live_lease"
    assert job_row(test_db_url, job.id).lease_task_id == "task-1"


def test_worker_loss_is_recovered_at_worker_startup_and_redelivered(worker_settings, dispatcher, test_db_url) -> None:
    _, _, job = extraction_job(test_db_url, worker_settings, "workerloss@example.com")
    db(test_db_url, lambda f: claim_directly(f, job.id, "dead-worker", worker_settings))
    runtime.on_worker_ready()  # lease still live: nothing to recover
    assert dispatcher.sent == []
    db(test_db_url, lambda f: expire_lease(f, job.id))  # the worker died; its lease ran out
    runtime.on_worker_ready()
    assert dispatcher.sent == [("extraction", job.id)]
    recovered = job_row(test_db_url, job.id)
    assert (recovered.status, recovered.retry_count, recovered.last_error_code) == ("queued", 1, "worker_lost")
    assert recovered.dispatched_at is not None
    result = execute_delivery(FakeTask("task-new"), "extraction", str(job.id))
    assert (result["action"], result["job_status"]) == ("done", "succeeded")


def test_startup_recovery_leaves_papers_without_jobs_alone(worker_settings, dispatcher, test_db_url) -> None:
    async def seed(f: Factory) -> None:
        _, workspace = await make_owner(f, "idle@example.com")
        paper = await make_paper(f, workspace, status="processed")
        await make_chunks(f, paper, 5)  # pending chunks: never embedded unless a job is submitted

    db(test_db_url, seed)
    runtime.on_worker_ready()
    assert dispatcher.sent == []
    assert db(test_db_url, lambda f: sql(f, "SELECT count(*) FROM processing_jobs"))[0][0] == 0
    assert db(test_db_url, lambda f: sql(f, "SELECT count(*) FROM paper_chunk_embeddings"))[0][0] == 0


def test_an_embedding_job_runs_one_batch_per_slice_and_dispatches_the_next(worker_settings, dispatcher, test_db_url) -> None:
    async def seed(f: Factory):
        owner, workspace = await make_owner(f, "slices-rt@example.com")
        paper = await make_paper(f, workspace, status="processed")
        chunk_ids = await make_chunks(f, paper, 5)
        return paper, chunk_ids, await submit_job(f, owner, paper.id, "embedding", worker_settings)

    paper, chunk_ids, job = db(test_db_url, seed)
    actions = []
    for n in range(6):
        result = execute_delivery(FakeTask(f"slice-{n}"), "embedding", str(job.id))
        actions.append(result["action"])
        if result["action"] == "done":
            break
    assert actions == ["continued", "continued", "done"]  # 5 chunks, 2 per batch, one batch per slice
    assert dispatcher.sent == [("embedding", job.id), ("embedding", job.id)]
    rows = db(test_db_url, lambda f: sql(
        f, "SELECT e.chunk_id, e.status, e.attempts FROM paper_chunk_embeddings e JOIN paper_chunks c ON c.id = e.chunk_id "
           "WHERE c.paper_id = :p ORDER BY c.chunk_index", p=paper.id))
    assert [r[0] for r in rows] == chunk_ids and {(r[1], r[2]) for r in rows} == {("embedded", 1)}
    stored = job_row(test_db_url, job.id)
    assert (stored.status, stored.slices_completed) == ("succeeded", 3)


def test_a_stale_duplicate_slice_message_writes_no_duplicates(worker_settings, dispatcher, test_db_url) -> None:
    async def seed(f: Factory):
        owner, workspace = await make_owner(f, "redeliver-rt@example.com")
        paper = await make_paper(f, workspace, status="processed")
        await make_chunks(f, paper, 3)
        return paper, await submit_job(f, owner, paper.id, "embedding", worker_settings)

    paper, job = db(test_db_url, seed)
    assert execute_delivery(FakeTask("s1"), "embedding", str(job.id))["action"] == "continued"
    # A stale duplicate of the first message arrives while the job waits for its next slice: it simply
    # takes the queued job and embeds the NEXT pending batch (pending_batch never returns embedded rows).
    assert execute_delivery(FakeTask("s1-duplicate"), "embedding", str(job.id))["action"] == "done"
    assert execute_delivery(FakeTask("s2"), "embedding", str(job.id))["reason"] == "terminal"
    counts = db(test_db_url, lambda f: sql(
        f, "SELECT count(*), count(DISTINCT e.chunk_id), max(e.attempts) FROM paper_chunk_embeddings e "
           "JOIN paper_chunks c ON c.id = e.chunk_id WHERE c.paper_id = :p", p=paper.id))
    assert counts == [(3, 3, 1)]


# --- the recovery CLI ---------------------------------------------------------------------------------------


def _stall(url: URL, job_id: uuid.UUID) -> None:
    db(url, lambda f: sql(f, "UPDATE processing_jobs SET next_attempt_at = now() - interval '1 minute' WHERE id = :j",
                          j=job_id))


def test_cli_dry_run_reports_and_changes_nothing(worker_settings, test_db_url, capsys) -> None:
    _, _, job = extraction_job(test_db_url, worker_settings, "cli-dry@example.com")
    _stall(test_db_url, job.id)
    before = db(test_db_url, lambda f: sql(f, "SELECT p::text FROM processing_jobs p"))
    fake = FakeDispatcher()
    assert cli.main(["--dry-run"], dispatcher=fake) == 0
    out = capsys.readouterr().out
    assert "DRY RUN" in out and str(job.id) in out and "would re-dispatch" in out
    assert fake.sent == [] and db(test_db_url, lambda f: sql(f, "SELECT p::text FROM processing_jobs p")) == before


def test_cli_recovers_and_can_be_scoped_to_one_job(worker_settings, test_db_url, capsys) -> None:
    _, _, first = extraction_job(test_db_url, worker_settings, "cli-a@example.com")
    _, _, second = extraction_job(test_db_url, worker_settings, "cli-b@example.com")
    for job in (first, second):
        _stall(test_db_url, job.id)
    fake = FakeDispatcher()
    assert cli.main(["--job-id", str(second.id)], dispatcher=fake) == 0
    assert fake.sent == [("extraction", second.id)]
    assert cli.main(["--limit", "10"], dispatcher=fake) == 0
    assert fake.sent == [("extraction", second.id), ("extraction", first.id)]
    assert "re-dispatched" in capsys.readouterr().out


def test_cli_refuses_a_real_run_while_jobs_are_disabled(worker_settings, test_db_url, monkeypatch, capsys) -> None:
    _, _, job = extraction_job(test_db_url, worker_settings, "cli-off@example.com")
    _stall(test_db_url, job.id)
    monkeypatch.setenv("JOBS_ENABLED", "false")
    get_settings.cache_clear()
    fake = FakeDispatcher()
    assert cli.main([], dispatcher=fake) == 2
    assert "Refused" in capsys.readouterr().out and fake.sent == []
    assert cli.main(["--dry-run"], dispatcher=fake) == 0  # inspecting is allowed
    assert job_row(test_db_url, job.id).dispatched_at is None


def test_cli_reports_an_unavailable_broker_and_keeps_the_job_queued(worker_settings, test_db_url, capsys) -> None:
    _, _, job = extraction_job(test_db_url, worker_settings, "cli-broker@example.com")
    _stall(test_db_url, job.id)
    assert cli.main([], dispatcher=FakeDispatcher(fail=True)) == 1
    assert "NOT dispatched" in capsys.readouterr().out
    stored = job_row(test_db_url, job.id)
    assert (stored.status, stored.dispatched_at) == ("queued", None)


def test_cli_reports_a_database_failure_without_details(worker_settings, monkeypatch, capsys) -> None:
    def down(**_: Any):
        raise OSError("connection refused to secret-host:5433")

    monkeypatch.setattr(runtime, "run_recovery", down)
    assert cli.main([]) == 1
    out = capsys.readouterr().out
    assert "OSError" in out and "secret-host" not in out


def test_cli_rejects_invalid_arguments(worker_settings) -> None:
    for argv in (["--limit", "0"], ["--limit", "1001"], ["--job-id", "nope"]):
        with pytest.raises(SystemExit) as exc_info:
            cli.main(argv)
        assert exc_info.value.code == 2
