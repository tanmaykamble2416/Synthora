"""Day 10, Phase G: REAL Celery messages through the local Redis (opt-in: RUN_REDIS_TESTS=1).

    $env:RUN_DB_TESTS="1"; $env:RUN_REDIS_TESTS="1"; python -m pytest tests/integration/test_celery_redis_live.py -v

What is real here: the Celery app and its configuration, CeleryJobDispatcher publishing to Redis, an
in-process Celery worker (solo pool, consuming the extraction and embedding queues), the task shell,
the worker runtime, JobRunner and the existing services, on the guarded TEST database.

Isolation and safety:
  * Redis DATABASE 15 of the local docker-compose Redis only (never database 0); the test refuses to
    run unless database 15 is empty, and empties it again afterwards (only test-created keys exist).
  * TEST_POSTGRES_DB only, a tmp storage root, GROBID off, and the deterministic FakeEmbeddingProvider
    instead of the real model. Only the two approved job kinds are used.
"""

import asyncio
import os
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any, TypeVar

import pytest
import redis
from celery.contrib.testing.worker import start_worker
from celery.signals import task_postrun, task_prerun
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.config import Settings, get_settings
from app.services.storage_service import StorageService
from app.worker import celery_app as celery_module
from app.worker import runtime
from app.worker.celery_app import EMBEDDING_QUEUE, EMBEDDING_TASK, EXTRACTION_QUEUE, EXTRACTION_TASK
from app.worker.dispatcher import CeleryJobDispatcher
from tests.conftest import TEST_JWT_SECRET
from tests.fake_embeddings import FakeEmbeddingProvider
from tests.job_seed import PDF, Factory, fake_holder, load_job, make_chunks, make_owner, make_paper, sql, submit_job

pytestmark = pytest.mark.skipif(os.getenv("RUN_REDIS_TESTS") != "1", reason="set RUN_REDIS_TESTS=1 to use the local Redis")

LIVE_BROKER = "redis://127.0.0.1:6379/15"
WAIT_SECONDS = 60
T = TypeVar("T")


class TaskLog:
    """Celery task_prerun / task_postrun events seen by the in-process worker (evidence of consumption)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.started: list[tuple[str, str, list]] = []
        self.finished: list[tuple[str, str, Any]] = []

    def on_prerun(self, sender=None, task_id=None, args=None, **_: Any) -> None:
        with self.lock:
            self.started.append((sender.name, task_id, list(args or [])))

    def on_postrun(self, sender=None, task_id=None, retval=None, **_: Any) -> None:
        with self.lock:
            self.finished.append((sender.name, task_id, retval))

    def wait_finished(self, task_id: str) -> Any:
        deadline = time.monotonic() + WAIT_SECONDS
        while time.monotonic() < deadline:
            with self.lock:
                for name, finished_id, retval in self.finished:
                    if finished_id == task_id:
                        return retval
            time.sleep(0.1)
        raise AssertionError(f"task {task_id} was not consumed within {WAIT_SECONDS}s")


@pytest.fixture
def live_settings(monkeypatch: pytest.MonkeyPatch, test_db_name: str, storage_root: Path) -> Iterator[Settings]:
    client = redis.Redis.from_url(LIVE_BROKER, socket_connect_timeout=3)
    try:
        client.ping()
    except redis.RedisError as exc:
        pytest.skip(f"local Redis not reachable ({type(exc).__name__}): docker compose up -d redis")
    if client.dbsize() != 0:
        pytest.fail("Redis database 15 is not empty; refusing to use it for the live test")
    env = {
        "POSTGRES_DB": test_db_name,
        "JWT_SECRET_KEY": TEST_JWT_SECRET,
        "ENVIRONMENT": "test",
        "PAPER_STORAGE_DIR": str(storage_root),
        "GROBID_ENABLED": "false",
        "JOBS_ENABLED": "true",
        "EMBEDDING_MODEL_DIR": str(storage_root.parent / "no-embedding-model"),
        "CELERY_BROKER_URL": LIVE_BROKER,
        "EMBEDDING_BATCH_SIZE": "2",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    celery_module.get_celery_app.cache_clear()
    settings = get_settings()
    assert settings.postgres_db.endswith("_test") and settings.celery_broker_url.get_secret_value() == LIVE_BROKER
    monkeypatch.setattr(runtime, "_holder", fake_holder(FakeEmbeddingProvider()))
    try:
        yield settings
    finally:
        celery_module.get_celery_app.cache_clear()
        get_settings.cache_clear()
        client.flushdb()  # database 15 only; it was verified empty before the test
        client.close()


@pytest.fixture
def worker(live_settings: Settings) -> Iterator[tuple[Any, TaskLog]]:
    app = celery_module.get_celery_app()
    log = TaskLog()
    task_prerun.connect(log.on_prerun, weak=False)
    task_postrun.connect(log.on_postrun, weak=False)
    try:
        with start_worker(app, pool="solo", perform_ping_check=False, queues=[EXTRACTION_QUEUE, EMBEDDING_QUEUE],
                          loglevel="WARNING", shutdown_timeout=30):
            yield app, log
    finally:
        task_prerun.disconnect(log.on_prerun)
        task_postrun.disconnect(log.on_postrun)


def db(url: URL, work: Callable[[Factory], Awaitable[T]]) -> T:
    async def run() -> T:
        engine = create_async_engine(url, poolclass=NullPool)
        try:
            return await work(async_sessionmaker(engine, expire_on_commit=False))
        finally:
            await engine.dispose()

    return asyncio.run(run())


def wait_for_status(url: URL, job_id: uuid.UUID, statuses: set[str]):
    deadline = time.monotonic() + WAIT_SECONDS
    while time.monotonic() < deadline:
        job = db(url, lambda f: load_job(f, job_id))
        if job.status in statuses:
            return job
        time.sleep(0.2)
    raise AssertionError(f"job {job_id} did not reach {statuses}")


def test_an_extraction_job_is_published_consumed_and_recorded_in_postgresql(worker, live_settings, test_db_url) -> None:
    app, log = worker

    async def seed(f: Factory):
        owner, workspace = await make_owner(f, "live-redis@example.com")
        live_settings.paper_storage_root.mkdir(parents=True, exist_ok=True)
        paper = await make_paper(f, workspace, storage=StorageService(live_settings.paper_storage_root), pdf=PDF)
        return paper, await submit_job(f, owner, paper.id, "extraction", live_settings)

    paper, job = db(test_db_url, seed)
    CeleryJobDispatcher(app).dispatch("extraction", job.id)  # a real LPUSH into Redis database 15
    done = wait_for_status(test_db_url, job.id, {"succeeded", "failed"})
    assert (done.status, done.error_code, done.lease_id) == ("succeeded", None, None)
    assert done.result["status"] == "processed" and done.result["chunk_count"] > 0

    (started,) = [s for s in log.started if s[0] == EXTRACTION_TASK]
    assert started[2] == [str(job.id)]  # the message carried only the job id
    assert log.wait_finished(started[1])["job_status"] == "succeeded"
    rows = db(test_db_url, lambda f: sql(f, "SELECT status, page_count, processed_at FROM papers WHERE id = :p", p=paper.id))
    assert rows[0][:2] == ("processed", 3)
    chunks = db(test_db_url, lambda f: sql(f, "SELECT count(*) FROM paper_chunks WHERE paper_id = :p", p=paper.id))
    assert chunks[0][0] == done.result["chunk_count"]

    # A duplicate message for the finished job is consumed and acknowledged without running again.
    CeleryJobDispatcher(app).dispatch("extraction", job.id)
    deadline = time.monotonic() + WAIT_SECONDS
    while len([s for s in log.started if s[0] == EXTRACTION_TASK]) < 2 and time.monotonic() < deadline:
        time.sleep(0.1)
    duplicate = [s for s in log.started if s[0] == EXTRACTION_TASK][1]
    assert log.wait_finished(duplicate[1]) == {"action": "ack", "reason": "terminal", "job_status": None, "error_code": None}
    again = db(test_db_url, lambda f: sql(f, "SELECT processed_at FROM papers WHERE id = :p", p=paper.id))
    assert again[0][0] == rows[0][2]  # not re-extracted


def test_embedding_slices_continue_through_redis_until_done(worker, live_settings, test_db_url) -> None:
    app, log = worker

    async def seed(f: Factory):
        owner, workspace = await make_owner(f, "live-slices@example.com")
        paper = await make_paper(f, workspace, status="processed")
        chunk_ids = await make_chunks(f, paper, 3)
        return paper, chunk_ids, await submit_job(f, owner, paper.id, "embedding", live_settings)

    paper, chunk_ids, job = db(test_db_url, seed)
    CeleryJobDispatcher(app).dispatch("embedding", job.id)
    done = wait_for_status(test_db_url, job.id, {"succeeded", "failed"})
    assert (done.status, done.slices_completed, done.result["embedded"]) == ("succeeded", 2, 3)
    # Slice 1 was published by the test, slice 2 by the WORKER itself through Redis (a new task id).
    started = [s for s in log.started if s[0] == EMBEDDING_TASK]
    assert len(started) == 2 and len({s[1] for s in started}) == 2
    assert all(s[2] == [str(job.id)] for s in started)
    rows = db(test_db_url, lambda f: sql(
        f, "SELECT e.chunk_id, e.status, e.attempts FROM paper_chunk_embeddings e JOIN paper_chunks c ON c.id = e.chunk_id "
           "WHERE c.paper_id = :p ORDER BY c.chunk_index", p=paper.id))
    assert [r[0] for r in rows] == chunk_ids and {(r[1], r[2]) for r in rows} == {("embedded", 1)}
