"""JobRunner on the real test database (Day 10, Phase D).

Every failure scenario of the approved retry/claim design, end to end through JobRunner.run():
failure before the claim, right after the claim (release works / release fails too), during
extraction (live claim, orphaned claim, superseded, unexpected, transient), during an embedding
batch, worker termination and redelivery, plus heartbeat renewal, lease loss and slicing.

Only TEST_POSTGRES_DB and a per-test tmp storage root are used. Extraction runs the real
ExtractionService on generated PDFs with GROBID off; embedding runs the real EmbeddingService with
the deterministic FakeEmbeddingProvider. No Celery, no Redis, no model, no network.
"""

import asyncio
import threading
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.engine import URL
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.config import Settings
from app.core.exceptions import ConflictError
from app.services.embedding_provider import EmbeddingModelUnavailable
from app.services.embedding_service import EmbeddingRunResult
from app.services.extraction_service import SUPERSEDED, ExtractionService
from app.services.job_recovery import recover_jobs
from app.services.job_runner import EMBEDDING_LOCK_RETRY_SECONDS, paper_busy_countdown
from app.services.storage_service import StorageService
from tests.fake_dispatcher import FakeDispatcher
from tests.fake_embeddings import FakeEmbeddingProvider
from tests.job_seed import (
    EMBEDDING_LOCK_SQL,
    EMBEDDING_UNLOCK_SQL,
    PDF,
    Factory,
    FlakyFactory,
    claim_directly,
    expire_lease,
    fake_holder,
    job_settings,
    load_job,
    make_chunks,
    make_owner,
    make_paper,
    make_runner,
    sql,
    submit_job,
)

# Session numbers used by the runner for an extraction delivery (heartbeat too slow to interleave).
CLAIM, CONTEXT, PAPER_READ, EXTRACTION, RECORD = 0, 1, 2, 3, 4


@pytest.fixture
async def factory(test_db_url: URL) -> AsyncIterator[Factory]:
    engine = create_async_engine(test_db_url, poolclass=NullPool)
    try:
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()


@pytest.fixture
def settings(base_settings: Settings, test_db_name: str, storage_root: Path) -> Settings:
    return job_settings(base_settings, test_db_name, storage_root)


@pytest.fixture
def storage(storage_root: Path) -> StorageService:
    storage_root.mkdir(parents=True, exist_ok=True)
    return StorageService(storage_root)


async def extraction_job(factory: Factory, settings: Settings, storage: StorageService, email: str,
                         pdf: bytes = PDF):
    owner, workspace = await make_owner(factory, email)
    paper = await make_paper(factory, workspace, storage=storage, pdf=pdf)
    job = await submit_job(factory, owner, paper.id, "extraction", settings)
    return owner, paper, job


async def embedding_job(factory: Factory, settings: Settings, email: str, chunks: int = 5):
    owner, workspace = await make_owner(factory, email)
    paper = await make_paper(factory, workspace, status="processed")
    chunk_ids = await make_chunks(factory, paper, chunks)
    job = await submit_job(factory, owner, paper.id, "embedding", settings)
    return owner, paper, job, chunk_ids


class CountingExtraction:
    """Wraps the real ExtractionService factory and counts extract() calls."""

    def __init__(self, storage: StorageService, settings: Settings) -> None:
        self.calls = 0
        self._storage, self._settings = storage, settings

    def __call__(self, session):
        service = ExtractionService(session, self._storage, self._settings, grobid=None)
        real = service.extract

        async def counted(owner_id, paper_id):
            self.calls += 1
            return await real(owner_id, paper_id)

        service.extract = counted
        return service


class RaisingExtraction:
    def __init__(self, exc: BaseException) -> None:
        self.exc = exc

    def __call__(self, session):
        outer = self

        class _Service:
            async def extract(self, owner_id, paper_id):
                raise outer.exc

        return _Service()


async def embedding_rows(factory: Factory, paper_id: uuid.UUID) -> list[tuple]:
    return await sql(
        factory,
        "SELECT e.chunk_id, e.status, e.attempts FROM paper_chunk_embeddings e JOIN paper_chunks c ON c.id = e.chunk_id "
        "WHERE c.paper_id = :p ORDER BY c.chunk_index", p=paper_id,
    )


# --- extraction: success and terminal outcomes ---------------------------------------------------------


async def test_extraction_job_succeeds_and_records_the_summary(factory, settings, storage) -> None:
    _, paper, job = await extraction_job(factory, settings, storage, "ok@example.com")
    outcome = await make_runner(factory, settings, storage=storage).run(job.id, task_id="t1")
    assert (outcome.action, outcome.job_status) == ("done", "succeeded")
    stored = await load_job(factory, job.id)
    assert (stored.status, stored.error_code, stored.lease_id, stored.retry_count) == ("succeeded", None, None, 0)
    assert stored.result["status"] == "processed" and stored.result["page_count"] == 3
    assert stored.finished_at is not None and stored.started_at is not None
    rows = await sql(factory, "SELECT status, page_count FROM papers WHERE id = :p", p=paper.id)
    assert rows == [("processed", 3)]
    assert (await sql(factory, "SELECT count(*) FROM paper_chunks WHERE paper_id = :p", p=paper.id))[0][0] > 0


async def test_a_handled_pdf_failure_is_terminal_and_never_retried(factory, settings, storage) -> None:
    _, paper, job = await extraction_job(factory, settings, storage, "bad@example.com", pdf=b"%PDF-1.4 not really a pdf")
    outcome = await make_runner(factory, settings, storage=storage).run(job.id, task_id="t1")
    assert (outcome.action, outcome.job_status, outcome.error_code) == ("done", "failed", "extraction_failed")
    stored = await load_job(factory, job.id)
    assert stored.result["failure_code"] == "pdf_corrupted" and stored.retry_count == 0
    assert (await sql(factory, "SELECT status FROM papers WHERE id = :p", p=paper.id)) == [("failed",)]


async def test_a_superseded_attempt_is_terminal(factory, settings, storage) -> None:
    _, _, job = await extraction_job(factory, settings, storage, "sup@example.com")
    runner = make_runner(factory, settings, storage=storage, extraction_service=RaisingExtraction(ConflictError(SUPERSEDED)))
    outcome = await runner.run(job.id, task_id="t1")
    assert (outcome.action, outcome.error_code) == ("done", "superseded")


async def test_an_unexpected_extraction_error_is_terminal(factory, settings, storage) -> None:
    _, _, job = await extraction_job(factory, settings, storage, "bug@example.com")
    runner = make_runner(factory, settings, storage=storage, extraction_service=RaisingExtraction(KeyError("bug")))
    outcome = await runner.run(job.id, task_id="t1")
    assert (outcome.action, outcome.error_code) == ("done", "internal_error")
    assert (await load_job(factory, job.id)).retry_count == 0


# --- issue 1 (a): failure BEFORE the claim ----------------------------------------------------------------


async def test_failure_before_the_claim_leaves_the_job_queued_and_retries(factory, settings, storage) -> None:
    _, _, job = await extraction_job(factory, settings, storage, "preclaim@example.com")
    flaky = FlakyFactory(factory, fail_on={CLAIM})
    outcome = await make_runner(flaky, settings, storage=storage, embedding_factory=factory).run(job.id, task_id="t1")
    assert (outcome.action, outcome.reason) == ("retry", "claim_failed") and outcome.countdown_seconds >= 30
    stored = await load_job(factory, job.id)
    assert (stored.status, stored.retry_count, stored.lease_id, stored.last_error_code) == ("queued", 0, None, None)
    # The retry (same task id) then simply works.
    again = await make_runner(factory, settings, storage=storage).run(job.id, task_id="t1", attempt=1)
    assert (again.action, again.job_status) == ("done", "succeeded")


# --- issue 1 (b): failure right AFTER the claim -----------------------------------------------------------


async def test_failure_after_the_claim_releases_the_lease_and_retries(factory, settings, storage) -> None:
    _, _, job = await extraction_job(factory, settings, storage, "postclaim@example.com")
    flaky = FlakyFactory(factory, fail_on={CONTEXT})
    outcome = await make_runner(flaky, settings, storage=storage, embedding_factory=factory).run(job.id, task_id="t1")
    assert (outcome.action, outcome.reason) == ("retry", "database_error")
    stored = await load_job(factory, job.id)
    assert (stored.status, stored.retry_count, stored.last_error_code, stored.lease_id) == ("queued", 1, "database_error", None)
    again = await make_runner(factory, settings, storage=storage).run(job.id, task_id="t1", attempt=1)
    assert (again.action, again.job_status) == ("done", "succeeded")
    assert (await load_job(factory, job.id)).retry_count == 1


async def test_when_the_release_fails_too_the_retry_waits_for_the_lease_then_takes_over(factory, settings, storage) -> None:
    _, _, job = await extraction_job(factory, settings, storage, "norelease@example.com")
    flaky = FlakyFactory(factory, fail_on={CONTEXT, CONTEXT + 1})  # context read AND the release fail
    outcome = await make_runner(flaky, settings, storage=storage, embedding_factory=factory).run(job.id, task_id="t1")
    assert (outcome.action, outcome.reason) == ("retry", "record_failed")
    assert outcome.countdown_seconds >= settings.job_lease_seconds  # never before our own lease expires
    stored = await load_job(factory, job.id)
    assert (stored.status, stored.lease_task_id) == ("running", "t1")  # stuck only until the lease expires

    # The retry arrives early: it must NOT acknowledge (that would leave the job running forever).
    early = await make_runner(factory, settings, storage=storage).run(job.id, task_id="t1", attempt=1)
    assert (early.action, early.reason) == ("retry", "own_live_lease") and early.countdown_seconds > 0
    await expire_lease(factory, job.id)
    late = await make_runner(factory, settings, storage=storage).run(job.id, task_id="t1", attempt=2)
    assert (late.action, late.job_status) == ("done", "succeeded")
    assert (await load_job(factory, job.id)).retry_count == 1  # the dead attempt was counted


# --- issue 1 (c): failure DURING extraction ---------------------------------------------------------------


async def test_a_transient_error_inside_extraction_releases_and_retries(factory, settings, storage) -> None:
    _, _, job = await extraction_job(factory, settings, storage, "t2error@example.com")
    error = OperationalError("UPDATE papers", {}, ConnectionResetError("lost"))
    outcome = await make_runner(factory, settings, storage=storage, extraction_service=RaisingExtraction(error)).run(
        job.id, task_id="t1")
    assert (outcome.action, outcome.reason) == ("retry", "database_error")
    stored = await load_job(factory, job.id)
    assert (stored.status, stored.retry_count, stored.last_error_code) == ("queued", 1, "database_error")


async def test_a_live_extraction_claim_defers_the_job_then_stale_recovery_completes_it(factory, settings, storage) -> None:
    _, paper, job = await extraction_job(factory, settings, storage, "orphan@example.com")
    # After submission, the paper got a live claim (a sync /extract, or our own attempt that died after T1).
    await sql(factory, "UPDATE papers SET status = 'processing', extraction_claim_id = gen_random_uuid(), "
                       "updated_at = now() WHERE id = :p", p=paper.id)
    outcome = await make_runner(factory, settings, storage=storage).run(job.id, task_id="t1")
    assert (outcome.action, outcome.reason) == ("retry", "paper_busy")
    assert outcome.countdown_seconds == paper_busy_countdown(settings)
    stored = await load_job(factory, job.id)
    assert (stored.status, stored.last_error_code, stored.retry_count) == ("queued", "paper_busy", 1)

    # The claim goes stale (nobody finished it): the retry takes the paper over via the existing stale path.
    await sql(factory, "UPDATE papers SET updated_at = now() - interval '16 minutes' WHERE id = :p", p=paper.id)
    again = await make_runner(factory, settings, storage=storage).run(job.id, task_id="t1", attempt=1)
    assert (again.action, again.job_status) == ("done", "succeeded")
    assert (await sql(factory, "SELECT status, extraction_claim_id FROM papers WHERE id = :p", p=paper.id)) == [("processed", None)]


async def test_an_extraction_that_succeeded_since_submission_is_not_repeated(factory, settings, storage) -> None:
    owner, paper, job = await extraction_job(factory, settings, storage, "already@example.com")
    async with factory() as session:  # a synchronous /extract finishes after the job was submitted
        await ExtractionService(session, storage, settings, grobid=None).extract(owner, paper.id)
    counting = CountingExtraction(storage, settings)
    outcome = await make_runner(factory, settings, storage=storage, extraction_service=counting).run(job.id, task_id="t1")
    assert (outcome.action, outcome.job_status) == ("done", "succeeded")
    assert counting.calls == 0
    assert (await load_job(factory, job.id)).result["satisfied_by_other_attempt"] is True


async def test_a_crash_after_t2_committed_finishes_from_the_paper_without_re_extracting(factory, settings, storage) -> None:
    _, _, job = await extraction_job(factory, settings, storage, "crash-t2@example.com")
    counting = CountingExtraction(storage, settings)
    flaky = FlakyFactory(factory, fail_on={RECORD})  # extraction commits, recording the job fails
    first = await make_runner(flaky, settings, storage=storage, extraction_service=counting,
                              embedding_factory=factory).run(job.id, task_id="t1")
    assert (first.action, first.reason) == ("retry", "record_failed") and counting.calls == 1
    await expire_lease(factory, job.id)
    second = await make_runner(factory, settings, storage=storage, extraction_service=counting).run(
        job.id, task_id="t1", attempt=1)
    assert (second.action, second.job_status) == ("done", "succeeded")
    assert counting.calls == 1  # the paper was extracted exactly once


async def test_extraction_defers_while_a_sync_embedding_run_holds_the_lock(factory, settings, storage) -> None:
    _, paper, job = await extraction_job(factory, settings, storage, "embedlock@example.com")
    await sql(factory, "UPDATE papers SET status = 'processed', processed_at = now() WHERE id = :p", p=paper.id)
    async with factory() as holder:
        await holder.execute(text(EMBEDDING_LOCK_SQL), {"p": str(paper.id)})
        outcome = await make_runner(factory, settings, storage=storage).run(job.id, task_id="t1")
        await holder.execute(text(EMBEDDING_UNLOCK_SQL), {"p": str(paper.id)})
        await holder.commit()
    assert (outcome.action, outcome.reason, outcome.countdown_seconds) == ("retry", "embedding_run_active", EMBEDDING_LOCK_RETRY_SECONDS)
    assert (await load_job(factory, job.id)).last_error_code == "embedding_run_active"


# --- claim misses -------------------------------------------------------------------------------------------


async def test_claim_misses_are_acknowledged_retried_or_failed_never_dropped(factory, settings, storage) -> None:
    owner, _, job = await extraction_job(factory, settings, storage, "miss@example.com")
    runner = make_runner(factory, settings, storage=storage)
    await claim_directly(factory, job.id, "t1", settings)
    own = await runner.run(job.id, task_id="t1")  # an earlier attempt of THIS message holds the lease
    assert (own.action, own.reason) == ("retry", "own_live_lease")
    foreign = await runner.run(job.id, task_id="t2")  # a duplicate message: the live owner keeps it
    assert (foreign.action, foreign.reason) == ("ack", "foreign_live_lease")
    assert (await load_job(factory, job.id)).lease_task_id == "t1"

    lease = (await load_job(factory, job.id)).lease_id
    await sql(factory, "UPDATE processing_jobs SET status = 'succeeded', finished_at = now(), lease_id = NULL, "
                       "lease_task_id = NULL, lease_expires_at = NULL WHERE id = :j", j=job.id)
    assert lease is not None
    assert (await runner.run(job.id, task_id="t3")).reason == "terminal"
    assert (await runner.run(uuid.uuid4(), task_id="t4")).reason == "missing"


async def test_a_capped_job_is_marked_failed_by_its_delivery(factory, settings, storage) -> None:
    _, _, job = await extraction_job(factory, settings, storage, "capped@example.com")
    await sql(factory, "UPDATE processing_jobs SET retry_count = :n WHERE id = :j", n=settings.job_max_retries, j=job.id)
    outcome = await make_runner(factory, settings, storage=storage).run(job.id, task_id="t1")
    assert (outcome.action, outcome.job_status, outcome.error_code) == ("done", "failed", "retries_exhausted")
    assert (await load_job(factory, job.id)).status == "failed"


# --- heartbeat and lease loss --------------------------------------------------------------------------------


class SlowExtraction:
    """Fake extraction that takes `seconds`, sampling the lease expiry at start and end."""

    def __init__(self, factory: Factory, job_id: uuid.UUID, seconds: float, *, steal: bool = False,
                 settings: Settings | None = None) -> None:
        self.factory, self.job_id, self.seconds, self.steal, self.settings = factory, job_id, seconds, steal, settings
        self.expiries: list[float] = []

    def __call__(self, session):
        outer = self

        class _Service:
            async def extract(self, owner_id, paper_id):
                outer.expiries.append(await outer._expiry())
                if outer.steal:  # another delivery takes the job over mid-work
                    await expire_lease(outer.factory, outer.job_id)
                    assert await claim_directly(outer.factory, outer.job_id, "thief", outer.settings) is not None
                await asyncio.sleep(outer.seconds)
                outer.expiries.append(await outer._expiry())
                raise KeyError("never recorded when the lease was lost")

        return _Service()

    async def _expiry(self) -> float:
        rows = await sql(self.factory, "SELECT extract(epoch FROM lease_expires_at) FROM processing_jobs WHERE id = :j",
                         j=self.job_id)
        return float(rows[0][0]) if rows and rows[0][0] is not None else 0.0


async def test_the_heartbeat_renews_the_lease_while_work_runs(factory, settings, storage) -> None:
    _, _, job = await extraction_job(factory, settings, storage, "heartbeat@example.com")
    slow = SlowExtraction(factory, job.id, 1.2)
    runner = make_runner(factory, settings, storage=storage, extraction_service=slow, heartbeat_seconds=0.3)
    outcome = await runner.run(job.id, task_id="t1")
    assert slow.expiries[1] > slow.expiries[0]  # renewed during the work
    assert (outcome.action, outcome.error_code) == ("done", "internal_error")  # the fake raised KeyError


async def test_a_lease_taken_over_mid_work_records_nothing(factory, settings, storage) -> None:
    _, _, job = await extraction_job(factory, settings, storage, "stolen@example.com")
    slow = SlowExtraction(factory, job.id, 0.8, steal=True, settings=settings)
    outcome = await make_runner(factory, settings, storage=storage, extraction_service=slow, heartbeat_seconds=0.2).run(
        job.id, task_id="t1")
    assert (outcome.action, outcome.reason) == ("ack", "lease_lost")
    stored = await load_job(factory, job.id)
    assert (stored.status, stored.lease_task_id, stored.error_code) == ("running", "thief", None)  # untouched


# --- issue 1 (d): embedding slices and batch failures --------------------------------------------------------


async def test_an_embedding_job_runs_in_slices_until_every_chunk_is_embedded(factory, settings, storage) -> None:
    _, paper, job, chunk_ids = await embedding_job(factory, settings, "slices@example.com", chunks=5)
    dispatcher = FakeDispatcher()
    runner = make_runner(factory, settings, storage=storage, dispatcher=dispatcher)
    outcomes = []
    for n in range(10):
        outcome = await runner.run(job.id, task_id=f"slice-{n}")
        outcomes.append(outcome.action)
        if outcome.action == "done":
            break
    assert outcomes == ["continued", "continued", "done"]
    assert dispatcher.sent == [("embedding", job.id), ("embedding", job.id)]  # only the job id is sent
    stored = await load_job(factory, job.id)
    assert (stored.status, stored.slices_completed, stored.retry_count) == ("succeeded", 3, 0)
    assert (stored.result["embedded"], stored.result["batches_processed"], stored.result["remaining_pending"]) == (5, 3, 0)
    rows = await embedding_rows(factory, paper.id)
    assert [r[0] for r in rows] == chunk_ids and {(r[1], r[2]) for r in rows} == {("embedded", 1)}


async def test_between_slices_the_job_is_queued_and_dispatched(factory, settings, storage) -> None:
    _, _, job, _ = await embedding_job(factory, settings, "between@example.com", chunks=3)
    outcome = await make_runner(factory, settings, storage=storage).run(job.id, task_id="s1")
    assert (outcome.action, outcome.reason) == ("continued", "next_slice_dispatched")
    stored = await load_job(factory, job.id)
    assert (stored.status, stored.slices_completed, stored.lease_id) == ("queued", 1, None)
    assert stored.dispatched_at is not None


async def test_a_lost_continuation_message_is_recovered(factory, settings, storage) -> None:
    _, _, job, _ = await embedding_job(factory, settings, "lostnext@example.com", chunks=3)
    broker_down = FakeDispatcher(fail=True)
    outcome = await make_runner(factory, settings, storage=storage, dispatcher=broker_down).run(job.id, task_id="s1")
    assert (outcome.action, outcome.reason) == ("continued", "next_slice_awaiting_recovery")
    stored = await load_job(factory, job.id)
    assert (stored.status, stored.dispatched_at) == ("queued", None)
    await sql(factory, "UPDATE processing_jobs SET next_attempt_at = now() - interval '1 minute' WHERE id = :j", j=job.id)
    broker_up = FakeDispatcher()
    report = await recover_jobs(factory, settings, broker_up)
    assert report.dispatched == [job.id] and broker_up.sent == [("embedding", job.id)]


async def test_a_worker_killed_mid_batch_rolls_back_and_the_redelivery_resumes(factory, settings, storage) -> None:
    _, paper, job, chunk_ids = await embedding_job(factory, settings, "killed@example.com", chunks=4)
    entered, release = threading.Event(), threading.Event()

    def blocking(texts):
        entered.set()
        release.wait(20)
        return None

    holder = fake_holder(FakeEmbeddingProvider(fail=blocking))
    run = asyncio.create_task(make_runner(factory, settings, storage=storage, holder=holder).run(job.id, task_id="w1"))
    assert await asyncio.to_thread(entered.wait, 20)
    run.cancel()  # the worker dies in the middle of model inference
    with pytest.raises(asyncio.CancelledError):
        await run
    release.set()
    assert await embedding_rows(factory, paper.id) == []  # nothing of the interrupted batch was written
    assert (await load_job(factory, job.id)).status == "running"  # until its lease expires

    await expire_lease(factory, job.id)
    runner = make_runner(factory, settings, storage=storage)
    actions = [(await runner.run(job.id, task_id=f"r{n}")).action for n in range(3)]
    # 4 chunks, 2 per slice: two deliveries finish it; a third (duplicate) delivery is acknowledged.
    assert actions == ["continued", "done", "ack"]
    stored = await load_job(factory, job.id)
    assert (stored.status, stored.retry_count) == ("succeeded", 0)  # progress reset the count
    rows = await embedding_rows(factory, paper.id)
    assert [r[0] for r in rows] == chunk_ids and {(r[1], r[2]) for r in rows} == {("embedded", 1)}  # no duplicates


async def test_a_re_extracted_paper_stops_the_embedding_job_between_slices(factory, settings, storage) -> None:
    _, paper, job, _ = await embedding_job(factory, settings, "reextracted@example.com", chunks=4)
    runner = make_runner(factory, settings, storage=storage)
    assert (await runner.run(job.id, task_id="s1")).action == "continued"
    await sql(factory, "UPDATE papers SET processed_at = now() + interval '1 second' WHERE id = :p", p=paper.id)
    outcome = await runner.run(job.id, task_id="s2")
    assert (outcome.action, outcome.error_code) == ("done", "paper_changed")
    assert len(await embedding_rows(factory, paper.id)) == 2  # the committed slice is kept


async def test_an_unprocessed_paper_fails_the_embedding_job(factory, settings, storage) -> None:
    _, paper, job, _ = await embedding_job(factory, settings, "unprocessed@example.com", chunks=2)
    await sql(factory, "UPDATE papers SET status = 'processing', extraction_claim_id = gen_random_uuid() WHERE id = :p",
              p=paper.id)
    outcome = await make_runner(factory, settings, storage=storage).run(job.id, task_id="s1")
    assert (outcome.action, outcome.error_code) == ("done", "paper_not_processed")
    assert await embedding_rows(factory, paper.id) == []


async def test_an_unavailable_model_is_terminal_and_records_no_failures(factory, settings, storage) -> None:
    _, paper, job, _ = await embedding_job(factory, settings, "nomodel@example.com", chunks=2)
    holder = fake_holder(error=EmbeddingModelUnavailable("model_files_missing", "missing"))
    outcome = await make_runner(factory, settings, storage=storage, holder=holder).run(job.id, task_id="s1")
    assert (outcome.action, outcome.error_code) == ("done", "model_unavailable")
    assert await embedding_rows(factory, paper.id) == []


async def test_a_held_embedding_lock_defers_and_the_cap_ends_it(factory, settings, storage) -> None:
    capped = settings.model_copy(update={"job_max_retries": 2})
    _, paper, job, _ = await embedding_job(factory, capped, "locked@example.com", chunks=2)
    runner = make_runner(factory, capped, storage=storage)
    async with factory() as holder:
        await holder.execute(text(EMBEDDING_LOCK_SQL), {"p": str(paper.id)})
        first = await runner.run(job.id, task_id="s1")
        second = await runner.run(job.id, task_id="s1", attempt=1)
        await holder.execute(text(EMBEDDING_UNLOCK_SQL), {"p": str(paper.id)})
        await holder.commit()
    assert (first.action, first.reason) == ("retry", "embedding_run_active")
    assert (second.action, second.error_code) == ("done", "retries_exhausted")
    assert await embedding_rows(factory, paper.id) == []


class StubEmbedding:
    """EmbeddingService stand-in returning a fixed run result (no lock, no model)."""

    def __init__(self, stopped: str) -> None:
        self.stopped = stopped

    async def run_for_paper(self, paper_id, owner_id, *, max_batches=None):
        return EmbeddingRunResult(paper_id=paper_id, embedding_config="cfg", discovered=2, embedded=0, skipped=0,
                                  failed=0, already_embedded=0, vanished=0, batches_processed=0,
                                  stopped_reason=self.stopped, remaining_pending=None)

    async def status(self, paper_id, owner_id) -> Any:
        raise AssertionError("not used for embedding jobs")


async def test_an_embedding_database_error_releases_and_retries(factory, settings, storage) -> None:
    _, _, job, _ = await embedding_job(factory, settings, "embdb@example.com", chunks=2)
    outcome = await make_runner(factory, settings, storage=storage, embedding_service=StubEmbedding("database_error")).run(
        job.id, task_id="s1")
    assert (outcome.action, outcome.reason) == ("retry", "database_error")
    stored = await load_job(factory, job.id)
    assert (stored.status, stored.retry_count, stored.last_error_code) == ("queued", 1, "database_error")


async def test_a_deleted_paper_ends_the_delivery_quietly(factory, settings, storage) -> None:
    owner, paper, job, _ = await embedding_job(factory, settings, "deleted@example.com", chunks=2)
    await sql(factory, "DELETE FROM papers WHERE id = :p", p=paper.id)
    outcome = await make_runner(factory, settings, storage=storage).run(job.id, task_id="s1")
    assert (outcome.action, outcome.reason) == ("ack", "missing")
