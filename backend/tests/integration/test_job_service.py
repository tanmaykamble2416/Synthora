"""JobService and job recovery on the real test database (Day 10, Phase D).

Submission order and refusals, dispatch reliability (commit before publish, publish failure,
API crash between commit and publish, recovery without Beat), reads and owner isolation.
The FakeDispatcher records what would be published; nothing reaches Redis or a worker, and no
extraction or embedding is run.
"""

import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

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
from app.services.embedding_service import EmbeddingService
from app.services.job_recovery import recover_jobs
from app.services.job_service import JobService
from tests.fake_dispatcher import FakeDispatcher
from tests.job_seed import (
    EMBEDDING_LOCK_SQL,
    EMBEDDING_UNLOCK_SQL,
    Factory,
    claim_directly,
    expire_lease,
    fake_holder,
    job_settings,
    load_job,
    make_owner,
    make_paper,
    sql,
    submit_job,
)


@pytest.fixture
async def factory(test_db_url: URL) -> AsyncIterator[Factory]:
    engine = create_async_engine(test_db_url, poolclass=NullPool)
    try:
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    """Placeholder files: status() only checks they exist (never loads or hashes them)."""
    (tmp_path / "model" / "onnx").mkdir(parents=True)
    (tmp_path / "model" / "onnx" / "model.onnx").write_bytes(b"x")
    (tmp_path / "model" / "tokenizer.json").write_text("{}")
    return tmp_path / "model"


@pytest.fixture
def settings(base_settings: Settings, test_db_name: str, storage_root: Path) -> Settings:
    return job_settings(base_settings, test_db_name, storage_root)


class Harness:
    def __init__(self, factory: Factory, settings: Settings, model_dir: Path | None) -> None:
        self.factory, self.settings = factory, settings
        self.dispatcher = FakeDispatcher()
        holder = fake_holder(model_dir=model_dir) if model_dir else fake_holder()
        self.embedding = EmbeddingService(factory, holder, batch_size=2, max_attempts=3)

    async def submit(self, owner: uuid.UUID, paper_id: uuid.UUID, kind: str, *, settings: Settings | None = None):
        async with self.factory() as session:
            service = JobService(session, self.factory, settings or self.settings, self.dispatcher, self.embedding)
            return await service.submit(owner, paper_id, kind)

    async def service_call(self, method: str, *args, **kwargs):
        async with self.factory() as session:
            service = JobService(session, self.factory, self.settings, self.dispatcher, self.embedding)
            return await getattr(service, method)(*args, **kwargs)


@pytest.fixture
def harness(factory: Factory, settings: Settings, model_dir: Path) -> Harness:
    return Harness(factory, settings, model_dir)


async def owner_paper(factory: Factory, email: str, status: str = "processed"):
    owner, workspace = await make_owner(factory, email)
    paper = await make_paper(factory, workspace, status=status)
    return owner, paper


async def job_count(factory: Factory) -> int:
    return (await sql(factory, "SELECT count(*) FROM processing_jobs"))[0][0]


# --- submission -----------------------------------------------------------------------------------------


async def test_jobs_disabled_refuses_without_reading_or_writing(harness, factory, settings) -> None:
    owner, paper = await owner_paper(factory, "off@example.com")
    with pytest.raises(JobsUnavailableError):
        await harness.submit(owner, paper.id, "extraction", settings=settings.model_copy(update={"jobs_enabled": False}))
    assert await job_count(factory) == 0 and harness.dispatcher.sent == []


@pytest.mark.parametrize("kind", ["extraction", "embedding"])
async def test_submit_commits_then_publishes_only_the_job_id(harness, factory, kind: str) -> None:
    owner, paper = await owner_paper(factory, f"submit-{kind}@example.com")
    submitted = await harness.submit(owner, paper.id, kind)
    assert submitted.created is True
    job = submitted.job
    assert (job.kind, job.status, job.dispatched, job.stalled, job.paper_id) == (kind, "queued", True, False, paper.id)
    assert harness.dispatcher.sent == [(kind, job.id)]
    stored = await load_job(factory, job.id)
    assert stored.dispatched_at is not None and stored.lease_id is None


async def test_a_publish_failure_frees_the_paper_and_answers_503(harness, factory) -> None:
    owner, paper = await owner_paper(factory, "broker-down@example.com")
    harness.dispatcher.set_failing(True)
    with pytest.raises(BrokerUnavailableError):
        await harness.submit(owner, paper.id, "embedding")
    (failed_id,) = [r[0] for r in await sql(factory, "SELECT id FROM processing_jobs")]
    stored = await load_job(factory, failed_id)
    assert (stored.status, stored.error_code) == ("failed", "dispatch_failed")
    harness.dispatcher.set_failing(False)
    again = await harness.submit(owner, paper.id, "embedding")  # the paper is free again
    assert again.created and again.job.id != failed_id


async def test_resubmitting_the_same_kind_returns_the_active_job(harness, factory) -> None:
    owner, paper = await owner_paper(factory, "same@example.com")
    first = await harness.submit(owner, paper.id, "embedding")
    second = await harness.submit(owner, paper.id, "embedding")
    assert (second.created, second.job.id) == (False, first.job.id)
    assert harness.dispatcher.sent == [("embedding", first.job.id)]  # not published again (not stalled)
    assert await job_count(factory) == 1


async def test_a_resubmit_nudges_a_stalled_job(harness, factory, settings) -> None:
    owner, paper = await owner_paper(factory, "nudge@example.com")
    # The API process died after COMMIT, before publishing: queued, dispatched_at NULL.
    job = await submit_job(factory, owner, paper.id, "embedding", settings)
    await sql(factory, "UPDATE processing_jobs SET next_attempt_at = now() - interval '1 minute' WHERE id = :j", j=job.id)
    stalled = await harness.service_call("get", owner, job.id)
    assert (stalled.dispatched, stalled.stalled) == (False, True)
    resubmitted = await harness.submit(owner, paper.id, "embedding")
    assert (resubmitted.created, resubmitted.job.id, resubmitted.job.dispatched, resubmitted.job.stalled) == (
        False, job.id, True, False)
    assert harness.dispatcher.sent == [("embedding", job.id)]


@pytest.mark.parametrize(("active", "requested"), [("embedding", "extraction"), ("extraction", "embedding")])
async def test_the_other_kind_gets_409_job_conflict(harness, factory, active: str, requested: str) -> None:
    owner, paper = await owner_paper(factory, f"conflict-{active}@example.com")
    first = await harness.submit(owner, paper.id, active)
    with pytest.raises(JobConflictError) as exc_info:
        await harness.submit(owner, paper.id, requested)
    assert exc_info.value.details == [{"job_id": str(first.job.id), "kind": active, "status": "queued"}]
    assert await job_count(factory) == 1


async def test_embedding_needs_a_processed_paper_and_extraction_a_free_one(harness, factory) -> None:
    owner, uploaded = await owner_paper(factory, "pre@example.com", status="uploaded")
    with pytest.raises(PaperNotProcessedError):
        await harness.submit(owner, uploaded.id, "embedding")
    await sql(factory, "UPDATE papers SET status = 'processing', extraction_claim_id = gen_random_uuid(), "
                       "updated_at = now() WHERE id = :p", p=uploaded.id)
    with pytest.raises(PaperBusyError):
        await harness.submit(owner, uploaded.id, "extraction")
    assert await job_count(factory) == 0 and harness.dispatcher.sent == []


@pytest.mark.parametrize("kind", ["extraction", "embedding"])
async def test_a_sync_embedding_run_blocks_both_kinds(harness, factory, kind: str) -> None:
    owner, paper = await owner_paper(factory, f"lock-{kind}@example.com")
    async with factory() as holder:
        await holder.execute(text(EMBEDDING_LOCK_SQL), {"p": str(paper.id)})
        with pytest.raises(EmbeddingRunActiveError):
            await harness.submit(owner, paper.id, kind)
        await holder.execute(text(EMBEDDING_UNLOCK_SQL), {"p": str(paper.id)})
        await holder.commit()
    assert await job_count(factory) == 0
    assert (await harness.submit(owner, paper.id, kind)).created  # free once the run ends


async def test_embedding_without_model_files_answers_503(factory, settings) -> None:
    harness = Harness(factory, settings, model_dir=None)  # model_dir 'unused' does not exist
    owner, paper = await owner_paper(factory, "nomodel@example.com")
    with pytest.raises(EmbeddingUnavailableError):
        await harness.submit(owner, paper.id, "embedding")
    assert (await harness.submit(owner, paper.id, "extraction")).created  # extraction needs no model


async def test_strangers_and_missing_papers_get_404(harness, factory) -> None:
    owner, paper = await owner_paper(factory, "owner@example.com")
    stranger, _ = await owner_paper(factory, "stranger@example.com")
    for kind in ("extraction", "embedding"):
        with pytest.raises(NotFoundError):
            await harness.submit(stranger, paper.id, kind)
        with pytest.raises(NotFoundError):
            await harness.submit(owner, uuid.uuid4(), kind)
    assert await job_count(factory) == 0


# --- reads ------------------------------------------------------------------------------------------------


async def test_reads_are_owner_scoped(harness, factory) -> None:
    owner, paper = await owner_paper(factory, "reads@example.com")
    stranger, _ = await owner_paper(factory, "other-reader@example.com")
    job = (await harness.submit(owner, paper.id, "extraction")).job
    assert (await harness.service_call("get", owner, job.id)).id == job.id
    page = await harness.service_call("list_for_paper", owner, paper.id, limit=10, offset=0)
    assert ([j.id for j in page.items], page.total) == ([job.id], 1)
    with pytest.raises(NotFoundError):
        await harness.service_call("get", stranger, job.id)
    with pytest.raises(NotFoundError):
        await harness.service_call("list_for_paper", stranger, paper.id, limit=10, offset=0)


# --- recovery without Beat ------------------------------------------------------------------------------------


async def test_a_crash_between_commit_and_publish_is_recovered_once(factory, settings) -> None:
    owner, paper = await owner_paper(factory, "crash@example.com")
    job = await submit_job(factory, owner, paper.id, "extraction", settings)  # committed, never published
    dispatcher = FakeDispatcher()
    assert (await recover_jobs(factory, settings, dispatcher)).candidates == []  # within the dispatch grace
    await sql(factory, "UPDATE processing_jobs SET next_attempt_at = now() - interval '1 minute' WHERE id = :j", j=job.id)
    report = await recover_jobs(factory, settings, dispatcher)
    assert (report.candidates, report.dispatched, report.not_dispatched) == ([job.id], [job.id], [])
    assert dispatcher.sent == [("extraction", job.id)]
    assert (await load_job(factory, job.id)).dispatched_at is not None
    assert (await recover_jobs(factory, settings, dispatcher)).candidates == []  # recovered exactly once
    assert dispatcher.sent == [("extraction", job.id)]


async def test_a_dry_run_changes_and_publishes_nothing(factory, settings) -> None:
    owner, paper = await owner_paper(factory, "dry@example.com")
    job = await submit_job(factory, owner, paper.id, "extraction", settings)
    await sql(factory, "UPDATE processing_jobs SET next_attempt_at = now() - interval '1 minute' WHERE id = :j", j=job.id)
    before = await sql(factory, "SELECT p::text FROM processing_jobs p")
    dispatcher = FakeDispatcher()
    report = await recover_jobs(factory, settings, dispatcher, dry_run=True)
    assert (report.dry_run, report.candidates, report.dispatched) == (True, [job.id], [])
    assert dispatcher.sent == [] and await sql(factory, "SELECT p::text FROM processing_jobs p") == before


async def test_recovery_with_the_broker_down_keeps_the_job_for_the_next_recovery(factory, settings) -> None:
    owner, paper = await owner_paper(factory, "stilldown@example.com")
    job = await submit_job(factory, owner, paper.id, "embedding", settings)
    await sql(factory, "UPDATE processing_jobs SET next_attempt_at = now() - interval '1 minute' WHERE id = :j", j=job.id)
    report = await recover_jobs(factory, settings, FakeDispatcher(fail=True))
    assert (report.dispatched, report.not_dispatched) == ([], [job.id])
    stored = await load_job(factory, job.id)
    assert (stored.status, stored.dispatched_at) == ("queued", None)
    await sql(factory, "UPDATE processing_jobs SET next_attempt_at = now() - interval '1 minute' WHERE id = :j", j=job.id)
    assert (await recover_jobs(factory, settings, FakeDispatcher())).dispatched == [job.id]


async def test_recovery_requeues_a_dead_execution_and_fails_it_at_the_cap(factory, settings) -> None:
    owner, workspace = await make_owner(factory, "dead@example.com")
    first, second = [await make_paper(factory, workspace, status="processed") for _ in range(2)]
    alive_once = await submit_job(factory, owner, first.id, "embedding", settings)
    at_cap = await submit_job(factory, owner, second.id, "embedding", settings)
    for job in (alive_once, at_cap):
        await claim_directly(factory, job.id, "dead-worker", settings)
    await sql(factory, "UPDATE processing_jobs SET retry_count = :n WHERE id = :j", n=settings.job_max_retries - 1, j=at_cap.id)
    for job in (alive_once, at_cap):
        await expire_lease(factory, job.id)
    dispatcher = FakeDispatcher()
    report = await recover_jobs(factory, settings, dispatcher)
    assert report.dispatched == [alive_once.id] and report.failed == [(at_cap.id, "worker_lost")]
    assert dispatcher.sent == [("embedding", alive_once.id)]
    stored = await load_job(factory, alive_once.id)
    assert (stored.status, stored.retry_count, stored.last_error_code) == ("queued", 1, "worker_lost")


async def test_recovery_never_creates_jobs_for_papers_without_one(factory, settings) -> None:
    owner, workspace = await make_owner(factory, "nojobs@example.com")
    for _ in range(3):  # processed papers with pending chunks would be "bulk" work: never touched
        await make_paper(factory, workspace, status="processed")
    papers_before = await sql(factory, "SELECT p::text FROM papers p ORDER BY id")
    report = await recover_jobs(factory, settings, FakeDispatcher())
    assert (report.candidates, report.dispatched, report.failed) == ([], [], [])
    assert await job_count(factory) == 0
    assert await sql(factory, "SELECT p::text FROM papers p ORDER BY id") == papers_before


# --- Phase D follow-up: initial-submission dispatch edge cases --------------------------------------------

from sqlalchemy.exc import OperationalError  # noqa: E402

from app.repositories.job_repository import JobRepository  # noqa: E402
from app.services.job_dispatch import dispatch_and_confirm  # noqa: E402


def _db_down(*_: object, **__: object) -> None:
    raise OperationalError("UPDATE processing_jobs", {}, ConnectionRefusedError("database unavailable (test)"))


# Persisted state after the failed-publish race -> the explicit response mapping (submit_http_status).
#   case: (SQL applied in the gap between the failed publish and mark_dispatch_failed,
#          expected persisted (status, error_code) or None if the row is gone,
#          expected service outcome: an HTTP status, or the exception class raised)
_RACE_SETUP = {
    "queued": "UPDATE processing_jobs SET dispatched_at = now() WHERE id = :j",  # recovery confirmed it
    "running": "UPDATE processing_jobs SET status = 'running', started_at = now(), lease_id = gen_random_uuid(), "
               "lease_task_id = 'worker', lease_expires_at = now() + interval '60 seconds' WHERE id = :j",
    "succeeded": "UPDATE processing_jobs SET status = 'succeeded', started_at = now(), finished_at = now() WHERE id = :j",
    "failed_other_code": "UPDATE processing_jobs SET status = 'failed', started_at = now(), finished_at = now(), "
                         "error_code = 'model_unavailable' WHERE id = :j",
    "failed_dispatch_failed": "UPDATE processing_jobs SET status = 'failed', finished_at = now(), "
                              "error_code = 'dispatch_failed' WHERE id = :j",
    "deleted": "DELETE FROM papers WHERE id = (SELECT paper_id FROM processing_jobs WHERE id = :j)",
}
_RACE_EXPECTED = {
    "queued": (("queued", None), 202),
    "running": (("running", None), 202),
    "succeeded": (("succeeded", None), 200),
    "failed_other_code": (("failed", "model_unavailable"), 200),
    "failed_dispatch_failed": (("failed", "dispatch_failed"), BrokerUnavailableError),
    "deleted": (None, NotFoundError),
}
TERMINAL_RACE_CASES = ["succeeded", "failed_other_code", "failed_dispatch_failed", "deleted"]


async def _submit_through_the_race(harness, factory, monkeypatch, case: str):
    """Publish fails; before mark_dispatch_failed runs, the job reaches the persisted state of `case`."""
    real_mark = JobRepository.mark_dispatch_failed

    async def job_moved_on_first(self: JobRepository, job_id: uuid.UUID) -> bool:
        await self._session.execute(text(_RACE_SETUP[case]), {"j": job_id})
        return await real_mark(self, job_id)

    monkeypatch.setattr(JobRepository, "mark_dispatch_failed", job_moved_on_first)
    harness.dispatcher.set_failing(True)
    owner, paper = await owner_paper(factory, f"race-{case.replace('_', '-')}@example.com")
    persisted, expected = _RACE_EXPECTED[case]
    outcome = None
    if isinstance(expected, type):
        with pytest.raises(expected) as exc_info:
            await harness.submit(owner, paper.id, "embedding")
        outcome = exc_info.value
    else:
        outcome = await harness.submit(owner, paper.id, "embedding")
    rows = await sql(factory, "SELECT status, error_code FROM processing_jobs")
    assert rows == ([] if persisted is None else [persisted])  # the API never overwrote the row
    return outcome, expected


@pytest.mark.parametrize("case", list(_RACE_SETUP))
async def test_fix1_every_persisted_state_after_the_race_has_an_explicit_response(
    harness, factory, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    outcome, expected = await _submit_through_the_race(harness, factory, monkeypatch, case)
    if isinstance(expected, type):
        assert outcome.status_code == {BrokerUnavailableError: 503, NotFoundError: 404}[expected]
    else:
        assert (outcome.created, outcome.http_status) == (True, expected)
        persisted, _ = _RACE_EXPECTED[case]
        assert (outcome.job.status, outcome.job.error_code) == persisted


@pytest.mark.parametrize("case", TERMINAL_RACE_CASES)
async def test_fix1_a_terminal_job_is_never_reported_as_accepted(
    harness, factory, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    outcome, _ = await _submit_through_the_race(harness, factory, monkeypatch, case)
    if isinstance(outcome, Exception):
        assert outcome.status_code in (503, 404)  # an error response, not an acceptance
        return
    assert outcome.http_status != 202 and outcome.http_status == 200
    assert outcome.job.status in ("succeeded", "failed") and outcome.job.finished_at is not None
    if outcome.job.status == "failed":
        assert outcome.job.error_code == "model_unavailable"  # the body says why it ended


@pytest.mark.parametrize(("status", "expected"), [
    ("queued", 202), ("running", 202), ("succeeded", 200), ("failed", 200),
])
def test_submit_http_status_mapping(status: str, expected: int) -> None:
    from datetime import UTC, datetime

    from app.schemas.job import JobRead
    from app.services.job_service import submit_http_status

    now = datetime.now(UTC)
    job = JobRead(id=uuid.uuid4(), paper_id=uuid.uuid4(), kind="embedding", status=status,
                  error_code="conflict" if status == "failed" else None, result=None, retry_count=0,
                  slices_completed=0, dispatched=True, stalled=False, next_attempt_at=now, created_at=now,
                  started_at=None, finished_at=now if status in ("succeeded", "failed") else None)
    assert submit_http_status(job) == expected


async def test_normal_submissions_map_to_202_new_and_200_existing(harness, factory) -> None:
    owner, paper = await owner_paper(factory, "mapping@example.com")
    new = await harness.submit(owner, paper.id, "extraction")
    assert (new.created, new.http_status, new.job.status) == (True, 202, "queued")
    again = await harness.submit(owner, paper.id, "extraction")
    assert (again.created, again.http_status, again.job.id) == (False, 202, new.job.id)  # still queued
    await claim_directly(factory, new.job.id, "w", harness.settings)
    running = await harness.submit(owner, paper.id, "extraction")
    assert (running.created, running.http_status, running.job.status) == (False, 202, "running")


async def test_fix2_database_down_while_marking_answers_503_and_leaves_the_job_recoverable(
    harness, factory, settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner, paper = await owner_paper(factory, "db-down-mark@example.com")
    harness.dispatcher.set_failing(True)
    monkeypatch.setattr(JobRepository, "mark_dispatch_failed", _db_down)
    with pytest.raises(BrokerUnavailableError):
        await harness.submit(owner, paper.id, "extraction")
    monkeypatch.undo()
    (job_id,) = [r[0] for r in await sql(factory, "SELECT id FROM processing_jobs")]
    stored = await load_job(factory, job_id)
    assert (stored.status, stored.error_code, stored.dispatched_at, stored.lease_id) == ("queued", None, None, None)
    # Recoverable: once the grace has passed, recovery publishes it (and the paper stays reserved meanwhile).
    await sql(factory, "UPDATE processing_jobs SET next_attempt_at = now() - interval '1 minute' WHERE id = :j", j=job_id)
    dispatcher = FakeDispatcher()
    report = await recover_jobs(factory, settings, dispatcher)
    assert report.dispatched == [job_id] and dispatcher.sent == [("extraction", job_id)]
    assert (await load_job(factory, job_id)).dispatched_at is not None


@pytest.mark.parametrize("reread_fails", [False, True])
async def test_fix3_published_but_unconfirmed_returns_created_with_dispatched_false(
    harness, factory, monkeypatch: pytest.MonkeyPatch, reread_fails: bool
) -> None:
    owner, paper = await owner_paper(factory, f"unconfirmed-{reread_fails}@example.com")
    monkeypatch.setattr(JobRepository, "mark_dispatched", _db_down)
    if reread_fails:  # the database is down for the re-read too
        monkeypatch.setattr(JobService, "_read", _async_db_down)
    submitted = await harness.submit(owner, paper.id, "embedding")
    monkeypatch.undo()
    assert (submitted.created, submitted.http_status) == (True, 202)  # accepted: the message IS queued
    assert (submitted.job.status, submitted.job.dispatched, submitted.job.error_code) == ("queued", False, None)
    assert harness.dispatcher.sent == [("embedding", submitted.job.id)]  # the message IS with the broker
    stored = await load_job(factory, submitted.job.id)
    assert (stored.status, stored.error_code, stored.dispatched_at) == ("queued", None, None)  # never marked failed


async def _async_db_down(*_: object, **__: object) -> None:
    _db_down()


async def test_fix4_dispatch_and_confirm_never_marks_a_job_failed(factory, settings) -> None:
    """The documented contrast: the initial API submission marks a failed publish dispatch_failed, while
    dispatch_and_confirm callers (next slice, recovery) leave the job queued and unconfirmed."""
    owner, paper = await owner_paper(factory, "contract@example.com")
    job = await submit_job(factory, owner, paper.id, "embedding", settings)
    assert not await dispatch_and_confirm(factory, FakeDispatcher(fail=True), "embedding", job.id)
    stored = await load_job(factory, job.id)
    assert (stored.status, stored.error_code, stored.dispatched_at) == ("queued", None, None)
    assert await dispatch_and_confirm(factory, FakeDispatcher(), "embedding", job.id)
    assert (await load_job(factory, job.id)).dispatched_at is not None
