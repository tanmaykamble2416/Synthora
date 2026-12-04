"""JobRepository on the real test database (Day 10, Phase C).

Covers: submission (ownership, preconditions, one active job per paper across both kinds, also
under concurrency), parity of the extraction precondition with claim_for_extraction, every CHECK
and the cascade, dispatch state, lease claim / heartbeat / fencing / takeover, retries and the
retry cap, embedding slice continuation, terminal transitions, and recovery (no Beat).

Only TEST_POSTGRES_DB is touched. No Celery, no Redis, no extraction or embedding is run: these
tests exercise the job table's state machine only.
"""

import asyncio
import hashlib
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import timedelta
from typing import Any, TypeVar

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.models import Paper, ProcessingJob, User, Workspace
from app.repositories.job_repository import JobRepository, Lease, classify_claim_miss
from app.repositories.paper_repository import PaperRepository

STALE = timedelta(minutes=15)
MAX = 5
LEASE = 60.0
DISPATCH_GRACE = timedelta(seconds=30)
REQUEUE_GRACE = timedelta(minutes=20)

T = TypeVar("T")
Factory = async_sessionmaker[AsyncSession]


@pytest.fixture
async def factory(test_db_url: URL) -> AsyncIterator[Factory]:
    engine = create_async_engine(test_db_url, poolclass=NullPool)
    try:
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()


async def tx(factory: Factory, work: Callable[[JobRepository], Awaitable[T]]) -> T:
    """One committed transaction."""
    async with factory() as session:
        result = await work(JobRepository(session))
        await session.commit()
        return result


async def sql(factory: Factory, statement: str, **params: Any) -> list[Any]:
    async with factory() as session:
        assert (await session.execute(text("SELECT current_database()"))).scalar_one().endswith("_test")
        result = await session.execute(text(statement), params)
        rows = list(result.all()) if result.returns_rows else []
        await session.commit()
        return rows


async def owner_with_paper(factory: Factory, email: str, *, status: str = "processed") -> tuple[uuid.UUID, Paper]:
    async with factory() as session:
        user = User(email=email.lower(), hashed_password="x")  # users.email must be lower-case
        session.add(user)
        await session.flush()
        ws = Workspace(owner_id=user.id, name="WS")
        session.add(ws)
        await session.flush()
        paper = await add_paper(session, ws.id, status=status)
        await session.commit()
        return user.id, paper


async def add_paper(session: AsyncSession, workspace_id: uuid.UUID, *, status: str = "processed") -> Paper:
    paper = Paper(
        workspace_id=workspace_id,
        original_filename="p.pdf",
        storage_key=f"papers/{uuid.uuid4()}.pdf",
        sha256=hashlib.sha256(uuid.uuid4().bytes).hexdigest(),
        file_size_bytes=10,
        status=status,
    )
    if status == "processed":
        paper.processed_at = func.now()
    session.add(paper)
    await session.flush()
    await session.refresh(paper)
    return paper


async def more_papers(factory: Factory, paper: Paper, count: int) -> list[Paper]:
    async with factory() as session:
        papers = [await add_paper(session, paper.workspace_id) for _ in range(count)]
        await session.commit()
        return papers


async def submit(factory: Factory, owner: uuid.UUID, paper_id: uuid.UUID, kind: str):
    return await tx(factory, lambda r: r.submit(paper_id=paper_id, owner_id=owner, kind=kind, extraction_stale_after=STALE))


async def created(factory: Factory, owner: uuid.UUID, paper_id: uuid.UUID, kind: str = "extraction") -> ProcessingJob:
    outcome = await submit(factory, owner, paper_id, kind)
    assert outcome.status == "created", outcome
    return outcome.job


async def claim(factory: Factory, job_id: uuid.UUID, task: str = "task-a") -> Lease | None:
    return await tx(factory, lambda r: r.claim(job_id, task_id=task, lease_seconds=LEASE, max_retries=MAX))


async def job(factory: Factory, job_id: uuid.UUID) -> ProcessingJob | None:
    async with factory() as session:
        return (await session.execute(select(ProcessingJob).where(ProcessingJob.id == job_id))).scalar_one_or_none()


async def active_count(factory: Factory, paper_id: uuid.UUID) -> int:
    rows = await sql(
        factory, "SELECT count(*) FROM processing_jobs WHERE paper_id = :p AND status IN ('queued','running')", p=paper_id
    )
    return rows[0][0]


async def seconds_from_now(factory: Factory, job_id: uuid.UUID, column: str) -> float:
    rows = await sql(factory, f"SELECT extract(epoch FROM {column} - now()) FROM processing_jobs WHERE id = :j", j=job_id)
    return float(rows[0][0])


async def expire_lease(factory: Factory, job_id: uuid.UUID) -> None:
    await sql(factory, "UPDATE processing_jobs SET lease_expires_at = now() - interval '1 second' WHERE id = :j", j=job_id)


# --- submission -------------------------------------------------------------------------------------


async def test_submit_creates_a_queued_undispatched_job(factory: Factory) -> None:
    owner, paper = await owner_with_paper(factory, "a@example.com", status="uploaded")
    new = await created(factory, owner, paper.id, "extraction")
    stored = await job(factory, new.id)
    assert (stored.kind, stored.status, stored.paper_id, stored.workspace_id) == ("extraction", "queued", paper.id, paper.workspace_id)
    assert stored.dispatched_at is None and stored.next_attempt_at is not None
    assert (stored.retry_count, stored.slices_completed, stored.error_code, stored.last_error_code) == (0, 0, None, None)
    assert (stored.lease_id, stored.lease_task_id, stored.lease_expires_at) == (None, None, None)
    assert (stored.started_at, stored.finished_at, stored.result, stored.paper_processed_at) == (None, None, None, None)


async def test_embedding_submit_snapshots_the_papers_processed_at(factory: Factory) -> None:
    owner, paper = await owner_with_paper(factory, "b@example.com")
    new = await created(factory, owner, paper.id, "embedding")
    assert paper.processed_at is not None
    assert (await job(factory, new.id)).paper_processed_at == paper.processed_at


@pytest.mark.parametrize(("first", "second", "expected"), [
    ("extraction", "extraction", "existing"),
    ("embedding", "embedding", "existing"),
    ("embedding", "extraction", "job_conflict"),
    ("extraction", "embedding", "job_conflict"),
])
async def test_one_active_job_per_paper_across_both_kinds(factory: Factory, first: str, second: str, expected: str) -> None:
    owner, paper = await owner_with_paper(factory, f"{first}-{second}@example.com")
    active = await created(factory, owner, paper.id, first)
    outcome = await submit(factory, owner, paper.id, second)
    assert outcome.status == expected
    assert outcome.job.id == active.id and outcome.job.kind == first
    assert await active_count(factory, paper.id) == 1


@pytest.mark.parametrize("status", ["uploaded", "failed", "processing"])
async def test_embedding_requires_a_processed_paper(factory: Factory, status: str) -> None:
    owner, paper = await owner_with_paper(factory, f"np-{status}@example.com", status=status)
    assert (await submit(factory, owner, paper.id, "embedding")).status == "paper_not_processed"
    assert await active_count(factory, paper.id) == 0


async def test_extraction_is_refused_while_an_extraction_claim_is_live_and_allowed_once_stale(factory: Factory) -> None:
    owner, paper = await owner_with_paper(factory, "busy@example.com")
    await sql(factory, "UPDATE papers SET status = 'processing', extraction_claim_id = gen_random_uuid(), "
                       "updated_at = now() WHERE id = :p", p=paper.id)
    assert (await submit(factory, owner, paper.id, "extraction")).status == "paper_busy"
    assert await active_count(factory, paper.id) == 0
    await sql(factory, "UPDATE papers SET updated_at = now() - interval '16 minutes' WHERE id = :p", p=paper.id)
    assert (await submit(factory, owner, paper.id, "extraction")).status == "created"


async def test_stranger_and_missing_paper_get_not_found_and_no_row(factory: Factory) -> None:
    owner, paper = await owner_with_paper(factory, "own@example.com")
    stranger, _ = await owner_with_paper(factory, "stranger@example.com")
    for kind in ("extraction", "embedding"):
        assert (await submit(factory, stranger, paper.id, kind)).status == "paper_not_found"
        assert (await submit(factory, owner, uuid.uuid4(), kind)).status == "paper_not_found"
    assert (await sql(factory, "SELECT count(*) FROM processing_jobs"))[0][0] == 0


async def test_a_terminal_job_frees_the_slot(factory: Factory) -> None:
    owner, paper = await owner_with_paper(factory, "free@example.com")
    first = await created(factory, owner, paper.id, "embedding")
    lease = await claim(factory, first.id)
    assert await tx(factory, lambda r: r.finish(first.id, lease.lease_id, status="succeeded", result={"embedded": 3}))
    second = await created(factory, owner, paper.id, "extraction")
    assert second.id != first.id and await active_count(factory, paper.id) == 1


_PARITY_CASES = {
    "uploaded": "UPDATE papers SET status = 'uploaded' WHERE id = :p",
    "processed": "UPDATE papers SET status = 'processed' WHERE id = :p",
    "failed": "UPDATE papers SET status = 'failed' WHERE id = :p",
    "processing_fresh": "UPDATE papers SET status = 'processing', extraction_claim_id = gen_random_uuid(), updated_at = now() WHERE id = :p",
    "processing_stale": "UPDATE papers SET status = 'processing', extraction_claim_id = gen_random_uuid(), updated_at = now() - interval '16 minutes' WHERE id = :p",
    "processing_at_boundary": "UPDATE papers SET status = 'processing', extraction_claim_id = gen_random_uuid(), updated_at = now() - interval '14 minutes' WHERE id = :p",
    "processing_legacy_null_claim": "UPDATE papers SET status = 'processing', extraction_claim_id = NULL, updated_at = now() WHERE id = :p",
    "processing_legacy_null_claim_stale": "UPDATE papers SET status = 'processing', extraction_claim_id = NULL, updated_at = now() - interval '1 day' WHERE id = :p",
}


@pytest.mark.parametrize("case", [*_PARITY_CASES, "stale_then_metadata_patch"])
async def test_extraction_precondition_matches_claim_for_extraction(factory: Factory, case: str) -> None:
    """The submit check must answer exactly 'would claim_for_extraction succeed now?'."""
    owner, paper = await owner_with_paper(factory, f"parity-{case}@example.com")
    if case == "stale_then_metadata_patch":
        await sql(factory, _PARITY_CASES["processing_stale"], p=paper.id)
        async with factory() as session:  # a PATCH during processing refreshes the stale clock
            assert await PaperRepository(session).update_owned(paper.id, owner, {"title": "Edited"}) is not None
            await session.commit()
    else:
        await sql(factory, _PARITY_CASES[case], p=paper.id)

    async with factory() as session:
        outcome = await JobRepository(session).submit(
            paper_id=paper.id, owner_id=owner, kind="extraction", extraction_stale_after=STALE
        )
        await session.rollback()
    async with factory() as session:
        claimed = await PaperRepository(session).claim_for_extraction(paper.id, owner, stale_after=STALE)
        await session.rollback()
    assert (outcome.status == "created") == (claimed is not None)
    if claimed is None:
        assert outcome.status == "paper_busy"


@pytest.mark.parametrize(("first", "second", "expected"), [
    ("embedding", "embedding", "existing"),
    ("embedding", "extraction", "job_conflict"),
    ("extraction", "embedding", "job_conflict"),
])
async def test_concurrent_submissions_create_exactly_one_job(factory: Factory, first: str, second: str, expected: str) -> None:
    owner, paper = await owner_with_paper(factory, f"race-{first}-{second}@example.com")
    async with factory() as session_a:
        outcome_a = await JobRepository(session_a).submit(
            paper_id=paper.id, owner_id=owner, kind=first, extraction_stale_after=STALE
        )
        assert outcome_a.status == "created"  # inserted, NOT committed yet

        second_submit = asyncio.create_task(submit(factory, owner, paper.id, second))
        await asyncio.sleep(0.5)
        assert not second_submit.done()  # waits on the unique index entry of the uncommitted row
        await session_a.commit()
    outcome_b = await asyncio.wait_for(second_submit, timeout=10)
    assert outcome_b.status == expected and outcome_b.job.id == outcome_a.job.id
    assert await active_count(factory, paper.id) == 1


async def test_a_blocked_submission_inserts_when_the_first_rolls_back(factory: Factory) -> None:
    owner, paper = await owner_with_paper(factory, "rollback@example.com")
    async with factory() as session_a:
        assert (await JobRepository(session_a).submit(
            paper_id=paper.id, owner_id=owner, kind="extraction", extraction_stale_after=STALE
        )).status == "created"
        second_submit = asyncio.create_task(submit(factory, owner, paper.id, "embedding"))
        await asyncio.sleep(0.5)
        assert not second_submit.done()
        await session_a.rollback()
    outcome_b = await asyncio.wait_for(second_submit, timeout=10)
    assert outcome_b.status == "created" and outcome_b.job.kind == "embedding"
    assert await active_count(factory, paper.id) == 1


async def test_the_unique_index_itself_rejects_a_second_active_row(factory: Factory) -> None:
    owner, paper = await owner_with_paper(factory, "index@example.com")
    insert = ("INSERT INTO processing_jobs (paper_id, workspace_id, kind, status, finished_at, error_code) "
              "VALUES (:p, :w, :k, :s, :f, :e)")
    await sql(factory, insert, p=paper.id, w=paper.workspace_id, k="extraction", s="queued", f=None, e=None)
    for kind in ("extraction", "embedding"):
        with pytest.raises(IntegrityError, match="uq_processing_jobs_active_paper"):
            await sql(factory, insert, p=paper.id, w=paper.workspace_id, k=kind, s="queued", f=None, e=None)
    # Terminal rows are history: any number of them may coexist with the one active job.
    for status, code in (("succeeded", None), ("failed", "conflict"), ("failed", "worker_lost")):
        await sql(factory, insert.replace(":f", "now()"), p=paper.id, w=paper.workspace_id, k="embedding", s=status, e=code)
    assert (await sql(factory, "SELECT count(*) FROM processing_jobs WHERE paper_id = :p", p=paper.id))[0][0] == 4


# --- constraints and cascade ------------------------------------------------------------------------

_BAD_ROWS = {
    "running_without_lease": "status='running', started_at=now()",
    "queued_with_lease": "lease_id=gen_random_uuid(), lease_task_id='t', lease_expires_at=now()",
    "running_partial_lease": "status='running', started_at=now(), lease_id=gen_random_uuid(), lease_task_id='t'",
    "running_without_started_at": "status='running', lease_id=gen_random_uuid(), lease_task_id='t', lease_expires_at=now()",
    "empty_task_id": "status='running', started_at=now(), lease_id=gen_random_uuid(), lease_task_id='', lease_expires_at=now()",
    "failed_without_error_code": "status='failed', finished_at=now()",
    "succeeded_with_error_code": "status='succeeded', finished_at=now(), error_code='conflict'",
    "queued_with_error_code": "error_code='conflict'",
    "succeeded_without_finished_at": "status='succeeded'",
    "queued_with_finished_at": "finished_at=now()",
    "unknown_status": "status='paused'",
    "unknown_kind": "kind='ocr'",
    "unknown_error_code": "status='failed', finished_at=now(), error_code='oops'",
    "unknown_last_error_code": "last_error_code='oops'",
    "negative_retry_count": "retry_count=-1",
    "negative_slices": "slices_completed=-1",
}


@pytest.mark.parametrize("case", list(_BAD_ROWS))
async def test_every_check_constraint_rejects_inconsistent_rows(factory: Factory, case: str) -> None:
    owner, paper = await owner_with_paper(factory, f"ck-{case}@example.com")
    new = await created(factory, owner, paper.id)
    with pytest.raises(IntegrityError):
        await sql(factory, f"UPDATE processing_jobs SET {_BAD_ROWS[case]} WHERE id = :j", j=new.id)


async def test_a_job_cannot_name_another_workspace(factory: Factory) -> None:
    owner, paper = await owner_with_paper(factory, "fk@example.com")
    _, other = await owner_with_paper(factory, "fk-other@example.com")
    with pytest.raises(IntegrityError, match="fk_processing_jobs_paper_id_workspace_id_papers"):
        await sql(factory, "INSERT INTO processing_jobs (paper_id, workspace_id, kind) VALUES (:p, :w, 'embedding')",
                  p=paper.id, w=other.workspace_id)


async def test_jobs_are_deleted_with_their_paper_and_fenced_writes_then_do_nothing(factory: Factory) -> None:
    owner, paper = await owner_with_paper(factory, "cascade@example.com")
    new = await created(factory, owner, paper.id)
    lease = await claim(factory, new.id)
    async with factory() as session:
        await PaperRepository(session).delete_owned(paper.id, owner)
        await session.commit()
    assert await job(factory, new.id) is None
    assert await tx(factory, lambda r: r.heartbeat(new.id, lease.lease_id, lease_seconds=LEASE)) is None
    assert not await tx(factory, lambda r: r.finish(new.id, lease.lease_id, status="succeeded"))
    assert await tx(factory, lambda r: r.get_execution_context(new.id)) is None
    state = await tx(factory, lambda r: r.job_state(new.id))
    assert classify_claim_miss(state, task_id="task-a", max_retries=MAX).reason == "missing"


# --- reads: ownership and the worker's execution context ---------------------------------------------


async def test_reads_are_owner_scoped(factory: Factory) -> None:
    owner, paper = await owner_with_paper(factory, "reader@example.com")
    stranger, _ = await owner_with_paper(factory, "peeker@example.com")
    new = await created(factory, owner, paper.id)
    assert (await tx(factory, lambda r: r.get_owned(new.id, owner))).id == new.id
    assert (await tx(factory, lambda r: r.active_for_paper_owned(paper.id, owner))).id == new.id
    items, total = await tx(factory, lambda r: r.list_for_paper_owned(paper.id, owner, limit=10, offset=0))
    assert ([j.id for j in items], total) == ([new.id], 1)
    assert await tx(factory, lambda r: r.get_owned(new.id, stranger)) is None
    assert await tx(factory, lambda r: r.active_for_paper_owned(paper.id, stranger)) is None
    assert await tx(factory, lambda r: r.list_for_paper_owned(paper.id, stranger, limit=10, offset=0)) == ([], 0)


async def test_list_is_newest_first_and_filterable_by_kind(factory: Factory) -> None:
    owner, paper = await owner_with_paper(factory, "history@example.com")
    ids = []
    for kind in ("extraction", "embedding", "extraction"):
        new = await created(factory, owner, paper.id, kind)
        lease = await claim(factory, new.id)
        await tx(factory, lambda r, n=new, le=lease: r.finish(n.id, le.lease_id, status="succeeded"))
        ids.append(new.id)
    items, total = await tx(factory, lambda r: r.list_for_paper_owned(paper.id, owner, limit=10, offset=0))
    assert ([j.id for j in items], total) == (ids[::-1], 3)
    items, total = await tx(factory, lambda r: r.list_for_paper_owned(paper.id, owner, limit=10, offset=0, kind="embedding"))
    assert ([j.id for j in items], total) == ([ids[1]], 1)


async def test_execution_context_reads_the_owner_from_the_database(factory: Factory) -> None:
    owner, paper = await owner_with_paper(factory, "ctx@example.com")
    new = await created(factory, owner, paper.id)
    context = await tx(factory, lambda r: r.get_execution_context(new.id))
    assert (context.job.id, context.job.paper_id, context.owner_id) == (new.id, paper.id, owner)
    assert await tx(factory, lambda r: r.get_execution_context(uuid.uuid4())) is None


# --- dispatch state ---------------------------------------------------------------------------------


async def test_mark_dispatched_once_and_only_while_queued(factory: Factory) -> None:
    owner, paper = await owner_with_paper(factory, "disp@example.com")
    new = await created(factory, owner, paper.id)
    assert await tx(factory, lambda r: r.mark_dispatched(new.id))
    first = (await job(factory, new.id)).dispatched_at
    assert first is not None
    assert not await tx(factory, lambda r: r.mark_dispatched(new.id))  # idempotent: already confirmed
    assert (await job(factory, new.id)).dispatched_at == first
    assert not await tx(factory, lambda r: r.mark_dispatch_failed(new.id))  # confirmed: never failed later


async def test_dispatch_failure_frees_the_slot_only_while_unconfirmed(factory: Factory) -> None:
    owner, paper = await owner_with_paper(factory, "dfail@example.com")
    new = await created(factory, owner, paper.id, "embedding")
    assert await tx(factory, lambda r: r.mark_dispatch_failed(new.id))
    stored = await job(factory, new.id)
    assert (stored.status, stored.error_code) == ("failed", "dispatch_failed") and stored.finished_at is not None
    assert await active_count(factory, paper.id) == 0
    # A late message that reached the broker anyway finds a terminal job.
    assert await claim(factory, new.id) is None
    state = await tx(factory, lambda r: r.job_state(new.id))
    assert classify_claim_miss(state, task_id="task-a", max_retries=MAX).reason == "terminal"
    assert not await tx(factory, lambda r: r.mark_dispatched(new.id))


# --- lease: claim, heartbeat, fencing, takeover ---------------------------------------------------------


async def test_claim_takes_a_lease_and_a_second_claim_cannot(factory: Factory) -> None:
    owner, paper = await owner_with_paper(factory, "claim@example.com")
    new = await created(factory, owner, paper.id)
    lease = await claim(factory, new.id, "task-a")
    assert (lease.job_id, lease.kind, lease.paper_id, lease.task_id, lease.retry_count) == (new.id, "extraction", paper.id, "task-a", 0)
    stored = await job(factory, new.id)
    assert (stored.status, stored.lease_id, stored.lease_task_id) == ("running", lease.lease_id, "task-a")
    assert stored.started_at is not None and stored.lease_expires_at == lease.expires_at
    assert 55 < await seconds_from_now(factory, new.id, "lease_expires_at") <= LEASE

    # Same message again (an earlier attempt still holds it) -> wait for the lease, never acknowledge.
    assert await claim(factory, new.id, "task-a") is None
    state = await tx(factory, lambda r: r.job_state(new.id))
    miss = classify_claim_miss(state, task_id="task-a", max_retries=MAX)
    assert miss.reason == "own_live_lease" and miss.retry_in_seconds > 50
    # Another message (a duplicate) -> the live owner keeps the job.
    assert await claim(factory, new.id, "task-b") is None
    assert classify_claim_miss(state, task_id="task-b", max_retries=MAX).reason == "foreign_live_lease"
    assert (await job(factory, new.id)).lease_id == lease.lease_id  # untouched


async def test_heartbeat_renews_only_my_lease(factory: Factory) -> None:
    owner, paper = await owner_with_paper(factory, "hb@example.com")
    new = await created(factory, owner, paper.id)
    lease = await claim(factory, new.id)
    await sql(factory, "UPDATE processing_jobs SET lease_expires_at = now() + interval '5 seconds' WHERE id = :j", j=new.id)
    renewed = await tx(factory, lambda r: r.heartbeat(new.id, lease.lease_id, lease_seconds=LEASE))
    assert renewed is not None and await seconds_from_now(factory, new.id, "lease_expires_at") > 55
    assert await tx(factory, lambda r: r.heartbeat(new.id, uuid.uuid4(), lease_seconds=LEASE)) is None


async def test_an_expired_lease_is_taken_over_and_the_old_execution_is_fenced_out(factory: Factory) -> None:
    owner, paper = await owner_with_paper(factory, "takeover@example.com")
    new = await created(factory, owner, paper.id, "embedding")
    old = await claim(factory, new.id, "task-a")
    await expire_lease(factory, new.id)

    state = await tx(factory, lambda r: r.job_state(new.id))
    assert classify_claim_miss(state, task_id="task-a", max_retries=MAX).reason == "claimable"
    fresh = await claim(factory, new.id, "task-b")
    assert fresh is not None and fresh.lease_id != old.lease_id and fresh.retry_count == 1
    stored = await job(factory, new.id)
    assert (stored.status, stored.lease_task_id, stored.last_error_code) == ("running", "task-b", "worker_lost")

    # Every write of the old execution matches nothing now.
    assert await tx(factory, lambda r: r.heartbeat(new.id, old.lease_id, lease_seconds=LEASE)) is None
    assert await tx(factory, lambda r: r.release_for_retry(
        new.id, old.lease_id, countdown_seconds=1, error_code="database_error", max_retries=MAX)) is None
    assert not await tx(factory, lambda r: r.continue_slice(new.id, old.lease_id, result={"x": 1}))
    assert not await tx(factory, lambda r: r.finish(new.id, old.lease_id, status="succeeded"))
    stored = await job(factory, new.id)
    assert (stored.status, stored.lease_id, stored.result) == ("running", fresh.lease_id, None)
    assert await tx(factory, lambda r: r.finish(new.id, fresh.lease_id, status="succeeded", result={"embedded": 1}))


async def test_a_live_lease_is_never_taken_over(factory: Factory) -> None:
    owner, paper = await owner_with_paper(factory, "live@example.com")
    new = await created(factory, owner, paper.id)
    lease = await claim(factory, new.id, "task-a")
    for task in ("task-a", "task-b"):
        assert await claim(factory, new.id, task) is None
    assert await tx(factory, lambda r: r.fail_exhausted(new.id, max_retries=1)) is None  # even at a cap of 1
    assert (await job(factory, new.id)).lease_id == lease.lease_id


# --- retries, the cap, slices, terminal states ----------------------------------------------------------


async def test_release_for_retry_requeues_with_a_countdown(factory: Factory) -> None:
    owner, paper = await owner_with_paper(factory, "retry@example.com")
    new = await created(factory, owner, paper.id)
    lease = await claim(factory, new.id)
    outcome = await tx(factory, lambda r: r.release_for_retry(
        new.id, lease.lease_id, countdown_seconds=30, error_code="database_error", max_retries=MAX))
    assert outcome == "requeued"
    stored = await job(factory, new.id)
    assert (stored.status, stored.retry_count, stored.last_error_code, stored.error_code) == ("queued", 1, "database_error", None)
    assert (stored.lease_id, stored.lease_task_id, stored.lease_expires_at, stored.finished_at) == (None, None, None, None)
    assert stored.dispatched_at is not None  # the Celery retry message is published right after
    assert 25 < await seconds_from_now(factory, new.id, "next_attempt_at") <= 30
    assert await active_count(factory, paper.id) == 1  # the paper stays reserved
    again = await claim(factory, new.id, "task-a")  # self.retry() keeps the task id
    assert again is not None and again.lease_id != lease.lease_id and again.retry_count == 1


async def test_the_retry_cap_marks_the_job_failed_and_frees_the_slot(factory: Factory) -> None:
    owner, paper = await owner_with_paper(factory, "cap@example.com")
    new = await created(factory, owner, paper.id)
    for attempt in range(1, MAX + 1):
        lease = await claim(factory, new.id)
        assert lease is not None
        outcome = await tx(factory, lambda r, le=lease: r.release_for_retry(
            new.id, le.lease_id, countdown_seconds=0, error_code="paper_busy", max_retries=MAX))
        assert outcome == ("exhausted" if attempt == MAX else "requeued")
    stored = await job(factory, new.id)
    assert (stored.status, stored.error_code, stored.last_error_code, stored.retry_count) == ("failed", "retries_exhausted", "paper_busy", MAX)
    assert stored.finished_at is not None and stored.lease_id is None
    assert await active_count(factory, paper.id) == 0
    assert await claim(factory, new.id) is None


async def test_capped_jobs_are_failed_by_fail_exhausted(factory: Factory) -> None:
    owner, paper = await owner_with_paper(factory, "capq@example.com")
    queued_job = await created(factory, owner, paper.id)
    await sql(factory, "UPDATE processing_jobs SET retry_count = :n WHERE id = :j", n=MAX, j=queued_job.id)
    assert await claim(factory, queued_job.id) is None
    state = await tx(factory, lambda r: r.job_state(queued_job.id))
    assert classify_claim_miss(state, task_id="task-a", max_retries=MAX).reason == "exhausted"
    assert await tx(factory, lambda r: r.fail_exhausted(queued_job.id, max_retries=MAX)) == "retries_exhausted"

    (other,) = await more_papers(factory, paper, 1)
    running_job = await created(factory, owner, other.id)
    await claim(factory, running_job.id)
    await sql(factory, "UPDATE processing_jobs SET retry_count = :n WHERE id = :j", n=MAX - 1, j=running_job.id)
    await expire_lease(factory, running_job.id)
    assert await claim(factory, running_job.id, "task-b") is None  # takeover would reach the cap
    state = await tx(factory, lambda r: r.job_state(running_job.id))
    assert classify_claim_miss(state, task_id="task-b", max_retries=MAX).reason == "exhausted"
    assert await tx(factory, lambda r: r.fail_exhausted(running_job.id, max_retries=MAX)) == "worker_lost"
    stored = await job(factory, running_job.id)
    assert (stored.status, stored.retry_count, stored.lease_id) == ("failed", MAX, None)
    assert await tx(factory, lambda r: r.fail_exhausted(running_job.id, max_retries=MAX)) is None  # terminal: no-op


async def test_continue_slice_keeps_the_paper_reserved_between_slices(factory: Factory) -> None:
    owner, paper = await owner_with_paper(factory, "slice@example.com")
    new = await created(factory, owner, paper.id, "embedding")
    lease = await claim(factory, new.id)
    await tx(factory, lambda r: r.release_for_retry(
        new.id, lease.lease_id, countdown_seconds=0, error_code="database_error", max_retries=MAX))
    lease = await claim(factory, new.id)
    assert lease.retry_count == 1
    assert await tx(factory, lambda r: r.continue_slice(new.id, lease.lease_id, result={"embedded": 16}))
    stored = await job(factory, new.id)
    assert (stored.status, stored.slices_completed, stored.retry_count, stored.last_error_code) == ("queued", 1, 0, None)
    assert (stored.dispatched_at, stored.lease_id, stored.result) == (None, None, {"embedded": 16})
    assert abs(await seconds_from_now(factory, new.id, "next_attempt_at")) < 5
    # Between slices the paper is still reserved: extraction cannot slip in.
    assert (await submit(factory, owner, paper.id, "extraction")).status == "job_conflict"
    last = await claim(factory, new.id)
    assert await tx(factory, lambda r: r.finish(
        new.id, last.lease_id, status="succeeded", result={"embedded": 20}, count_slice=True))
    stored = await job(factory, new.id)
    assert (stored.status, stored.slices_completed, stored.result) == ("succeeded", 2, {"embedded": 20})


@pytest.mark.parametrize(("status", "code"), [("succeeded", None), ("failed", "paper_changed"), ("failed", "model_unavailable")])
async def test_terminal_states_are_final(factory: Factory, status: str, code: str | None) -> None:
    owner, paper = await owner_with_paper(factory, f"final-{status}-{code}@example.com")
    new = await created(factory, owner, paper.id, "embedding")
    lease = await claim(factory, new.id)
    assert await tx(factory, lambda r: r.finish(new.id, lease.lease_id, status=status, error_code=code))
    stored = await job(factory, new.id)
    assert (stored.status, stored.error_code, stored.lease_id) == (status, code, None) and stored.finished_at is not None
    # Nothing moves a terminal job again.
    assert await claim(factory, new.id) is None
    assert not await tx(factory, lambda r: r.finish(new.id, lease.lease_id, status="succeeded"))
    assert not await tx(factory, lambda r: r.mark_dispatched(new.id))
    assert not await tx(factory, lambda r: r.mark_dispatch_failed(new.id))
    assert await tx(factory, lambda r: r.fail_exhausted(new.id, max_retries=1)) is None
    recovered = await tx(factory, lambda r: r.recover(
        dispatch_grace=timedelta(0), requeue_grace=timedelta(0), max_retries=MAX, job_id=new.id))
    assert (recovered.to_dispatch, recovered.failed) == ([], [])
    assert (await job(factory, new.id)).status == status


# --- recovery (no Beat) ---------------------------------------------------------------------------------


async def _recover(factory: Factory, **kwargs: Any):
    return await tx(factory, lambda r: r.recover(
        dispatch_grace=DISPATCH_GRACE, requeue_grace=REQUEUE_GRACE, max_retries=MAX, **kwargs))


async def test_recovery_finds_every_job_no_worker_would_pick_up(factory: Factory) -> None:
    owner, paper = await owner_with_paper(factory, "recover@example.com")
    papers = [paper, *await more_papers(factory, paper, 8)]
    jobs = {}
    for name, p in zip(("undispatched", "undispatched_fresh", "lost", "dispatched_fresh", "expired",
                        "expired_capped", "queued_capped", "live", "terminal"), papers, strict=True):
        jobs[name] = (await created(factory, owner, p.id)).id
    ago = "UPDATE processing_jobs SET next_attempt_at = now() - CAST(:age AS interval) WHERE id = :j"
    # A: the API died between COMMIT and publish.
    await sql(factory, ago, age=timedelta(minutes=1), j=jobs["undispatched"])
    # B: published, never picked up.
    for name in ("lost", "dispatched_fresh"):
        await tx(factory, lambda r, n=name: r.mark_dispatched(jobs[n]))
    await sql(factory, ago, age=timedelta(minutes=30), j=jobs["lost"])
    # C: the execution died.
    for name in ("expired", "expired_capped", "live", "terminal"):
        await claim(factory, jobs[name])
    await sql(factory, "UPDATE processing_jobs SET retry_count = :n WHERE id = :j", n=MAX - 1, j=jobs["expired_capped"])
    for name in ("expired", "expired_capped"):
        await expire_lease(factory, jobs[name])
    # D: queued at the cap.
    await sql(factory, "UPDATE processing_jobs SET retry_count = :n WHERE id = :j", n=MAX, j=jobs["queued_capped"])
    terminal_lease = (await job(factory, jobs["terminal"])).lease_id
    await tx(factory, lambda r: r.finish(jobs["terminal"], terminal_lease, status="succeeded"))

    result = await _recover(factory)
    assert set(result.to_dispatch) == {jobs["undispatched"], jobs["lost"], jobs["expired"]}
    assert set(result.failed) == {(jobs["expired_capped"], "worker_lost"), (jobs["queued_capped"], "retries_exhausted")}

    for name in ("undispatched", "lost", "expired"):
        stored = await job(factory, jobs[name])
        assert (stored.status, stored.dispatched_at, stored.lease_id) == ("queued", None, None)
        assert abs(await seconds_from_now(factory, jobs[name], "next_attempt_at")) < 5
    expired = await job(factory, jobs["expired"])
    assert (expired.retry_count, expired.last_error_code) == (1, "worker_lost")
    assert (await job(factory, jobs["live"])).status == "running"
    assert (await job(factory, jobs["undispatched_fresh"])).status == "queued"
    assert (await job(factory, jobs["dispatched_fresh"])).dispatched_at is not None
    capped = await job(factory, jobs["expired_capped"])
    assert (capped.status, capped.retry_count, capped.lease_id) == ("failed", MAX, None)

    # Right after a recovery, the same jobs are not picked again (within the dispatch grace).
    assert (await _recover(factory)).to_dispatch == []
    # The caller publishes, then confirms; a confirmed job is a normal queued job again.
    for job_id in result.to_dispatch:
        assert await tx(factory, lambda r, j=job_id: r.mark_dispatched(j))
    assert await claim(factory, jobs["expired"], "task-new") is not None


async def test_recovery_can_be_scoped_to_one_job(factory: Factory) -> None:
    owner, paper = await owner_with_paper(factory, "scope@example.com")
    first, second = [(await created(factory, owner, p.id)).id for p in (paper, *await more_papers(factory, paper, 1))]
    await sql(factory, "UPDATE processing_jobs SET next_attempt_at = now() - interval '1 hour'")
    assert (await _recover(factory, job_id=second)).to_dispatch == [second]
    assert (await _recover(factory)).to_dispatch == [first]


async def test_recovery_skips_rows_locked_by_another_transaction(factory: Factory) -> None:
    owner, paper = await owner_with_paper(factory, "locked@example.com")
    new = await created(factory, owner, paper.id)
    await sql(factory, "UPDATE processing_jobs SET next_attempt_at = now() - interval '1 hour' WHERE id = :j", j=new.id)
    async with factory() as holder:
        await holder.execute(text("SELECT id FROM processing_jobs WHERE id = :j FOR UPDATE"), {"j": new.id})
        assert (await asyncio.wait_for(_recover(factory), timeout=10)).to_dispatch == []  # skipped, not blocked
        await holder.rollback()
    assert (await _recover(factory)).to_dispatch == [new.id]


async def test_recovery_never_creates_jobs_or_touches_papers(factory: Factory) -> None:
    owner, paper = await owner_with_paper(factory, "untouched@example.com")
    idle = await more_papers(factory, paper, 3)  # papers without jobs stay without jobs
    new = await created(factory, owner, paper.id)
    await claim(factory, new.id)
    await expire_lease(factory, new.id)
    papers_sql = "SELECT p::text FROM papers p ORDER BY id"
    before = await sql(factory, papers_sql)
    result = await _recover(factory)
    assert result.to_dispatch == [new.id]
    assert await sql(factory, papers_sql) == before
    assert (await sql(factory, "SELECT count(*) FROM processing_jobs"))[0][0] == 1
    for p in idle:
        assert await active_count(factory, p.id) == 0
