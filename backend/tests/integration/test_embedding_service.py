"""EmbeddingService.run_for_paper (Day 7, Phase E1) on the real test database.

The model is the deterministic FakeEmbeddingProvider; everything else is real: the session
factory, the repository guards, PostgreSQL transactions. Repository and provider internals are
covered by their own tests; these tests check the COORDINATOR: scope, batching, transactions,
worker threads and the result summary.
"""

import asyncio
import dataclasses
import hashlib
import logging
import threading
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from sqlalchemy import delete, func, select, text, update
from sqlalchemy.engine import URL
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.config import Settings
from app.core.exceptions import ConflictError, NotFoundError
from app.models import Paper, PaperChunk, PaperChunkEmbedding, User, Workspace
from app.repositories.embedding_repository import EmbeddingRecord, EmbeddingRepository, input_sha256
from app.services.embedding_provider import (
    BGE_SMALL_EN_V1_5,
    EmbeddingInferenceError,
    EmbeddingModelUnavailable,
    EmbeddingProviderHolder,
)
from app.services.embedding_service import EmbeddingBatchCounts, EmbeddingProgress, EmbeddingService
from tests.fake_embeddings import FakeEmbeddingProvider

CONFIG = BGE_SMALL_EN_V1_5.config_key
APP_NAME = "synthora-e1-coordinator-test"


@pytest.fixture
async def factory(test_db_url: URL) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    # A real pool (not NullPool): connections stay open between transactions, so the "no
    # transaction during inference" test sees idle pooled connections, as in production.
    engine = create_async_engine(test_db_url, connect_args={"server_settings": {"application_name": APP_NAME}})
    try:
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()


@pytest.fixture
async def db(test_db_url: URL) -> AsyncIterator[AsyncSession]:
    """Seeding and assertions, on a separate engine."""
    engine = create_async_engine(test_db_url, poolclass=NullPool)
    async with async_sessionmaker(engine, expire_on_commit=False)() as session:
        yield session
    await engine.dispose()


def _holder(provider=None, *, calls: list | None = None, error: Exception | None = None) -> EmbeddingProviderHolder:
    def loader():
        if calls is not None:
            calls.append(threading.current_thread())
        if error is not None:
            raise error
        return provider or FakeEmbeddingProvider()

    return EmbeddingProviderHolder(loader, spec=BGE_SMALL_EN_V1_5, model_dir=Path("unused"))


async def _paper(
    db: AsyncSession,
    texts: list[str],
    *,
    email: str = "o@example.com",
    status: str = "processed",
    indexes: list[int] | None = None,
    paper_id: uuid.UUID | None = None,
):
    user = (await db.execute(select(User).where(User.email == email))).scalar_one_or_none()
    if user is None:
        user = User(email=email, hashed_password="x")
        db.add(user)
        await db.flush()
        db.add(Workspace(owner_id=user.id, name="WS"))
        await db.flush()
    ws = (await db.execute(select(Workspace).where(Workspace.owner_id == user.id))).scalar_one()
    paper = Paper(
        id=paper_id or uuid.uuid4(), workspace_id=ws.id, original_filename="p.pdf",
        storage_key=f"papers/{uuid.uuid4()}.pdf",
        sha256=hashlib.sha256(uuid.uuid4().bytes).hexdigest(), file_size_bytes=10, status=status,
    )
    db.add(paper)
    await db.flush()
    chunks = [
        PaperChunk(paper_id=paper.id, workspace_id=ws.id, chunk_index=i, text=t, token_count=max(1, len(t.split())),
                   token_count_method="word_proxy", page_start=1, page_end=1)
        for i, t in zip(indexes or range(len(texts)), texts, strict=True)
    ]
    db.add_all(chunks)
    await db.commit()
    return user.id, paper.id, [c.id for c in chunks]


def _on_loop(loop: asyncio.AbstractEventLoop, coro):
    """Run a coroutine on the test's event loop from the model's worker thread. Fails fast
    (instead of deadlocking) if the model was wrongly called on the event loop itself."""
    if threading.current_thread() is threading.main_thread():
        coro.close()
        raise AssertionError("the model ran on the event loop thread")
    return asyncio.run_coroutine_threadsafe(coro, loop).result(timeout=30)


async def _rows(db: AsyncSession) -> dict[uuid.UUID, tuple]:
    db.expunge_all()
    rows = await db.execute(
        select(PaperChunkEmbedding.chunk_id, PaperChunkEmbedding.status, PaperChunkEmbedding.reason,
               PaperChunkEmbedding.embedding, PaperChunkEmbedding.updated_at)
    )
    return {r[0]: tuple(r[1:]) for r in rows}


async def _chunk_state(db: AsyncSession) -> list[tuple]:
    rows = await db.execute(select(PaperChunk.id, PaperChunk.text, PaperChunk.updated_at).order_by(PaperChunk.id))
    return [tuple(r) for r in rows]


# --- 1, 2, 3: batches, pagination, nothing to do ---------------------------------------------------


async def test_one_batch_is_embedded_committed_and_summarised(db, factory) -> None:
    owner, paper, chunk_ids = await _paper(db, ["alpha beta", "gamma delta", "   ", "w " * 600])
    before = await _chunk_state(db)

    result = await EmbeddingService(factory, _holder(), batch_size=16).run_for_paper(paper, owner)

    assert (result.discovered, result.embedded, result.skipped, result.failed) == (4, 2, 2, 0)
    assert (result.already_embedded, result.vanished, result.batches_processed) == (0, 0, 1)
    assert (result.stopped_reason, result.remaining_pending, result.error) == ("completed", 0, None)
    assert result.embedding_config == CONFIG and result.paper_id == paper
    rows = await _rows(db)
    assert [rows[c][:2] for c in chunk_ids] == [
        ("embedded", None), ("embedded", None), ("skipped", "empty"), ("skipped", "too_long")
    ]
    assert await _chunk_state(db) == before  # paper_chunks untouched (text and updated_at)


async def test_multiple_batches_follow_the_keyset_cursor(db, factory) -> None:
    owner, paper, chunk_ids = await _paper(db, [f"chunk number {i}" for i in range(7)])
    provider = FakeEmbeddingProvider()

    result = await EmbeddingService(factory, _holder(provider), batch_size=3).run_for_paper(paper, owner)

    assert (result.discovered, result.embedded, result.batches_processed) == (7, 7, 3)
    assert [len(call) for call in provider.calls] == [3, 3, 1]  # never more than one batch in memory
    assert [t for call in provider.calls for t in call] == [f"chunk number {i}" for i in range(7)]  # in order
    assert set(await _rows(db)) == set(chunk_ids)


async def test_no_pending_chunks_does_not_load_the_model(db, factory) -> None:
    owner, paper, _ = await _paper(db, [])
    calls: list = []
    result = await EmbeddingService(factory, _holder(calls=calls), batch_size=4).run_for_paper(paper, owner)
    assert (result.discovered, result.batches_processed, result.stopped_reason) == (0, 0, "completed")
    assert result.remaining_pending == 0
    assert calls == []


async def test_batch_limit_stops_early_and_reports_what_is_left(db, factory) -> None:
    owner, paper, _ = await _paper(db, [f"c {i}" for i in range(5)])
    result = await EmbeddingService(factory, _holder(), batch_size=2).run_for_paper(paper, owner, max_batches=1)
    assert (result.embedded, result.batches_processed, result.stopped_reason) == (2, 1, "batch_limit")
    assert result.remaining_pending == 3
    again = await EmbeddingService(factory, _holder(), batch_size=2).run_for_paper(paper, owner)  # resumes
    assert (again.discovered, again.embedded, again.remaining_pending) == (3, 3, 0)


async def test_failed_chunk_is_recorded_once_per_run_and_retried_by_the_next_run(db, factory) -> None:
    owner, paper, chunk_ids = await _paper(db, ["good one", "poison chunk", "good two"])
    poison = FakeEmbeddingProvider(
        fail=lambda texts: EmbeddingInferenceError("model_error", "x") if any("poison" in t for t in texts) else None
    )
    # A failed chunk must not be read again in the same run (no retry loop): bounded by a timeout.
    first = await asyncio.wait_for(
        EmbeddingService(factory, _holder(poison), batch_size=2).run_for_paper(paper, owner), timeout=30
    )
    assert (first.embedded, first.failed, first.batches_processed, first.remaining_pending) == (2, 1, 2, 1)

    healed = await EmbeddingService(factory, _holder(), batch_size=2).run_for_paper(paper, owner)
    assert (healed.discovered, healed.embedded, healed.remaining_pending) == (1, 1, 0)
    assert (await _rows(db))[chunk_ids[1]][:2] == ("embedded", None)


# --- 4: model unavailable ------------------------------------------------------------------------


async def test_model_unavailable_stops_cleanly_without_recording_failures(db, factory) -> None:
    owner, paper, _ = await _paper(db, ["alpha", "beta"])
    holder = _holder(error=EmbeddingModelUnavailable("model_files_missing", "model files not found"))

    result = await EmbeddingService(factory, holder, batch_size=8).run_for_paper(paper, owner)

    assert (result.stopped_reason, result.batches_processed, result.embedded, result.failed) == (
        "model_unavailable", 0, 0, 0
    )
    assert (result.error.stage, result.error.code) == ("model", "model_files_missing")
    assert result.remaining_pending == 2
    assert await _rows(db) == {}  # never turned into 'failed' rows


async def test_model_lost_during_inference_is_also_a_clean_stop(db, factory) -> None:
    owner, paper, _ = await _paper(db, ["alpha"])
    provider = FakeEmbeddingProvider(fail=lambda texts: EmbeddingModelUnavailable("runtime_missing", "gone"))
    result = await EmbeddingService(factory, _holder(provider), batch_size=8).run_for_paper(paper, owner)
    assert (result.stopped_reason, result.error.code, result.failed) == ("model_unavailable", "runtime_missing", 0)
    assert await _rows(db) == {}


# --- 5, 6: database failure rolls back only the current batch -------------------------------------


async def test_database_failure_rolls_back_the_current_batch_and_keeps_earlier_ones(db, factory, monkeypatch) -> None:
    owner, paper, chunk_ids = await _paper(db, [f"chunk {i}" for i in range(4)])
    real_save_one = EmbeddingRepository._save_one
    writes = []

    async def flaky_save_one(self, config, record):
        writes.append(record.chunk_id)
        written = await real_save_one(self, config, record)  # the row IS inserted in the transaction...
        if len(writes) == 3:  # ...then the 2nd batch fails after its first insert
            # Driver errors carry the SQL parameters (here: chunk text) in str(exc).
            raise OperationalError("INSERT ...", {"text": "chunk 2 SECRET TEXT"}, Exception("connection reset"))
        return written

    monkeypatch.setattr(EmbeddingRepository, "_save_one", flaky_save_one)
    result = await EmbeddingService(factory, _holder(), batch_size=2).run_for_paper(paper, owner)

    assert (result.stopped_reason, result.error.stage, result.error.code) == (
        "database_error", "write", "OperationalError"
    )
    assert (result.batches_processed, result.embedded, result.discovered) == (1, 2, 4)  # only COMMITTED work counts
    rows = await _rows(db)
    assert set(rows) == set(chunk_ids[:2])  # batch 1 committed; batch 2's inserted row was rolled back
    assert result.remaining_pending == 2
    assert "SECRET" not in result.error.message and "SECRET" not in result.error.code  # no chunk text

    monkeypatch.setattr(EmbeddingRepository, "_save_one", real_save_one)
    retry = await EmbeddingService(factory, _holder(), batch_size=2).run_for_paper(paper, owner)
    assert (retry.discovered, retry.embedded, retry.remaining_pending) == (2, 2, 0)


async def test_database_failure_while_reading_stops_the_run(db, factory, monkeypatch) -> None:
    owner, paper, _ = await _paper(db, ["a", "b", "c"])
    real = EmbeddingRepository.pending_batch
    calls = []

    async def flaky_pending(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise OperationalError("SELECT ...", {}, Exception("server closed the connection"))
        return await real(self, *args, **kwargs)

    monkeypatch.setattr(EmbeddingRepository, "pending_batch", flaky_pending)
    result = await EmbeddingService(factory, _holder(), batch_size=2).run_for_paper(paper, owner)
    assert (result.stopped_reason, result.error.stage, result.batches_processed, result.embedded) == (
        "database_error", "read", 1, 2
    )


async def test_invalid_record_is_rejected_before_anything_is_written(db, factory) -> None:
    owner, paper, _ = await _paper(db, ["alpha", "beta"])
    provider = FakeEmbeddingProvider(vectors=lambda texts: [[0.1] * 383 for _ in texts])  # wrong dimension
    with pytest.raises(ValueError, match="383 dimensions"):
        await EmbeddingService(factory, _holder(provider), batch_size=8).run_for_paper(paper, owner)
    assert await _rows(db) == {}


# --- 7: existing embeddings are never overwritten -------------------------------------------------


async def test_existing_embeddings_are_neither_reprocessed_nor_overwritten(db, factory) -> None:
    owner, paper, chunk_ids = await _paper(db, ["kept as is", "new one"])
    await EmbeddingRepository(db).save_results(
        CONFIG, [EmbeddingRecord(chunk_ids[0], "embedded", None, [0.05] * 384, 5, input_sha256("kept as is"))]
    )
    await db.commit()
    original = (await _rows(db))[chunk_ids[0]]
    provider = FakeEmbeddingProvider()

    result = await EmbeddingService(factory, _holder(provider), batch_size=8).run_for_paper(paper, owner)

    assert (result.discovered, result.embedded, result.already_embedded) == (1, 1, 0)
    assert provider.calls == [["new one"]]  # the embedded chunk was never even read
    assert (await _rows(db))[chunk_ids[0]] == original  # vector and updated_at unchanged


async def test_embedding_written_by_someone_else_during_inference_is_kept(db, factory) -> None:
    owner, paper, chunk_ids = await _paper(db, ["contested"])

    def concurrent_writer(texts):
        async def write():
            async with factory() as session, session.begin():
                record = EmbeddingRecord(chunk_ids[0], "embedded", None, [0.07] * 384, 3, input_sha256("contested"))
                await EmbeddingRepository(session).save_results(CONFIG, [record])

        _on_loop(loop, write())
        return None

    loop = asyncio.get_running_loop()
    provider = FakeEmbeddingProvider(fail=concurrent_writer)
    result = await EmbeddingService(factory, _holder(provider), batch_size=8).run_for_paper(paper, owner)

    assert (result.embedded, result.already_embedded) == (0, 1)
    assert (await _rows(db))[chunk_ids[0]][2] == pytest.approx([0.07] * 384)


async def test_chunk_replaced_during_inference_is_counted_as_vanished(db, factory) -> None:
    owner, paper, chunk_ids = await _paper(db, ["original text"])
    loop = asyncio.get_running_loop()

    def change_text(texts):
        async def change():
            async with factory() as session, session.begin():
                await session.execute(update(PaperChunk).where(PaperChunk.id == chunk_ids[0]).values(text="new"))

        _on_loop(loop, change())
        return None

    service = EmbeddingService(factory, _holder(FakeEmbeddingProvider(fail=change_text)), batch_size=8)
    result = await service.run_for_paper(paper, owner)
    assert (result.embedded, result.vanished) == (0, 1)
    assert await _rows(db) == {}


# --- 8, 10: worker threads, no open transaction during inference ----------------------------------


async def test_model_loading_and_inference_run_outside_the_event_loop(db, factory) -> None:
    owner, paper, _ = await _paper(db, ["alpha"])
    loop_thread = threading.current_thread()
    load_threads: list = []
    seen = {}

    def observe(texts):
        seen["thread"] = threading.current_thread()
        try:
            asyncio.get_running_loop()
            seen["loop"] = True
        except RuntimeError:
            seen["loop"] = False
        return None

    holder = _holder(FakeEmbeddingProvider(fail=observe), calls=load_threads)
    await EmbeddingService(factory, holder, batch_size=8).run_for_paper(paper, owner)

    assert load_threads and load_threads[0] is not loop_thread
    assert seen["thread"] is not loop_thread and seen["loop"] is False


async def test_no_transaction_is_open_while_the_model_runs(db, factory, test_db_url) -> None:
    owner, paper, _ = await _paper(db, ["alpha", "beta", "gamma"])
    loop = asyncio.get_running_loop()
    states: list[list[str]] = []

    def inspect_connections(texts):
        async def query():
            probe = create_async_engine(test_db_url, poolclass=NullPool)
            try:
                async with probe.connect() as conn:
                    rows = await conn.execute(
                        text("SELECT state FROM pg_stat_activity WHERE application_name = :name"), {"name": APP_NAME}
                    )
                    return [r[0] for r in rows]
            finally:
                await probe.dispose()

        states.append(_on_loop(loop, query()))
        return None

    provider = FakeEmbeddingProvider(fail=inspect_connections)
    result = await EmbeddingService(factory, _holder(provider), batch_size=2).run_for_paper(paper, owner)

    assert result.batches_processed == 2 and len(states) == 2
    for observed in states:
        assert observed  # the coordinator's pooled connection exists...
        assert set(observed) == {"idle"}  # ...but is idle: not 'idle in transaction', not 'active'


# --- 9: scope ---------------------------------------------------------------------------------------


async def test_scope_is_always_owner_and_paper(db, factory) -> None:
    owner, paper, _ = await _paper(db, ["mine"])
    _, other_paper_same_owner, other_chunks = await _paper(db, ["same owner, other paper"])
    stranger, strangers_paper, stranger_chunks = await _paper(db, ["theirs"], email="s@example.com")

    with pytest.raises(NotFoundError):
        await EmbeddingService(factory, _holder(), batch_size=8).run_for_paper(strangers_paper, owner)
    with pytest.raises(NotFoundError):
        await EmbeddingService(factory, _holder(), batch_size=8).run_for_paper(uuid.uuid4(), owner)

    result = await EmbeddingService(factory, _holder(), batch_size=8).run_for_paper(paper, owner)
    assert result.embedded == 1
    rows = await _rows(db)
    assert not set(rows) & set(other_chunks) and not set(rows) & set(stranger_chunks)


@pytest.mark.parametrize("status", ["processing", "uploaded", "failed"])
async def test_only_processed_papers_can_be_embedded(db, factory, status: str) -> None:
    owner, paper, _ = await _paper(db, [] if status != "processing" else ["being re-extracted"], status=status)
    calls: list = []
    with pytest.raises(ConflictError):
        await EmbeddingService(factory, _holder(calls=calls), batch_size=8).run_for_paper(paper, owner)
    assert calls == [] and await _rows(db) == {}


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [({"max_batches": 0}, "max_batches"), ({"paper_id": "not-a-uuid"}, "UUIDs")],
)
async def test_invalid_arguments_are_rejected(db, factory, kwargs, message) -> None:
    owner, paper, _ = await _paper(db, ["x"])
    args = {"paper_id": paper, "owner_id": owner, **kwargs}
    with pytest.raises(ValueError, match=message):
        await EmbeddingService(factory, _holder(), batch_size=8).run_for_paper(**args)


def test_batch_size_is_bounded(test_db_url) -> None:
    for bad in (0, 129):
        with pytest.raises(ValueError, match="batch_size"):
            EmbeddingService(async_sessionmaker(), _holder(), batch_size=bad)


async def test_counts_match_the_database(db, factory) -> None:
    owner, paper, _ = await _paper(db, ["a b", "", "w " * 600, "c d"])
    result = await EmbeddingService(factory, _holder(), batch_size=3).run_for_paper(paper, owner)
    by_status = dict(
        (await db.execute(select(PaperChunkEmbedding.status, func.count()).group_by(PaperChunkEmbedding.status))).all()
    )
    assert by_status == {"embedded": result.embedded, "skipped": result.skipped}


# --- E2: batch size from settings, read limits, cursor, boundaries ---------------------------------


def _settings(base: Settings, batch_size: int) -> Settings:
    return Settings.model_validate({**base.model_dump(), "embedding_batch_size": batch_size})


async def test_from_settings_uses_embedding_batch_size(db, factory, base_settings) -> None:
    owner, paper, chunk_ids = await _paper(db, [f"chunk number {i}" for i in range(5)])
    provider = FakeEmbeddingProvider()
    service = EmbeddingService.from_settings(_settings(base_settings, 2), factory, _holder(provider))

    result = await service.run_for_paper(paper, owner)

    assert [len(call) for call in provider.calls] == [2, 2, 1]
    assert (result.batches_processed, result.embedded, result.stopped_reason) == (3, 5, "completed")
    assert set(await _rows(db)) == set(chunk_ids)


def test_service_and_settings_share_the_same_batch_size_limits(base_settings) -> None:
    from pydantic import ValidationError

    from app.core.config import EMBEDDING_BATCH_SIZE_MAX, EMBEDDING_BATCH_SIZE_MIN

    assert (EMBEDDING_BATCH_SIZE_MIN, EMBEDDING_BATCH_SIZE_MAX) == (1, 128)  # the approved range, unchanged
    for ok in (EMBEDDING_BATCH_SIZE_MIN, EMBEDDING_BATCH_SIZE_MAX):
        EmbeddingService.from_settings(_settings(base_settings, ok), async_sessionmaker(), _holder())
    for bad in (EMBEDDING_BATCH_SIZE_MIN - 1, EMBEDDING_BATCH_SIZE_MAX + 1):
        with pytest.raises(ValidationError):
            _settings(base_settings, bad)
        with pytest.raises(ValueError, match="batch_size must be between 1 and 128"):
            EmbeddingService(async_sessionmaker(), _holder(), batch_size=bad)


async def test_every_read_uses_the_configured_limit_and_the_previous_batch_as_cursor(
    db, factory, base_settings, monkeypatch
) -> None:
    owner, paper, _ = await _paper(db, [f"c {i}" for i in range(5)])
    real = EmbeddingRepository.pending_batch
    reads: list[tuple[int, tuple | None, list]] = []

    async def recording_pending_batch(self, config, *, limit, after=None, paper_id=None, owner_id=None, **kwargs):
        rows = await real(self, config, limit=limit, after=after, paper_id=paper_id, owner_id=owner_id, **kwargs)
        reads.append((limit, after, [(r.paper_id, r.chunk_index) for r in rows]))
        assert (paper_id, owner_id) == (paper, owner)  # scope on every read
        assert kwargs == {"max_attempts": 3}  # E3: the retry limit is applied on every read
        return rows

    monkeypatch.setattr(EmbeddingRepository, "pending_batch", recording_pending_batch)
    result = await EmbeddingService.from_settings(_settings(base_settings, 2), factory, _holder()).run_for_paper(
        paper, owner
    )

    assert result.batches_processed == 3
    assert [limit for limit, _, _ in reads] == [2, 2, 2, 2]  # 3 batches + the final empty read
    assert reads[0][1] is None  # the first read starts at the beginning
    for (_, _, previous_rows), (_, cursor, _) in zip(reads, reads[1:], strict=False):
        assert cursor == previous_rows[-1]  # each cursor = last (paper_id, chunk_index) of the previous batch
    assert [len(rows) for _, _, rows in reads] == [2, 2, 1, 0]
    assert [key[1] for _, _, rows in reads for key in rows] == [0, 1, 2, 3, 4]


async def test_exact_multiple_of_the_batch_size_ends_without_an_extra_batch(db, factory, base_settings) -> None:
    owner, paper, _ = await _paper(db, [f"c {i}" for i in range(4)])
    provider = FakeEmbeddingProvider()
    service = EmbeddingService.from_settings(_settings(base_settings, 2), factory, _holder(provider))

    result = await service.run_for_paper(paper, owner)

    assert (result.batches_processed, result.discovered, result.embedded) == (2, 4, 4)
    assert (result.stopped_reason, result.remaining_pending) == ("completed", 0)
    assert [len(call) for call in provider.calls] == [2, 2]


async def test_gaps_in_chunk_indexes_are_paginated_without_skips_or_repeats(db, factory, base_settings) -> None:
    texts = ["index zero", "index one", "index five", "index nine"]
    owner, paper, chunk_ids = await _paper(db, texts, indexes=[0, 1, 5, 9])
    provider = FakeEmbeddingProvider()
    service = EmbeddingService.from_settings(_settings(base_settings, 2), factory, _holder(provider))

    result = await service.run_for_paper(paper, owner)

    assert provider.calls == [["index zero", "index one"], ["index five", "index nine"]]  # in order, once each
    assert (result.batches_processed, result.embedded) == (2, 4)
    rows = await _rows(db)
    assert set(rows) == set(chunk_ids) and all(rows[c][0] == "embedded" for c in chunk_ids)


# --- E3 Part A: bounded retries ---------------------------------------------------------------------


def _always_failing() -> FakeEmbeddingProvider:
    return FakeEmbeddingProvider(fail=lambda texts: EmbeddingInferenceError("model_error", "always fails"))


async def _attempts(db: AsyncSession, chunk_id: uuid.UUID) -> tuple:
    db.expunge_all()
    row = (
        await db.execute(
            select(PaperChunkEmbedding.status, PaperChunkEmbedding.reason, PaperChunkEmbedding.attempts).where(
                PaperChunkEmbedding.chunk_id == chunk_id
            )
        )
    ).one_or_none()
    return tuple(row) if row else None


async def test_three_failures_exhaust_a_chunk_and_a_fourth_run_does_not_retry_it(db, factory) -> None:
    owner, paper, (chunk,) = await _paper(db, ["always fails"])
    expected = [  # (attempts after the run, exhausted, remaining_pending)
        (1, 0, 1),
        (2, 0, 1),
        (3, 1, 0),
    ]
    for attempts, exhausted, remaining in expected:
        result = await EmbeddingService(factory, _holder(_always_failing()), batch_size=8).run_for_paper(paper, owner)
        assert (result.discovered, result.failed) == (1, 1)
        assert (result.exhausted, result.remaining_pending) == (exhausted, remaining)
        assert await _attempts(db, chunk) == ("failed", "model_error", attempts)

    fourth_provider = _always_failing()
    fourth = await EmbeddingService(factory, _holder(fourth_provider), batch_size=8).run_for_paper(paper, owner)
    assert (fourth.discovered, fourth.failed, fourth.batches_processed) == (0, 0, 0)
    assert (fourth.exhausted, fourth.remaining_pending, fourth.stopped_reason) == (1, 0, "completed")
    assert fourth_provider.calls == []  # never sent to the model again
    assert await _attempts(db, chunk) == ("failed", "model_error", 3)  # kept as 'failed', not deleted


async def test_successful_retry_before_exhaustion_becomes_embedded(db, factory) -> None:
    owner, paper, (chunk,) = await _paper(db, ["fails once"])
    await EmbeddingService(factory, _holder(_always_failing()), batch_size=8).run_for_paper(paper, owner)
    result = await EmbeddingService(factory, _holder(), batch_size=8).run_for_paper(paper, owner)
    assert (result.embedded, result.failed, result.exhausted, result.remaining_pending) == (1, 0, 0, 0)
    assert await _attempts(db, chunk) == ("embedded", None, 2)


async def test_max_attempts_one_means_no_retry(db, factory) -> None:
    owner, paper, (chunk,) = await _paper(db, ["one shot"])
    service = EmbeddingService(factory, _holder(_always_failing()), batch_size=8, max_attempts=1)
    first = await service.run_for_paper(paper, owner)
    assert (first.failed, first.exhausted, first.remaining_pending) == (1, 1, 0)

    provider = FakeEmbeddingProvider()
    second_service = EmbeddingService(factory, _holder(provider), batch_size=8, max_attempts=1)
    second = await second_service.run_for_paper(paper, owner)
    assert (second.discovered, second.embedded) == (0, 0) and provider.calls == []
    assert await _attempts(db, chunk) == ("failed", "model_error", 1)


async def test_from_settings_wires_embedding_max_attempts(db, factory, base_settings) -> None:
    owner, paper, (chunk,) = await _paper(db, ["one shot"])
    settings = Settings.model_validate({**base_settings.model_dump(), "embedding_max_attempts": 1})
    result = await EmbeddingService.from_settings(settings, factory, _holder(_always_failing())).run_for_paper(
        paper, owner
    )
    assert (result.exhausted, result.remaining_pending) == (1, 0)


def test_max_attempts_bounds_are_shared_with_settings() -> None:
    for bad in (0, 11):
        with pytest.raises(ValueError, match="max_attempts must be between 1 and 10"):
            EmbeddingService(async_sessionmaker(), _holder(), batch_size=8, max_attempts=bad)
    for ok in (1, 10):
        EmbeddingService(async_sessionmaker(), _holder(), batch_size=8, max_attempts=ok)


async def test_rolled_back_retry_does_not_increment_attempts(db, factory, monkeypatch) -> None:
    owner, paper, (chunk,) = await _paper(db, ["retry me"])
    await EmbeddingService(factory, _holder(_always_failing()), batch_size=8).run_for_paper(paper, owner)
    assert await _attempts(db, chunk) == ("failed", "model_error", 1)
    real_save_one = EmbeddingRepository._save_one

    async def save_then_fail(self, config, record):
        await real_save_one(self, config, record)  # the +1 happens inside the transaction...
        raise OperationalError("INSERT ...", {}, Exception("connection reset"))  # ...then it fails

    monkeypatch.setattr(EmbeddingRepository, "_save_one", save_then_fail)
    result = await EmbeddingService(factory, _holder(), batch_size=8).run_for_paper(paper, owner)

    assert result.stopped_reason == "database_error"
    assert await _attempts(db, chunk) == ("failed", "model_error", 1)  # rolled back: unchanged
    assert (result.exhausted, result.remaining_pending) == (0, 1)


async def test_model_unavailable_does_not_increment_attempts(db, factory) -> None:
    owner, paper, (chunk,) = await _paper(db, ["retry me"])
    await EmbeddingService(factory, _holder(_always_failing()), batch_size=8).run_for_paper(paper, owner)
    holder = _holder(error=EmbeddingModelUnavailable("model_files_missing", "missing"))
    result = await EmbeddingService(factory, holder, batch_size=8).run_for_paper(paper, owner)
    assert result.stopped_reason == "model_unavailable"
    assert await _attempts(db, chunk) == ("failed", "model_error", 1)


async def test_skipped_and_embedded_rows_are_never_retried_or_incremented(db, factory) -> None:
    owner, paper, (empty, done, new) = await _paper(db, ["   ", "already done", "new"])
    await EmbeddingService(factory, _holder(), batch_size=8).run_for_paper(paper, owner)
    before = {c: await _attempts(db, c) for c in (empty, done, new)}
    assert before == {empty: ("skipped", "empty", 1), done: ("embedded", None, 1), new: ("embedded", None, 1)}

    provider = FakeEmbeddingProvider()
    for _ in range(3):
        result = await EmbeddingService(factory, _holder(provider), batch_size=8, max_attempts=10).run_for_paper(
            paper, owner
        )
        assert (result.discovered, result.exhausted, result.remaining_pending) == (0, 0, 0)
    assert provider.calls == []
    assert {c: await _attempts(db, c) for c in (empty, done, new)} == before


# --- E3 Part B: one run per paper (PostgreSQL advisory lock) -------------------------------------------


class _Gate:
    """A fake model call that blocks until the test releases it: deterministic, no sleeps."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()

    def __call__(self, texts):
        self.entered.set()
        if not self.release.wait(timeout=30):
            raise AssertionError("the test never released the gate")
        return None

    async def wait_entered(self) -> None:
        assert await asyncio.to_thread(self.entered.wait, 30), "the run never reached the model"


async def _advisory_locks(test_db_url) -> int:
    probe = create_async_engine(test_db_url, poolclass=NullPool)
    try:
        async with probe.connect() as conn:
            return (
                await conn.execute(
                    text(
                        "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND granted "
                        "AND database = (SELECT oid FROM pg_database WHERE datname = current_database())"
                    )
                )
            ).scalar_one()
    finally:
        await probe.dispose()


async def test_a_second_run_for_the_same_paper_gets_conflict_error(db, factory, test_db_url) -> None:
    owner, paper, chunk_ids = await _paper(db, ["first", "second"])
    gate = _Gate()
    first = asyncio.create_task(
        EmbeddingService(factory, _holder(FakeEmbeddingProvider(fail=gate)), batch_size=8).run_for_paper(paper, owner)
    )
    try:
        await gate.wait_entered()  # run 1 holds the lock and is inside the model
        assert await _advisory_locks(test_db_url) == 1

        intruder = FakeEmbeddingProvider()
        with pytest.raises(ConflictError, match="already in progress"):
            await EmbeddingService(factory, _holder(intruder), batch_size=8).run_for_paper(paper, owner)
        assert intruder.calls == []  # the second run read and embedded nothing
        assert await _rows(db) == {}
    finally:
        gate.release.set()
    result = await first
    assert (result.embedded, result.stopped_reason) == (2, "completed")
    assert await _advisory_locks(test_db_url) == 0  # released after normal completion
    again = await EmbeddingService(factory, _holder(), batch_size=8).run_for_paper(paper, owner)
    assert again.stopped_reason == "completed"


async def test_runs_for_different_papers_are_concurrent(db, factory, test_db_url) -> None:
    owner, paper_a, _ = await _paper(db, ["paper a"])
    _, paper_b, chunks_b = await _paper(db, ["paper b"])
    gate = _Gate()
    blocked = asyncio.create_task(
        EmbeddingService(factory, _holder(FakeEmbeddingProvider(fail=gate)), batch_size=8).run_for_paper(paper_a, owner)
    )
    try:
        await gate.wait_entered()
        other = await EmbeddingService(factory, _holder(), batch_size=8).run_for_paper(paper_b, owner)
        assert (other.embedded, other.stopped_reason) == (1, "completed")  # finished while paper A was locked
        assert not blocked.done()
        assert await _advisory_locks(test_db_url) == 1  # only paper A's lock remains
    finally:
        gate.release.set()
    assert (await blocked).embedded == 1
    assert await _advisory_locks(test_db_url) == 0


async def test_lock_is_released_after_exceptions(db, factory, test_db_url) -> None:
    owner, paper, _ = await _paper(db, ["alpha"])
    bad = FakeEmbeddingProvider(vectors=lambda texts: [[0.1] * 383 for _ in texts])  # unexpected internal error
    with pytest.raises(ValueError):
        await EmbeddingService(factory, _holder(bad), batch_size=8).run_for_paper(paper, owner)
    assert await _advisory_locks(test_db_url) == 0

    with pytest.raises(NotFoundError):  # ownership errors (now raised before the lock) leave no lock
        await EmbeddingService(factory, _holder(), batch_size=8).run_for_paper(paper, uuid.uuid4())
    assert await _advisory_locks(test_db_url) == 0

    result = await EmbeddingService(factory, _holder(), batch_size=8).run_for_paper(paper, owner)
    assert (result.embedded, result.stopped_reason) == (1, "completed")


async def test_lock_connection_is_discarded_even_if_the_unlock_fails(db, factory, test_db_url, monkeypatch) -> None:
    import app.services.embedding_service as service_module

    owner, paper, _ = await _paper(db, ["alpha"])
    monkeypatch.setattr(service_module, "_UNLOCK_SQL", text("SELECT pg_advisory_unlock_does_not_exist(1)"))
    result = await EmbeddingService(factory, _holder(), batch_size=8).run_for_paper(paper, owner)
    assert result.stopped_reason == "completed"
    # The failed unlock left the lock on its connection, but that connection was invalidated
    # (closed), never returned to the pool, so PostgreSQL dropped the lock with it.
    assert await _advisory_locks(test_db_url) == 0
    monkeypatch.undo()
    assert (await EmbeddingService(factory, _holder(), batch_size=8).run_for_paper(paper, owner)).stopped_reason == (
        "completed"
    )


async def test_the_lock_holds_no_transaction_open_during_inference(db, factory, test_db_url) -> None:
    owner, paper, _ = await _paper(db, ["alpha"])
    loop = asyncio.get_running_loop()
    observed = {}

    def inspect(texts):
        async def query():
            probe = create_async_engine(test_db_url, poolclass=NullPool)
            try:
                async with probe.connect() as conn:
                    states = [r[0] for r in await conn.execute(
                        text("SELECT state FROM pg_stat_activity WHERE application_name = :name"), {"name": APP_NAME}
                    )]
                    held = (await conn.execute(text(
                        "SELECT count(*) FROM pg_locks l JOIN pg_stat_activity a ON a.pid = l.pid "
                        "WHERE l.locktype = 'advisory' AND l.granted AND a.application_name = :name"
                    ), {"name": APP_NAME})).scalar_one()
                    return states, held
            finally:
                await probe.dispose()

        observed["states"], observed["held"] = _on_loop(loop, query())
        return None

    await EmbeddingService(factory, _holder(FakeEmbeddingProvider(fail=inspect)), batch_size=8).run_for_paper(
        paper, owner
    )
    assert observed["held"] == 1  # the coordinator holds the paper lock during inference...
    assert observed["states"] and set(observed["states"]) == {"idle"}  # ...without any open transaction


# --- E5/E6 helpers -----------------------------------------------------------------------------------

OTHER_CONFIG = "other-model@0000000:text-v1"
SERVICE_LOGGER = "app.services.embedding_service"


def _blocking_sql(test_db_url, sql: str, params: dict | None = None, *, write: bool = False):
    """Run one statement on its own connection from SYNCHRONOUS code running on the event loop
    (a progress callback): in a separate thread with its own event loop, joined before returning."""

    async def run():
        probe = create_async_engine(test_db_url, poolclass=NullPool)
        try:
            async with probe.begin() if write else probe.connect() as conn:
                result = await conn.execute(text(sql), params or {})
                return [tuple(r) for r in result] if result.returns_rows else None
        finally:
            await probe.dispose()

    box: dict = {}

    def target():
        try:
            box["value"] = asyncio.run(run())
        except BaseException as exc:  # re-raised in the caller's thread
            box["error"] = exc

    thread = threading.Thread(target=target)
    thread.start()
    thread.join(timeout=30)
    assert not thread.is_alive(), "the probe did not finish"
    if "error" in box:
        raise box["error"]
    return box["value"]


async def _seed(db, chunk_id, chunk_text, status, *, reason=None, attempts=1, config=CONFIG) -> None:
    """One embedding row, written through the repository (its guards apply), then attempts set."""
    reason = reason or {"embedded": None, "skipped": "too_long", "failed": "model_error"}[status]
    tokens = {"too_long": 600, "empty": 0}.get(reason, 5 if status == "embedded" else None)  # as the CHECKs require
    record = EmbeddingRecord(
        chunk_id, status, reason, [0.05] * 384 if status == "embedded" else None, tokens, input_sha256(chunk_text)
    )
    outcome = await EmbeddingRepository(db).save_results(config, [record])
    assert outcome.written == 1
    if attempts != 1:
        await db.execute(
            update(PaperChunkEmbedding)
            .where(PaperChunkEmbedding.chunk_id == chunk_id, PaperChunkEmbedding.embedding_config == config)
            .values(attempts=attempts)
        )
    await db.commit()


async def _attempts_for(db, chunk_id, config: str) -> tuple | None:
    db.expunge_all()
    row = (
        await db.execute(
            select(PaperChunkEmbedding.status, PaperChunkEmbedding.reason, PaperChunkEmbedding.attempts).where(
                PaperChunkEmbedding.chunk_id == chunk_id, PaperChunkEmbedding.embedding_config == config
            )
        )
    ).one_or_none()
    return tuple(row) if row else None


async def _all_rows(db) -> set[tuple]:
    db.expunge_all()
    rows = await db.execute(
        select(PaperChunkEmbedding.chunk_id, PaperChunkEmbedding.embedding_config, PaperChunkEmbedding.status,
               PaperChunkEmbedding.reason, PaperChunkEmbedding.attempts, PaperChunkEmbedding.updated_at)
    )
    return {tuple(r) for r in rows}


def _spy_on_lock(monkeypatch) -> list:
    """Records every paper whose advisory lock is TRIED (before pg_try_advisory_lock runs)."""
    tried: list = []
    original = EmbeddingService._paper_lock

    def spy(self, paper_id):
        tried.append(paper_id)
        return original(self, paper_id)

    monkeypatch.setattr(EmbeddingService, "_paper_lock", spy)
    return tried


def _leaves(value):
    if dataclasses.is_dataclass(value):
        for field in dataclasses.fields(value):
            yield from _leaves(getattr(value, field.name))
    else:
        yield value


# --- E5: progress callback and per-batch logging --------------------------------------------------------


async def test_progress_is_reported_after_each_commit_with_no_transaction_open(db, factory, test_db_url) -> None:
    owner, paper, _ = await _paper(db, ["a one", "   ", "b two", "c three", "d four"])
    seen: list[tuple[EmbeddingProgress, int, set]] = []

    def on_batch(progress: EmbeddingProgress) -> None:
        committed = _blocking_sql(
            test_db_url,
            "SELECT count(*) FROM paper_chunk_embeddings e JOIN paper_chunks c ON c.id = e.chunk_id "
            "WHERE c.paper_id = :paper",
            {"paper": paper},
        )[0][0]
        states = {r[0] for r in _blocking_sql(
            test_db_url, "SELECT state FROM pg_stat_activity WHERE application_name = :name", {"name": APP_NAME}
        )}
        seen.append((progress, committed, states))

    result = await EmbeddingService(factory, _holder(), batch_size=2).run_for_paper(paper, owner, on_batch=on_batch)

    assert [p.batch_number for p, _, _ in seen] == [1, 2, 3]
    assert [p.chunks_in_batch for p, _, _ in seen] == [2, 2, 1]
    assert [p.batch for p, _, _ in seen] == [
        EmbeddingBatchCounts(embedded=1, skipped=1), EmbeddingBatchCounts(embedded=2), EmbeddingBatchCounts(embedded=1)
    ]
    assert [p.run_discovered for p, _, _ in seen] == [2, 4, 5]
    assert [p.run_totals for p, _, _ in seen] == [
        EmbeddingBatchCounts(embedded=1, skipped=1), EmbeddingBatchCounts(embedded=3, skipped=1),
        EmbeddingBatchCounts(embedded=4, skipped=1),
    ]
    for progress, committed, states in seen:
        assert progress.paper_id == paper
        # Called AFTER the commit: every row it counts is already visible to another connection...
        assert committed == progress.run_totals.embedded + progress.run_totals.skipped + progress.run_totals.failed
        # ...and with no transaction open (the lock connection and the pooled one are both idle).
        assert states == {"idle"}
    elapsed = [p.elapsed_ms for p, _, _ in seen]
    assert elapsed == sorted(elapsed) and elapsed[-1] <= result.duration_ms
    last = seen[-1][0].run_totals
    assert (last.embedded, last.skipped, result.batches_processed) == (result.embedded, result.skipped, 3)


async def test_progress_carries_counts_only_never_text_or_vectors(db, factory) -> None:
    owner, paper, _ = await _paper(db, ["zebracorn secret words", "another zebracorn"])
    seen: list[EmbeddingProgress] = []
    await EmbeddingService(factory, _holder(), batch_size=1).run_for_paper(paper, owner, on_batch=seen.append)

    assert {f.name for f in dataclasses.fields(EmbeddingProgress)} == {
        "paper_id", "batch_number", "chunks_in_batch", "batch", "run_discovered", "run_totals", "elapsed_ms"
    }
    assert {f.name for f in dataclasses.fields(EmbeddingBatchCounts)} == {
        "embedded", "skipped", "failed", "already_embedded", "vanished"
    }
    assert len(seen) == 2
    for progress in seen:
        assert all(type(leaf) in (int, uuid.UUID) for leaf in _leaves(progress))
        assert "zebracorn" not in repr(progress)


async def test_progress_callback_is_not_called_for_a_rolled_back_batch(db, factory, monkeypatch) -> None:
    owner, paper, chunk_ids = await _paper(db, [f"chunk {i}" for i in range(4)])
    real_save_one = EmbeddingRepository._save_one
    writes = []

    async def flaky_save_one(self, config, record):
        writes.append(record.chunk_id)
        if len(writes) == 3:  # the 2nd batch fails after its first insert
            await real_save_one(self, config, record)
            raise OperationalError("INSERT ...", {}, Exception("connection reset"))
        return await real_save_one(self, config, record)

    monkeypatch.setattr(EmbeddingRepository, "_save_one", flaky_save_one)
    seen: list[EmbeddingProgress] = []
    result = await EmbeddingService(factory, _holder(), batch_size=2).run_for_paper(paper, owner, on_batch=seen.append)

    assert result.stopped_reason == "database_error"
    assert [p.batch_number for p in seen] == [1]  # only the committed batch was reported
    assert seen[0].run_totals == EmbeddingBatchCounts(embedded=2)
    assert {r[0] for r in await _all_rows(db)} == set(chunk_ids[:2])


async def test_a_failing_progress_callback_is_logged_and_the_run_carries_on(db, factory, caplog) -> None:
    owner, paper, chunk_ids = await _paper(db, ["one", "two", "three"])
    calls = []

    def broken(progress: EmbeddingProgress) -> None:
        calls.append(progress.batch_number)
        raise RuntimeError("callback message with SECRET details")

    caplog.set_level(logging.INFO, logger=SERVICE_LOGGER)
    result = await EmbeddingService(factory, _holder(), batch_size=1).run_for_paper(paper, owner, on_batch=broken)

    assert calls == [1, 2, 3]  # called for every batch, and the run was not stopped by it
    assert (result.embedded, result.batches_processed, result.stopped_reason) == (3, 3, "completed")
    assert {c: await _attempts(db, c) for c in chunk_ids} == {c: ("embedded", None, 1) for c in chunk_ids}
    failures = [r for r in caplog.records if r.name == SERVICE_LOGGER and "callback failed" in r.getMessage()]
    assert len(failures) == 3 and all(r.levelno == logging.WARNING for r in failures)
    assert all("RuntimeError" in r.getMessage() for r in failures)
    assert "SECRET" not in caplog.text  # the callback's message is never logged


async def test_batch_log_lines_contain_operational_metadata_only(db, factory, caplog) -> None:
    owner, paper, _ = await _paper(db, ["quokkaword alpha", "quokkaword beta", "   "])
    caplog.set_level(logging.INFO, logger=SERVICE_LOGGER)
    await EmbeddingService(factory, _holder(), batch_size=2).run_for_paper(paper, owner)

    ours = [r for r in caplog.records if r.name == SERVICE_LOGGER]
    batch_lines = [r.getMessage() for r in ours if r.getMessage().startswith("Embedding batch committed")]
    assert batch_lines == [
        f"Embedding batch committed paper={paper} batch=1 chunks=2 embedded=2 skipped=0 failed=0 "
        "already_embedded=0 vanished=0",
        f"Embedding batch committed paper={paper} batch=2 chunks=1 embedded=0 skipped=1 failed=0 "
        "already_embedded=0 vanished=0",
    ]
    assert all(r.levelno == logging.INFO for r in ours if r.getMessage().startswith("Embedding batch committed"))
    for record in ours:  # no chunk text, no vectors: arguments are ids, counts and fixed labels
        assert all(isinstance(a, int | str | uuid.UUID) or a is None for a in record.args or ())
        assert not any(isinstance(a, float | list | tuple) for a in record.args or ())
    assert "quokkaword" not in caplog.text


# --- E5/E6: status (the dry run) ------------------------------------------------------------------------


async def test_status_of_a_paper_without_chunks(db, factory) -> None:
    owner, paper, _ = await _paper(db, [])
    status = await EmbeddingService(factory, _holder(), batch_size=8).status(paper, owner)
    assert (status.paper_id, status.embedding_config, status.paper_status) == (paper, CONFIG, "processed")
    assert (status.total_chunks, status.embedded, status.skipped, status.failed) == (0, 0, 0, 0)
    assert (status.retryable_failed, status.exhausted, status.not_attempted) == (0, 0, 0)
    assert (status.remaining_pending, status.would_process, status.max_attempts) == (0, 0, 3)
    assert (status.run_in_progress, status.model_files_present) == (False, False)


async def test_status_counts_every_kind_of_row_and_predicts_what_a_run_processes(db, factory) -> None:
    texts = ["embedded one", "w " * 600, "   ", "retry a", "retry b", "exhausted", "new a", "new b"]
    owner, paper, ids = await _paper(db, texts)
    await _seed(db, ids[0], texts[0], "embedded")
    await _seed(db, ids[1], texts[1], "skipped", reason="too_long")
    await _seed(db, ids[2], texts[2], "skipped", reason="empty")
    await _seed(db, ids[3], texts[3], "failed", attempts=1)
    await _seed(db, ids[4], texts[4], "failed", attempts=2)
    await _seed(db, ids[5], texts[5], "failed", attempts=3)
    await _seed(db, ids[6], texts[6], "failed", config=OTHER_CONFIG, attempts=3)  # other config: not counted
    service = EmbeddingService(factory, _holder(), batch_size=3)

    before = await service.status(paper, owner)
    assert before.total_chunks == 8
    assert (before.embedded, before.skipped_too_long, before.skipped_empty, before.skipped) == (1, 1, 1, 2)
    assert (before.retryable_failed, before.exhausted, before.failed) == (2, 1, 3)
    assert (before.not_attempted, before.remaining_pending, before.would_process) == (2, 4, 4)

    result = await service.run_for_paper(paper, owner)  # the prediction is exact
    assert (result.discovered, result.embedded, result.remaining_pending, result.exhausted) == (
        before.would_process, 4, 0, before.exhausted
    )

    after = await service.status(paper, owner)
    assert (after.embedded, after.retryable_failed, after.exhausted, after.not_attempted) == (5, 0, 1, 0)
    assert (after.remaining_pending, after.would_process) == (0, 0)
    # With a lower limit, the attempts-2 row would have counted as exhausted too: the limit is applied.
    strict = await EmbeddingService(factory, _holder(), batch_size=3, max_attempts=1).status(paper, owner)
    assert (strict.exhausted, strict.max_attempts) == (1, 1)


async def test_status_is_read_only_loads_no_model_and_takes_no_lock(db, factory, test_db_url, monkeypatch) -> None:
    import app.services.embedding_service as service_module

    texts = ["done", "retry", "spent", "new"]
    owner, paper, ids = await _paper(db, texts)
    await _seed(db, ids[0], texts[0], "embedded")
    await _seed(db, ids[1], texts[1], "failed")
    await _seed(db, ids[2], texts[2], "failed", attempts=3)
    rows_before, chunks_before = await _all_rows(db), await _chunk_state(db)
    tried = _spy_on_lock(monkeypatch)
    # Any attempt to take an advisory lock would now fail loudly.
    monkeypatch.setattr(service_module, "_TRY_LOCK_SQL", text("SELECT pg_try_advisory_lock_must_not_run()"))
    calls: list = []
    holder = _holder(calls=calls)
    service = EmbeddingService(factory, holder, batch_size=8)

    for _ in range(2):
        status = await service.status(paper, owner)
        assert (status.would_process, status.exhausted, status.run_in_progress) == (2, 1, False)

    assert tried == [] and await _advisory_locks(test_db_url) == 0
    assert calls == [] and holder.loaded is False  # the model was never loaded
    assert await _all_rows(db) == rows_before  # no row written, no attempts or updated_at changed
    assert await _chunk_state(db) == chunks_before


async def test_status_enforces_ownership(db, factory) -> None:
    owner, paper, _ = await _paper(db, ["mine"])
    stranger, _, _ = await _paper(db, ["theirs"], email="s@example.com")
    service = EmbeddingService(factory, _holder(), batch_size=8)
    for paper_id, owner_id in ((paper, stranger), (uuid.uuid4(), owner)):
        with pytest.raises(NotFoundError, match="Paper not found"):
            await service.status(paper_id, owner_id)
    with pytest.raises(ValueError, match="UUIDs"):
        await service.status(str(paper), owner)


async def test_status_of_a_paper_that_is_not_processed_would_process_nothing(db, factory) -> None:
    owner, paper, _ = await _paper(db, ["being re-extracted"], status="processing")
    status = await EmbeddingService(factory, _holder(), batch_size=8).status(paper, owner)
    assert (status.paper_status, status.not_attempted, status.remaining_pending) == ("processing", 1, 1)
    assert status.would_process == 0  # a run would be refused with ConflictError


async def test_status_sees_a_run_in_progress_without_taking_the_lock(db, factory, test_db_url) -> None:
    owner, paper_a, _ = await _paper(db, ["paper a"])
    _, paper_b, _ = await _paper(db, ["paper b"])
    service = EmbeddingService(factory, _holder(), batch_size=8)
    gate = _Gate()
    run = asyncio.create_task(
        EmbeddingService(factory, _holder(FakeEmbeddingProvider(fail=gate)), batch_size=8).run_for_paper(paper_a, owner)
    )
    try:
        await gate.wait_entered()
        assert (await service.status(paper_a, owner)).run_in_progress is True
        assert (await service.status(paper_b, owner)).run_in_progress is False  # the key is per paper
        assert await _advisory_locks(test_db_url) == 1  # status added no lock of its own
    finally:
        gate.release.set()
    assert (await run).stopped_reason == "completed"
    assert (await service.status(paper_a, owner)).run_in_progress is False


# Paper ids whose lock keys share the low 32 bits / the high 32 bits (found with hashtextextended
# itself): a lock check that compared only one half would see the other paper's run.
_SAME_LOW_HALF = (uuid.UUID("88f8db49-422b-edba-eebe-882c385fd0cc"), uuid.UUID("9c338a5a-63c3-069f-b7c2-8e8715c4ea9f"))
_SAME_HIGH_HALF = (uuid.UUID("2bf58558-b262-9e16-a656-ab9df774df9d"), uuid.UUID("f02a8fde-79dd-f5b9-78cd-9ae9d408b7c1"))


@pytest.mark.parametrize(("pair", "shared"), [(_SAME_LOW_HALF, "low"), (_SAME_HIGH_HALF, "high")])
async def test_run_in_progress_compares_the_whole_64_bit_lock_key(db, factory, pair, shared) -> None:
    premise = (await db.execute(text(
        "SELECT hashtextextended(:a, 0) <> hashtextextended(:b, 0), "
        "(hashtextextended(:a, 0) & 4294967295) = (hashtextextended(:b, 0) & 4294967295), "
        "(hashtextextended(:a, 0) >> 32) = (hashtextextended(:b, 0) >> 32)"
    ), {"a": f"synthora:embedding-run:{pair[0]}", "b": f"synthora:embedding-run:{pair[1]}"})).one()
    assert premise == (True, shared == "low", shared == "high"), "hashtextextended differs on this platform"

    owner, running, _ = await _paper(db, ["locked"], paper_id=pair[0])
    _, idle, _ = await _paper(db, ["idle"], paper_id=pair[1])
    service = EmbeddingService(factory, _holder(), batch_size=8)
    gate = _Gate()
    run = asyncio.create_task(
        EmbeddingService(factory, _holder(FakeEmbeddingProvider(fail=gate)), batch_size=8).run_for_paper(running, owner)
    )
    try:
        await gate.wait_entered()
        assert (await service.status(running, owner)).run_in_progress is True
        assert (await service.status(idle, owner)).run_in_progress is False
    finally:
        gate.release.set()
    await run


async def test_status_reports_model_files_without_loading_them(db, factory, tmp_path) -> None:
    owner, paper, _ = await _paper(db, ["x"])
    calls: list = []

    def loader():
        calls.append(1)
        return FakeEmbeddingProvider()

    holder = EmbeddingProviderHolder(loader, spec=BGE_SMALL_EN_V1_5, model_dir=tmp_path)
    service = EmbeddingService(factory, holder, batch_size=8)
    assert (await service.status(paper, owner)).model_files_present is False
    (tmp_path / "onnx").mkdir()
    (tmp_path / BGE_SMALL_EN_V1_5.onnx_file).write_bytes(b"not a real model")
    assert (await service.status(paper, owner)).model_files_present is False  # both files are needed
    (tmp_path / BGE_SMALL_EN_V1_5.tokenizer_file).write_text("{}")
    assert (await service.status(paper, owner)).model_files_present is True
    assert calls == [] and holder.loaded is False


# --- E5: the paper changed during the run --------------------------------------------------------------


async def test_normal_runs_are_not_reported_as_paper_changed(db, factory) -> None:
    owner, paper, _ = await _paper(db, ["a", "b", "c"])
    limited = await EmbeddingService(factory, _holder(), batch_size=1).run_for_paper(paper, owner, max_batches=1)
    assert (limited.stopped_reason, limited.error, limited.remaining_pending) == ("batch_limit", None, 2)
    done = await EmbeddingService(factory, _holder(), batch_size=1).run_for_paper(paper, owner)
    assert (done.stopped_reason, done.error, done.remaining_pending, done.vanished) == ("completed", None, 0, 0)


async def test_paper_deleted_during_the_run_is_reported_as_paper_changed(db, factory) -> None:
    owner, paper, _ = await _paper(db, [f"chunk {i}" for i in range(6)])
    loop = asyncio.get_running_loop()
    batches = []

    def delete_during_second_batch(texts):
        batches.append(texts)
        if len(batches) == 2:
            async def remove():
                async with factory() as session, session.begin():
                    await session.execute(delete(Paper).where(Paper.id == paper))

            _on_loop(loop, remove())
        return None

    provider = FakeEmbeddingProvider(fail=delete_during_second_batch)
    result = await EmbeddingService(factory, _holder(provider), batch_size=2).run_for_paper(paper, owner)

    assert result.stopped_reason == "paper_changed"
    assert (result.error.stage, result.error.code) == ("scope", "paper_missing")
    assert (result.batches_processed, result.embedded, result.vanished) == (2, 2, 2)
    assert len(batches) == 2  # stopped at the next read: the third batch was never read or embedded
    assert (result.remaining_pending, result.exhausted) == (0, 0)  # nothing left: the chunks are gone


async def test_reextraction_starting_during_the_run_is_reported_and_committed_work_kept(db, factory) -> None:
    owner, paper, ids = await _paper(db, [f"chunk {i}" for i in range(4)])
    loop = asyncio.get_running_loop()
    batches = []

    def claim_during_second_batch(texts):
        batches.append(texts)
        if len(batches) == 2:
            async def claim():  # what an extraction claim does: status -> 'processing'
                async with factory() as session, session.begin():
                    await session.execute(update(Paper).where(Paper.id == paper).values(status="processing"))

            _on_loop(loop, claim())
        return None

    chunks_before = await _chunk_state(db)
    provider = FakeEmbeddingProvider(fail=claim_during_second_batch)
    result = await EmbeddingService(factory, _holder(provider), batch_size=2).run_for_paper(paper, owner)

    assert result.stopped_reason == "paper_changed"
    assert (result.error.stage, result.error.code) == ("scope", "paper_not_processed")
    assert (result.embedded, result.vanished, result.batches_processed) == (2, 2, 2)
    assert {r[0] for r in await _all_rows(db)} == set(ids[:2])  # batch 1 kept; batch 2 was refused by the guard
    assert (result.remaining_pending, result.exhausted) == (2, 0)
    assert await _chunk_state(db) == chunks_before  # paper_chunks neither restored nor modified

    # The re-extraction failed and kept the previous extraction (processed_at unchanged): resume.
    await db.execute(update(Paper).where(Paper.id == paper).values(status="processed"))
    await db.commit()
    resumed = await EmbeddingService(factory, _holder(), batch_size=2).run_for_paper(paper, owner)
    assert (resumed.stopped_reason, resumed.embedded, resumed.remaining_pending) == ("completed", 2, 0)


async def test_reextraction_completed_between_batches_is_reported_as_paper_changed(db, factory, test_db_url) -> None:
    owner, paper, ids = await _paper(db, [f"chunk {i}" for i in range(4)])
    provider = FakeEmbeddingProvider()

    def reextract_after_first_batch(progress: EmbeddingProgress) -> None:
        if progress.batch_number == 1:  # a successful re-extraction stamps a new processed_at
            _blocking_sql(test_db_url, "UPDATE papers SET processed_at = now() WHERE id = :paper",
                          {"paper": paper}, write=True)

    result = await EmbeddingService(factory, _holder(provider), batch_size=2).run_for_paper(
        paper, owner, on_batch=reextract_after_first_batch
    )

    assert result.stopped_reason == "paper_changed"
    assert (result.error.stage, result.error.code) == ("scope", "paper_reextracted")
    assert (result.embedded, result.vanished, result.batches_processed) == (2, 0, 1)
    assert len(provider.calls) == 1  # nothing of the changed paper was read after the change
    assert result.remaining_pending == 2
    assert {r[0] for r in await _all_rows(db)} == set(ids[:2])


async def test_paper_check_and_chunk_read_share_one_snapshot(db, factory, test_db_url, monkeypatch) -> None:
    owner, paper, _ = await _paper(db, ["a", "b"])
    real_pending = EmbeddingRepository.pending_batch
    reads = []

    async def claim_between_check_and_read(self, *args, **kwargs):
        reads.append(1)
        if len(reads) == 1:  # after the paper check, before the chunk read: an extraction claims the paper
            other = create_async_engine(test_db_url, poolclass=NullPool)
            try:
                async with other.begin() as conn:
                    await conn.execute(update(Paper).where(Paper.id == paper).values(status="processing"))
            finally:
                await other.dispose()
        return await real_pending(self, *args, **kwargs)

    monkeypatch.setattr(EmbeddingRepository, "pending_batch", claim_between_check_and_read)
    result = await EmbeddingService(factory, _holder(), batch_size=8).run_for_paper(paper, owner)

    # One snapshot: the read still sees the chunks the check approved; the write guard then refuses
    # them and the run reports the change. (Without it the read would see no chunks: 'completed'.)
    assert (result.discovered, result.vanished, result.embedded) == (2, 2, 0)
    assert (result.stopped_reason, result.error.code) == ("paper_changed", "paper_not_processed")
    assert await _all_rows(db) == set()


async def test_vanished_chunks_turn_completion_and_batch_limit_into_paper_changed(db, factory) -> None:
    owner, paper, ids = await _paper(db, ["original text", "second chunk"])
    loop = asyncio.get_running_loop()

    def change_first_text(texts):
        if "original text" in texts:
            async def change():
                async with factory() as session, session.begin():
                    await session.execute(update(PaperChunk).where(PaperChunk.id == ids[0]).values(text="new"))

            _on_loop(loop, change())
        return None

    service = EmbeddingService(factory, _holder(FakeEmbeddingProvider(fail=change_first_text)), batch_size=1)
    limited = await service.run_for_paper(paper, owner, max_batches=1)
    assert (limited.stopped_reason, limited.error.code, limited.vanished) == ("paper_changed", "chunks_changed", 1)
    assert limited.remaining_pending == 2  # the changed chunk has no row; the second was never read

    finished = await EmbeddingService(factory, _holder(), batch_size=1).run_for_paper(paper, owner)
    assert (finished.stopped_reason, finished.embedded, finished.remaining_pending) == ("completed", 2, 0)


# --- E6: ownership is checked before the lock -----------------------------------------------------------


async def test_ownership_is_checked_before_the_lock_is_tried(db, factory, monkeypatch) -> None:
    owner, paper, _ = await _paper(db, ["mine"])
    _, unprocessed, _ = await _paper(db, [], status="uploaded")
    stranger, _, _ = await _paper(db, ["theirs"], email="s@example.com")
    tried = _spy_on_lock(monkeypatch)
    service = EmbeddingService(factory, _holder(), batch_size=8)

    for paper_id, owner_id in ((paper, stranger), (uuid.uuid4(), owner)):
        with pytest.raises(NotFoundError):
            await service.run_for_paper(paper_id, owner_id)
        with pytest.raises(NotFoundError):
            await service.reset_exhausted(paper_id, owner_id)
    with pytest.raises(ConflictError, match="only processed papers"):
        await service.run_for_paper(unprocessed, owner)
    assert tried == []  # none of these reached the lock

    await service.run_for_paper(paper, owner)
    assert tried == [paper]


async def test_a_stranger_cannot_tell_whether_a_run_is_in_progress(db, factory, test_db_url) -> None:
    owner, paper, _ = await _paper(db, ["mine"])
    stranger, _, _ = await _paper(db, ["theirs"], email="s@example.com")
    service = EmbeddingService(factory, _holder(), batch_size=8)

    async def strangers_errors() -> list[tuple[type, str]]:
        errors = []
        for call in (service.run_for_paper, service.reset_exhausted, service.status):
            with pytest.raises(NotFoundError) as caught:
                await call(paper, stranger)
            errors.append((type(caught.value), str(caught.value)))
        return errors

    idle = await strangers_errors()
    gate = _Gate()
    run = asyncio.create_task(
        EmbeddingService(factory, _holder(FakeEmbeddingProvider(fail=gate)), batch_size=8).run_for_paper(paper, owner)
    )
    try:
        await gate.wait_entered()
        assert await strangers_errors() == idle  # identical while the owner's run holds the lock
        assert await _advisory_locks(test_db_url) == 1
        with pytest.raises(ConflictError, match="already in progress"):  # the owner still gets the conflict
            await service.run_for_paper(paper, owner)
    finally:
        gate.release.set()
    assert (await run).stopped_reason == "completed"


async def test_scope_is_checked_again_inside_the_lock(db, factory, test_db_url, monkeypatch) -> None:
    owner, paper, _ = await _paper(db, ["alpha"])
    original = EmbeddingService._check_scope
    checks = []

    async def racing_check(self, paper_id, owner_id):
        checks.append(paper_id)
        if len(checks) == 2:  # inside the lock: a re-extraction was claimed after the first check
            async with factory() as session, session.begin():
                await session.execute(update(Paper).where(Paper.id == paper_id).values(status="processing"))
        return await original(self, paper_id, owner_id)

    monkeypatch.setattr(EmbeddingService, "_check_scope", racing_check)
    calls: list = []
    with pytest.raises(ConflictError, match="'processing'"):
        await EmbeddingService(factory, _holder(calls=calls), batch_size=8).run_for_paper(paper, owner)
    assert checks == [paper, paper] and calls == [] and await _all_rows(db) == set()
    assert await _advisory_locks(test_db_url) == 0


# --- E6: reset of exhausted rows ------------------------------------------------------------------------


async def test_reset_deletes_only_this_papers_exhausted_rows_for_the_active_config(db, factory) -> None:
    texts = ["embedded", "w " * 600, "retryable", "exhausted a", "exhausted b"]
    owner, paper, ids = await _paper(db, texts)
    await _seed(db, ids[0], texts[0], "embedded")
    await _seed(db, ids[1], texts[1], "skipped")
    await _seed(db, ids[2], texts[2], "failed", attempts=2)
    await _seed(db, ids[3], texts[3], "failed", attempts=3)
    await _seed(db, ids[4], texts[4], "failed", attempts=7)
    await _seed(db, ids[3], texts[3], "failed", attempts=3, config=OTHER_CONFIG)
    _, same_owner_paper, (other_chunk,) = await _paper(db, ["other paper"])
    await _seed(db, other_chunk, "other paper", "failed", attempts=3)
    stranger, strangers_paper, (strangers_chunk,) = await _paper(db, ["stranger"], email="s@example.com")
    await _seed(db, strangers_chunk, "stranger", "failed", attempts=3)
    rows_before, chunks_before = await _all_rows(db), await _chunk_state(db)

    service = EmbeddingService(factory, _holder(), batch_size=8)
    assert await service.reset_exhausted(paper, owner) == 2

    deleted = {(r[0], r[1]) for r in rows_before - await _all_rows(db)}
    assert deleted == {(ids[3], CONFIG), (ids[4], CONFIG)}
    assert await _all_rows(db) <= rows_before  # nothing else changed, not even updated_at
    assert await _chunk_state(db) == chunks_before  # paper_chunks untouched
    assert await service.reset_exhausted(paper, owner) == 0  # nothing left to reset

    result = await service.run_for_paper(paper, owner)  # the reset chunks are pending again
    assert (result.discovered, result.embedded, result.exhausted) == (3, 3, 0)  # 2 reset + 1 retryable
    assert await _attempts_for(db, ids[3], CONFIG) == ("embedded", None, 1)  # a fresh attempt budget
    assert await _attempts_for(db, ids[3], OTHER_CONFIG) == ("failed", "model_error", 3)  # other config kept
    assert await _attempts(db, ids[2]) == ("embedded", None, 3)  # the retryable row kept its count
    for chunk in (other_chunk, strangers_chunk):
        assert await _attempts(db, chunk) == ("failed", "model_error", 3)


async def test_reset_works_when_max_attempts_is_one(db, factory) -> None:
    owner, paper, (chunk,) = await _paper(db, ["one shot"])
    await EmbeddingService(factory, _holder(_always_failing()), batch_size=8, max_attempts=1).run_for_paper(
        paper, owner
    )
    service = EmbeddingService(factory, _holder(), batch_size=8, max_attempts=1)
    assert (await service.status(paper, owner)).exhausted == 1
    assert await service.reset_exhausted(paper, owner) == 1  # attempts can't go below 1: deletion is the reset
    result = await service.run_for_paper(paper, owner)
    assert (result.embedded, result.exhausted) == (1, 0)
    assert await _attempts(db, chunk) == ("embedded", None, 1)


async def test_reset_conflicts_with_an_active_run(db, factory, test_db_url) -> None:
    texts = ["spent", "new"]
    owner, paper, ids = await _paper(db, texts)
    await _seed(db, ids[0], texts[0], "failed", attempts=3)
    service = EmbeddingService(factory, _holder(), batch_size=8)
    gate = _Gate()
    run = asyncio.create_task(
        EmbeddingService(factory, _holder(FakeEmbeddingProvider(fail=gate)), batch_size=8).run_for_paper(paper, owner)
    )
    try:
        await gate.wait_entered()
        with pytest.raises(ConflictError, match="already in progress"):
            await service.reset_exhausted(paper, owner)
        assert await _attempts(db, ids[0]) == ("failed", "model_error", 3)  # not deleted
        assert await _advisory_locks(test_db_url) == 1
    finally:
        gate.release.set()
    assert (await run).embedded == 1
    assert await service.reset_exhausted(paper, owner) == 1
    assert await _advisory_locks(test_db_url) == 0


async def test_reset_checks_ownership_again_inside_the_lock(db, factory, test_db_url, monkeypatch) -> None:
    owner, paper, (chunk,) = await _paper(db, ["spent"])
    await _seed(db, chunk, "spent", "failed", attempts=3)
    stranger, _, _ = await _paper(db, ["theirs"], email="s@example.com")
    original = EmbeddingService._check_owned

    async def ownership_moves_after_the_first_check(self, paper_id, owner_id):
        paper_row = await original(self, paper_id, owner_id)
        async with factory() as session, session.begin():  # the workspace changes hands
            await session.execute(
                update(Workspace).where(Workspace.owner_id == owner).values(owner_id=stranger, name="moved")
            )
        return paper_row

    monkeypatch.setattr(EmbeddingService, "_check_owned", ownership_moves_after_the_first_check)
    with pytest.raises(NotFoundError):
        await EmbeddingService(factory, _holder(), batch_size=8).reset_exhausted(paper, owner)
    assert await _attempts(db, chunk) == ("failed", "model_error", 3)
    assert await _advisory_locks(test_db_url) == 0


async def test_reset_rolls_back_on_a_database_error(db, factory, test_db_url, monkeypatch, caplog) -> None:
    owner, paper, (chunk,) = await _paper(db, ["spent"])
    await _seed(db, chunk, "spent", "failed", attempts=3)
    rows_before = await _all_rows(db)
    real = EmbeddingRepository.delete_exhausted

    async def delete_then_fail(self, *args, **kwargs):
        assert await real(self, *args, **kwargs) == 1  # the row IS deleted inside the transaction...
        raise OperationalError("DELETE ...", {"text": "SECRET"}, Exception("connection reset"))  # ...then it fails

    monkeypatch.setattr(EmbeddingRepository, "delete_exhausted", delete_then_fail)
    caplog.set_level(logging.INFO, logger=SERVICE_LOGGER)
    with pytest.raises(OperationalError):
        await EmbeddingService(factory, _holder(), batch_size=8).reset_exhausted(paper, owner)
    assert await _all_rows(db) == rows_before  # rolled back
    assert await _advisory_locks(test_db_url) == 0
    assert "SECRET" not in caplog.text and "OperationalError" in caplog.text

    monkeypatch.undo()
    assert await EmbeddingService(factory, _holder(), batch_size=8).reset_exhausted(paper, owner) == 1
