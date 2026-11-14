"""EmbeddingRepository on the real test database (Day 7, Phase C).

Covers the guarantees the backfill relies on: only eligible chunks are read, a valid embedding
is never overwritten, failed rows can be retried, a chunk that changed or disappeared between
read and write gets no row, a failed batch leaves earlier batches intact, the status report is
owner-scoped, and paper_chunks is never modified.
"""

import hashlib
import uuid

import pytest
from sqlalchemy import func, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Paper, PaperChunk, PaperChunkEmbedding, User, Workspace
from app.repositories.embedding_repository import (
    EmbeddingRecord,
    EmbeddingRepository,
    PendingChunk,
    input_sha256,
    validate_record,
)

CONFIG = "bge-small-en-v1.5@5c38ec7:text-v1"


def _vec(value: float = 0.05) -> list[float]:
    return [value] * 384


async def _paper(session: AsyncSession, *, email: str = "o@example.com", status: str = "processed") -> Paper:
    user = User(email=email, hashed_password="x")
    session.add(user)
    await session.flush()
    ws = Workspace(owner_id=user.id, name="WS")
    session.add(ws)
    await session.flush()
    paper = Paper(
        workspace_id=ws.id,
        original_filename="p.pdf",
        storage_key=f"papers/{uuid.uuid4()}.pdf",
        sha256=hashlib.sha256(email.encode()).hexdigest(),
        file_size_bytes=10,
        status=status,
    )
    session.add(paper)
    await session.flush()
    return paper


async def _chunks(session: AsyncSession, paper: Paper, texts: list[str]) -> list[PaperChunk]:
    chunks = [
        PaperChunk(
            paper_id=paper.id,
            workspace_id=paper.workspace_id,
            chunk_index=i,
            text=t,
            token_count=max(1, len(t.split())),
            token_count_method="word_proxy",
            page_start=1,
            page_end=1,
        )
        for i, t in enumerate(texts)
    ]
    session.add_all(chunks)
    await session.commit()
    return chunks


async def _owner_of(session: AsyncSession, paper: Paper) -> uuid.UUID:
    stmt = select(Workspace.owner_id).where(Workspace.id == paper.workspace_id)
    return (await session.execute(stmt)).scalar_one()


def _embedded(chunk: PaperChunk, vector: list[float] | None = None, tokens: int = 9) -> EmbeddingRecord:
    return EmbeddingRecord(chunk.id, "embedded", None, vector or _vec(), tokens, input_sha256(chunk.text))


def _failed(chunk: PaperChunk) -> EmbeddingRecord:
    return EmbeddingRecord(chunk.id, "failed", "model_error", None, 9, input_sha256(chunk.text))


async def _rows(session: AsyncSession) -> dict[uuid.UUID, PaperChunkEmbedding]:
    session.expunge_all()
    return {r.chunk_id: r for r in (await session.execute(select(PaperChunkEmbedding))).scalars()}


async def _chunk_state(session: AsyncSession) -> list[tuple]:
    rows = await session.execute(
        select(PaperChunk.id, PaperChunk.text, PaperChunk.token_count, PaperChunk.updated_at).order_by(PaperChunk.id)
    )
    return [tuple(r) for r in rows]


# --- reading pending chunks ---------------------------------------------------------------------


async def test_pending_batch_returns_only_unembedded_chunks_of_processed_papers(db_session: AsyncSession) -> None:
    paper = await _paper(db_session)
    processing = await _paper(db_session, email="p@example.com", status="processing")
    a, b, c, d = await _chunks(db_session, paper, ["alpha", "beta", "gamma", "delta"])
    await _chunks(db_session, processing, ["being replaced"])
    repo = EmbeddingRepository(db_session)
    skipped = EmbeddingRecord(c.id, "skipped", "too_long", None, 600, input_sha256(c.text))
    await repo.save_results(CONFIG, [_embedded(a), _failed(b), skipped])
    await db_session.commit()

    pending = await repo.pending_batch(CONFIG, limit=10)
    # b (failed: retried) and d (no row); a (embedded) and c (skipped) are done; the
    # 'processing' paper's chunks are about to be replaced by its extraction, so are not read.
    assert [(p.chunk_id, p.chunk_index, p.text) for p in pending] == [(b.id, 1, "beta"), (d.id, 3, "delta")]
    # Another embedding config has its own rows: everything is pending for it.
    assert len(await repo.pending_batch("other@x:text-v1", limit=10)) == 4


async def test_pending_batch_keyset_pagination_and_filters(db_session: AsyncSession) -> None:
    mine = await _paper(db_session)
    theirs = await _paper(db_session, email="t@example.com")
    my_chunks = await _chunks(db_session, mine, [f"m{i}" for i in range(5)])
    await _chunks(db_session, theirs, ["t0", "t1"])
    repo = EmbeddingRepository(db_session)

    first = await repo.pending_batch(CONFIG, limit=3, paper_id=mine.id)
    last = (first[-1].paper_id, first[-1].chunk_index)
    rest = await repo.pending_batch(CONFIG, limit=3, paper_id=mine.id, after=last)
    assert [p.chunk_id for p in first + rest] == [c.id for c in my_chunks]

    owned = await repo.pending_batch(CONFIG, limit=50, owner_id=await _owner_of(db_session, mine))
    assert {p.paper_id for p in owned} == {mine.id}  # never another owner's chunks
    assert len(await repo.pending_batch(CONFIG, limit=50)) == 7  # CLI backfill: all owners


# --- guarded writes -----------------------------------------------------------------------------


async def test_save_writes_rows_and_never_modifies_chunks(db_session: AsyncSession) -> None:
    paper = await _paper(db_session)
    chunks = await _chunks(db_session, paper, ["Chunk • é text", "A | B | C"])
    before = await _chunk_state(db_session)

    outcome = await EmbeddingRepository(db_session).save_results(CONFIG, [_embedded(chunks[0]), _embedded(chunks[1])])
    await db_session.commit()

    assert (outcome.written, outcome.already_embedded, outcome.vanished) == (2, 0, 0)
    rows = await _rows(db_session)
    assert rows[chunks[0].id].status == "embedded"
    assert rows[chunks[0].id].input_sha256 == hashlib.sha256("Chunk • é text".encode()).hexdigest()
    assert rows[chunks[0].id].embedding == pytest.approx(_vec())
    assert await _chunk_state(db_session) == before  # text, token_count and updated_at unchanged


async def test_valid_embedding_is_never_overwritten(db_session: AsyncSession) -> None:
    paper = await _paper(db_session)
    (chunk,) = await _chunks(db_session, paper, ["stable"])
    repo = EmbeddingRepository(db_session)
    await repo.save_results(CONFIG, [_embedded(chunk, _vec(0.05))])
    await db_session.commit()
    original = (await _rows(db_session))[chunk.id]

    for record in (_embedded(chunk, _vec(0.09), tokens=11), _failed(chunk)):
        outcome = await repo.save_results(CONFIG, [record])
        await db_session.commit()
        assert (outcome.written, outcome.already_embedded, outcome.vanished) == (0, 1, 0)

    kept = (await _rows(db_session))[chunk.id]
    assert kept.embedding == pytest.approx(_vec(0.05))
    assert (kept.status, kept.input_token_count, kept.attempts, kept.updated_at) == (
        "embedded", original.input_token_count, 1, original.updated_at
    )


async def test_failed_row_is_retried_and_replaced(db_session: AsyncSession) -> None:
    paper = await _paper(db_session)
    (chunk,) = await _chunks(db_session, paper, ["retry me"])
    repo = EmbeddingRepository(db_session)
    await repo.save_results(CONFIG, [_failed(chunk)])
    await db_session.commit()
    assert [p.chunk_id for p in await repo.pending_batch(CONFIG, limit=5)] == [chunk.id]

    outcome = await repo.save_results(CONFIG, [_embedded(chunk)])
    await db_session.commit()

    row = (await _rows(db_session))[chunk.id]
    assert outcome.written == 1
    assert (row.status, row.reason, row.attempts) == ("embedded", None, 2)
    assert await repo.pending_batch(CONFIG, limit=5) == []


@pytest.mark.parametrize("change", ["text_changed", "chunk_deleted", "paper_reprocessing"])
async def test_chunk_that_changed_after_it_was_read_gets_no_row(db_session: AsyncSession, change: str) -> None:
    paper = await _paper(db_session)
    (chunk,) = await _chunks(db_session, paper, ["original text"])
    repo = EmbeddingRepository(db_session)
    (pending,) = await repo.pending_batch(CONFIG, limit=5)
    record = EmbeddingRecord(pending.chunk_id, "embedded", None, _vec(), 5, input_sha256(pending.text))

    # Meanwhile (between the read and the write, while the model runs):
    if change == "text_changed":
        await db_session.execute(update(PaperChunk).where(PaperChunk.id == chunk.id).values(text="new text"))
    elif change == "chunk_deleted":
        await db_session.execute(text("DELETE FROM paper_chunks WHERE id = :id"), {"id": chunk.id})
    else:
        await db_session.execute(update(Paper).where(Paper.id == paper.id).values(status="processing"))
    await db_session.commit()

    outcome = await repo.save_results(CONFIG, [record])
    await db_session.commit()
    assert (outcome.written, outcome.already_embedded, outcome.vanished) == (0, 0, 1)
    assert await _rows(db_session) == {}


async def test_failed_batch_leaves_earlier_batches_intact(db_session: AsyncSession) -> None:
    paper = await _paper(db_session)
    first, second, third = await _chunks(db_session, paper, ["one", "two", "three"])
    first_id, second_id, third_id = first.id, second.id, third.id
    repo = EmbeddingRepository(db_session)
    await repo.save_results(CONFIG, [_embedded(first)])
    await db_session.commit()  # batch 1 committed

    bad = EmbeddingRecord(third.id, "embedded", None, [0.1] * 383, 5, input_sha256(third.text))
    with pytest.raises(ValueError, match="383 dimensions"):
        await repo.save_results(CONFIG, [_embedded(second), bad])  # batch 2: validated before any write
    await db_session.rollback()

    rows = await _rows(db_session)
    assert set(rows) == {first_id}
    assert rows[first_id].status == "embedded"
    assert [p.chunk_id for p in await repo.pending_batch(CONFIG, limit=5)] == [second_id, third_id]


async def test_database_error_mid_batch_rolls_back_only_that_batch(db_session: AsyncSession) -> None:
    paper = await _paper(db_session)
    first, second = await _chunks(db_session, paper, ["one", "two"])
    first_id = first.id
    repo = EmbeddingRepository(db_session)
    await repo.save_results(CONFIG, [_embedded(first)])
    await db_session.commit()

    # Bypasses Python validation on purpose: the database itself must refuse a NaN vector.
    nan = EmbeddingRecord(second.id, "embedded", None, [float("nan")] + [0.1] * 383, 5, input_sha256(second.text))
    with pytest.raises(Exception, match="NaN not allowed"):
        await repo._save_one(CONFIG, nan)
    await db_session.rollback()
    assert set(await _rows(db_session)) == {first_id}


@pytest.mark.parametrize(
    ("record", "message"),
    [
        (EmbeddingRecord(uuid.uuid4(), "embedded", None, [0.1] * 385, 5, "a" * 64), "385 dimensions"),
        (EmbeddingRecord(uuid.uuid4(), "embedded", None, [float("inf")] + [0.1] * 383, 5, "a" * 64), "non-finite"),
        (EmbeddingRecord(uuid.uuid4(), "embedded", None, None, 5, "a" * 64), "needs a vector"),
        (EmbeddingRecord(uuid.uuid4(), "embedded", None, [0.1] * 384, 0, "a" * 64), "positive input_token_count"),
        (EmbeddingRecord(uuid.uuid4(), "skipped", "model_error", None, 5, "a" * 64), "skip reason"),
        (EmbeddingRecord(uuid.uuid4(), "failed", None, None, 5, "a" * 64), "failure reason"),
        (EmbeddingRecord(uuid.uuid4(), "skipped", "empty", None, -1, "a" * 64), "must not be negative"),
        (EmbeddingRecord(uuid.uuid4(), "done", None, None, 5, "a" * 64), "unknown embedding status"),
    ],
)
def test_validate_record_rejects_invalid_records(record: EmbeddingRecord, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        validate_record(record)


def test_empty_chunk_record_with_zero_tokens_is_valid() -> None:
    validate_record(EmbeddingRecord(uuid.uuid4(), "skipped", "empty", None, 0, input_sha256("   ")))


# --- status report ------------------------------------------------------------------------------


async def test_status_counts_are_owner_scoped_and_list_every_problem(db_session: AsyncSession) -> None:
    paper = await _paper(db_session)
    chunks = await _chunks(db_session, paper, ["a", "b", "c", "d", "e"])
    repo = EmbeddingRepository(db_session)
    await repo.save_results(
        CONFIG,
        [
            _embedded(chunks[0]),
            EmbeddingRecord(chunks[1].id, "skipped", "too_long", None, 731, input_sha256("b")),
            EmbeddingRecord(chunks[2].id, "skipped", "empty", None, 0, input_sha256("c")),
            _failed(chunks[3]),
        ],
    )
    await db_session.commit()
    counts = await repo.status_counts_owned(paper.id, await _owner_of(db_session, paper), CONFIG)
    assert (counts.total_chunks, counts.embedded, counts.skipped_too_long, counts.skipped_empty, counts.failed) == (
        5, 1, 1, 1, 1
    )
    assert counts.pending == 1
    assert [(p.chunk_index, p.status, p.reason, p.input_token_count) for p in counts.problems] == [
        (1, "skipped", "too_long", 731),
        (2, "skipped", "empty", 0),
        (3, "failed", "model_error", 9),
    ]

    stranger = await repo.status_counts_owned(paper.id, uuid.uuid4(), CONFIG)
    assert (stranger.total_chunks, stranger.embedded, stranger.problems) == (0, 0, [])


async def test_sql_text_hash_matches_python_for_non_ascii_text(db_session: AsyncSession) -> None:
    paper = await _paper(db_session)
    sample = "Résumé • naïve – “quotes” ∑ 数据 \U0001f600"
    await _chunks(db_session, paper, [sample])
    sql_hash = (
        await db_session.execute(
            select(func.encode(func.sha256(func.convert_to(PaperChunk.text, "UTF8")), "hex"))
        )
    ).scalar_one()
    assert sql_hash == input_sha256(sample)


def test_pending_chunk_is_a_plain_value_object() -> None:
    chunk = PendingChunk(uuid.uuid4(), uuid.uuid4(), 0, "t")
    with pytest.raises(AttributeError):
        chunk.text = "changed"  # type: ignore[misc]


# --- E3: bounded retries (max_attempts) ------------------------------------------------------------


async def test_pending_batch_max_attempts_boundary_and_none_keeps_the_old_behaviour(db_session: AsyncSession) -> None:
    paper = await _paper(db_session)
    chunks = await _chunks(db_session, paper, ["one try", "two tries", "three tries", "skipped", "done", "new"])
    repo = EmbeddingRepository(db_session)
    await repo.save_results(
        CONFIG,
        [
            _failed(chunks[0]), _failed(chunks[1]), _failed(chunks[2]),
            EmbeddingRecord(chunks[3].id, "skipped", "too_long", None, 600, input_sha256("skipped")),
            _embedded(chunks[4]),
        ],
    )
    await db_session.commit()
    for chunk, attempts in ((chunks[1], 2), (chunks[2], 3)):
        await db_session.execute(
            update(PaperChunkEmbedding).where(PaperChunkEmbedding.chunk_id == chunk.id).values(attempts=attempts)
        )
    await db_session.commit()

    async def pending(**kwargs) -> list[str]:
        return [p.text for p in await repo.pending_batch(CONFIG, limit=50, **kwargs)]

    # attempts < max_attempts only; skipped and embedded rows are never pending, with or without a limit.
    assert await pending(max_attempts=3) == ["one try", "two tries", "new"]
    assert await pending(max_attempts=2) == ["one try", "new"]
    assert await pending(max_attempts=1) == ["new"]
    assert await pending(max_attempts=10) == ["one try", "two tries", "three tries", "new"]
    assert await pending() == await pending(max_attempts=None) == ["one try", "two tries", "three tries", "new"]
    with pytest.raises(ValueError, match="max_attempts"):
        await pending(max_attempts=0)


# --- E6: deleting exhausted rows (reset) -----------------------------------------------------------


async def test_delete_exhausted_deletes_only_exhausted_rows_of_that_paper_owner_and_config(
    db_session: AsyncSession,
) -> None:
    paper = await _paper(db_session)
    owner = await _owner_of(db_session, paper)
    chunks = await _chunks(db_session, paper, ["at limit", "over limit", "attempts left", "skipped", "done"])
    stranger_paper = await _paper(db_session, email="s@example.com")
    (strangers_chunk,) = await _chunks(db_session, stranger_paper, ["stranger's exhausted"])
    repo = EmbeddingRepository(db_session)
    await repo.save_results(
        CONFIG,
        [
            _failed(chunks[0]), _failed(chunks[1]), _failed(chunks[2]),
            EmbeddingRecord(chunks[3].id, "skipped", "too_long", None, 600, input_sha256("skipped")),
            _embedded(chunks[4]),
            _failed(strangers_chunk),
        ],
    )
    await repo.save_results("other-model@0000000:text-v1", [_failed(chunks[0])])  # another configuration
    await db_session.commit()
    attempts = {chunks[0].id: 3, chunks[1].id: 5, chunks[2].id: 2, chunks[3].id: 3, chunks[4].id: 3,
                strangers_chunk.id: 3}
    # By chunk id, so the other configuration's row is exhausted too (3): it must survive.
    # Skipped/embedded rows get attempts 3 as well: only status 'failed' may match.
    for chunk_id, value in attempts.items():
        await db_session.execute(update(PaperChunkEmbedding).where(PaperChunkEmbedding.chunk_id == chunk_id)
                                 .values(attempts=value))
    await db_session.commit()

    async def all_rows() -> set[tuple]:
        db_session.expunge_all()
        rows = await db_session.execute(
            select(PaperChunkEmbedding.chunk_id, PaperChunkEmbedding.embedding_config, PaperChunkEmbedding.status,
                   PaperChunkEmbedding.attempts)
        )
        return {tuple(r) for r in rows}

    before, chunks_before = await all_rows(), await _chunk_state(db_session)

    with pytest.raises(ValueError, match="max_attempts"):
        await repo.delete_exhausted(CONFIG, paper_id=paper.id, owner_id=owner, max_attempts=0)
    # Wrong owner, wrong paper id: nothing matches.
    assert await repo.delete_exhausted(CONFIG, paper_id=paper.id, owner_id=uuid.uuid4(), max_attempts=3) == 0
    assert await repo.delete_exhausted(CONFIG, paper_id=uuid.uuid4(), owner_id=owner, max_attempts=3) == 0
    assert await all_rows() == before

    deleted = await repo.delete_exhausted(CONFIG, paper_id=paper.id, owner_id=owner, max_attempts=3)
    await db_session.commit()
    assert deleted == 2
    assert before - await all_rows() == {(chunks[0].id, CONFIG, "failed", 3), (chunks[1].id, CONFIG, "failed", 5)}
    assert await _chunk_state(db_session) == chunks_before  # paper_chunks untouched
    # The boundary: with a higher limit, attempts 2 is not exhausted; with limit 2 it is.
    assert await repo.delete_exhausted(CONFIG, paper_id=paper.id, owner_id=owner, max_attempts=3) == 0
    assert await repo.delete_exhausted(CONFIG, paper_id=paper.id, owner_id=owner, max_attempts=2) == 1
    await db_session.commit()
    remaining = await all_rows()
    assert (chunks[0].id, "other-model@0000000:text-v1", "failed", 3) in remaining  # other config kept
    assert (strangers_chunk.id, CONFIG, "failed", 3) in remaining  # other owner's paper kept
    assert {r[0] for r in remaining if r[1] == CONFIG} == {chunks[3].id, chunks[4].id, strangers_chunk.id}
