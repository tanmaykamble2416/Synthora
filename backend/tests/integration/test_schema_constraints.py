"""Database-level integrity: composite FKs, CHECKs, UNIQUEs and cascades."""

import hashlib
import uuid

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.errors import violated_constraint
from app.models import Paper, PaperChunk, PaperChunkEmbedding, PaperSection, User, Workspace


def _sha(seed: str) -> str:
    return hashlib.sha256(seed.encode()).hexdigest()


async def _user(session: AsyncSession, email: str = "owner@example.com") -> User:
    user = User(email=email, hashed_password="x")
    session.add(user)
    await session.flush()
    return user


async def _workspace(session: AsyncSession, owner: User, name: str = "WS") -> Workspace:
    ws = Workspace(owner_id=owner.id, name=name)
    session.add(ws)
    await session.flush()
    return ws


async def _paper(session: AsyncSession, ws: Workspace, seed: str = "p1") -> Paper:
    paper = Paper(
        workspace_id=ws.id,
        original_filename=f"{seed}.pdf",
        storage_key=f"papers/{uuid.uuid4()}.pdf",
        sha256=_sha(seed),
        file_size_bytes=1024,
    )
    session.add(paper)
    await session.flush()
    return paper


async def _section(session: AsyncSession, paper: Paper, order: int = 0) -> PaperSection:
    section = PaperSection(paper_id=paper.id, order_index=order, text="Intro text", page_start=1, page_end=2)
    session.add(section)
    await session.flush()
    return section


def _chunk(paper: Paper, *, index: int = 0, section_id: uuid.UUID | None = None, **overrides) -> PaperChunk:
    values = dict(
        paper_id=paper.id,
        workspace_id=paper.workspace_id,
        section_id=section_id,
        chunk_index=index,
        text="chunk text",
        token_count=3,
        token_count_method="word_proxy",
        page_start=1,
        page_end=1,
    )
    values.update(overrides)
    return PaperChunk(**values)


async def _expect_violation(session: AsyncSession, obj: object, constraint: str) -> None:
    session.add(obj)
    with pytest.raises(IntegrityError) as exc_info:
        await session.flush()
    assert violated_constraint(exc_info.value) == constraint
    await session.rollback()


# --- Paper <-> section integrity (the key Day 2 correction) -----------------------


async def test_chunk_cannot_reference_section_of_another_paper(db_session: AsyncSession) -> None:
    ws = await _workspace(db_session, await _user(db_session))
    paper_a = await _paper(db_session, ws, "a")
    paper_b = await _paper(db_session, ws, "b")
    section_of_b = await _section(db_session, paper_b)

    await _expect_violation(
        db_session,
        _chunk(paper_a, section_id=section_of_b.id),
        "fk_paper_chunks_section_id_paper_id_paper_sections",
    )


async def test_chunk_can_reference_section_of_its_own_paper(db_session: AsyncSession) -> None:
    ws = await _workspace(db_session, await _user(db_session))
    paper = await _paper(db_session, ws)
    section = await _section(db_session, paper)
    chunk = _chunk(paper, section_id=section.id)
    db_session.add(chunk)
    await db_session.commit()
    assert chunk.section_id == section.id


async def test_chunk_without_section_is_allowed(db_session: AsyncSession) -> None:
    ws = await _workspace(db_session, await _user(db_session))
    paper = await _paper(db_session, ws)
    db_session.add(_chunk(paper, section_id=None))
    await db_session.commit()


async def test_deleting_section_nulls_only_section_id(db_session: AsyncSession) -> None:
    ws = await _workspace(db_session, await _user(db_session))
    paper = await _paper(db_session, ws)
    section = await _section(db_session, paper)
    chunk = _chunk(paper, section_id=section.id)
    db_session.add(chunk)
    await db_session.commit()
    chunk_id = chunk.id

    # Raw SQL delete so the database (not the ORM) performs the ON DELETE action.
    await db_session.execute(text("DELETE FROM paper_sections WHERE id = :id"), {"id": section.id})
    await db_session.commit()

    row = (
        await db_session.execute(
            text("SELECT paper_id, workspace_id, section_id FROM paper_chunks WHERE id = :id"),
            {"id": chunk_id},
        )
    ).one()
    assert row.section_id is None
    assert row.paper_id == paper.id
    assert row.workspace_id == ws.id


# --- Paper <-> workspace integrity on chunks ----------------------------------------


async def test_chunk_workspace_must_match_paper_workspace(db_session: AsyncSession) -> None:
    owner = await _user(db_session)
    ws1 = await _workspace(db_session, owner, "one")
    ws2 = await _workspace(db_session, owner, "two")
    paper = await _paper(db_session, ws1)

    await _expect_violation(
        db_session, _chunk(paper, workspace_id=ws2.id), "fk_paper_chunks_paper_id_workspace_id_papers"
    )


async def test_orm_relationship_fills_both_composite_fk_columns(db_session: AsyncSession) -> None:
    ws = await _workspace(db_session, await _user(db_session))
    paper = await _paper(db_session, ws)
    chunk = PaperChunk(
        paper=paper, chunk_index=0, text="t", token_count=1, token_count_method="word_proxy", page_start=1, page_end=1
    )
    db_session.add(chunk)
    await db_session.commit()
    assert (chunk.paper_id, chunk.workspace_id) == (paper.id, ws.id)


# --- CHECK / UNIQUE constraints -----------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "constraint"),
    [
        ({"page_start": 3, "page_end": 2}, "ck_paper_chunks_page_range_valid"),
        ({"page_start": 0, "page_end": 1}, "ck_paper_chunks_page_range_valid"),
        ({"token_count": 0}, "ck_paper_chunks_token_count_positive"),
        ({"chunk_index": -1}, "ck_paper_chunks_chunk_index_non_negative"),
        ({"token_count_method": "words"}, "ck_paper_chunks_token_count_method_valid"),
        ({"token_count_method": "tokenizer"}, "ck_paper_chunks_token_count_method_valid"),
        ({"token_count_method": ""}, "ck_paper_chunks_token_count_method_valid"),
        ({"content_type": "image"}, "ck_paper_chunks_content_type_valid"),
        ({"content_type": ""}, "ck_paper_chunks_content_type_valid"),
    ],
)
async def test_chunk_check_constraints(db_session: AsyncSession, overrides: dict, constraint: str) -> None:
    ws = await _workspace(db_session, await _user(db_session))
    paper = await _paper(db_session, ws)
    await _expect_violation(db_session, _chunk(paper, **overrides), constraint)


async def test_duplicate_chunk_index_per_paper_rejected(db_session: AsyncSession) -> None:
    ws = await _workspace(db_session, await _user(db_session))
    paper = await _paper(db_session, ws)
    db_session.add(_chunk(paper, index=0))
    await db_session.flush()
    await _expect_violation(db_session, _chunk(paper, index=0), "uq_paper_chunks_paper_id_chunk_index")


async def test_section_page_range_checked(db_session: AsyncSession) -> None:
    ws = await _workspace(db_session, await _user(db_session))
    paper = await _paper(db_session, ws)
    bad = PaperSection(paper_id=paper.id, order_index=0, text="x", page_start=5, page_end=4)
    await _expect_violation(db_session, bad, "ck_paper_sections_page_range_valid")


async def test_section_type_checked(db_session: AsyncSession) -> None:
    ws = await _workspace(db_session, await _user(db_session))
    paper = await _paper(db_session, ws)
    bad = PaperSection(paper_id=paper.id, order_index=0, text="x", page_start=1, page_end=1, section_type="poem")
    await _expect_violation(db_session, bad, "ck_paper_sections_section_type_valid")


async def test_duplicate_paper_in_same_workspace_rejected_but_allowed_elsewhere(
    db_session: AsyncSession,
) -> None:
    owner = await _user(db_session)
    ws1 = await _workspace(db_session, owner, "one")
    ws2 = await _workspace(db_session, owner, "two")
    await _paper(db_session, ws1, "same-file")
    await _paper(db_session, ws2, "same-file")  # allowed: different workspace
    duplicate = Paper(
        workspace_id=ws1.id,
        original_filename="copy.pdf",
        storage_key=f"papers/{uuid.uuid4()}.pdf",
        sha256=_sha("same-file"),
        file_size_bytes=10,
    )
    await _expect_violation(db_session, duplicate, "uq_papers_workspace_id_sha256")


@pytest.mark.parametrize(
    ("overrides", "constraint"),
    [
        ({"status": "done"}, "ck_papers_status_valid"),
        ({"sha256": "NOT-HEX"}, "ck_papers_sha256_hex"),
        ({"file_size_bytes": 0}, "ck_papers_file_size_positive"),
        ({"publication_year": 1500}, "ck_papers_publication_year_range"),
    ],
)
async def test_paper_check_constraints(db_session: AsyncSession, overrides: dict, constraint: str) -> None:
    ws = await _workspace(db_session, await _user(db_session))
    values = dict(
        workspace_id=ws.id,
        original_filename="x.pdf",
        storage_key=f"papers/{uuid.uuid4()}.pdf",
        sha256=_sha("x"),
        file_size_bytes=10,
    )
    values.update(overrides)
    await _expect_violation(db_session, Paper(**values), constraint)


async def test_email_must_be_lowercase_at_db_level(db_session: AsyncSession) -> None:
    await _expect_violation(
        db_session, User(email="Mixed@Example.com", hashed_password="x"), "ck_users_email_lowercase"
    )


async def test_workspace_name_unique_per_owner_case_insensitive(db_session: AsyncSession) -> None:
    owner = await _user(db_session)
    other = await _user(db_session, "other@example.com")
    await _workspace(db_session, owner, "Deep Learning")
    await _workspace(db_session, other, "Deep Learning")  # allowed: different owner
    await _expect_violation(
        db_session, Workspace(owner_id=owner.id, name="deep learning"), "uq_workspaces_owner_id_lower_name"
    )


async def test_blank_workspace_name_rejected(db_session: AsyncSession) -> None:
    owner = await _user(db_session)
    await _expect_violation(db_session, Workspace(owner_id=owner.id, name="   "), "ck_workspaces_name_not_blank")


# --- Cascades -----------------------------------------------------------------------


async def test_deleting_user_cascades_to_everything(db_session: AsyncSession) -> None:
    owner = await _user(db_session)
    survivor = await _user(db_session, "survivor@example.com")
    ws = await _workspace(db_session, owner)
    paper = await _paper(db_session, ws)
    section = await _section(db_session, paper)
    db_session.add(_chunk(paper, section_id=section.id))
    survivor_ws = await _workspace(db_session, survivor, "kept")
    await db_session.commit()

    await db_session.execute(text("DELETE FROM users WHERE id = :id"), {"id": owner.id})
    await db_session.commit()

    for model in (Paper, PaperSection, PaperChunk):
        assert (await db_session.execute(select(func.count()).select_from(model))).scalar_one() == 0
    remaining = (await db_session.execute(select(Workspace.id))).scalars().all()
    assert remaining == [survivor_ws.id]


# --- Day 6: provenance and references -------------------------------------------------------
# These include the NULL cases on purpose: a comparison with NULL yields NULL, which a
# CHECK constraint accepts, so each constraint must test IS NOT NULL explicitly.


@pytest.mark.parametrize(
    ("values", "valid"),
    [
        ({}, True),
        ({"structure_source": "grobid", "grobid_outcome": "used"}, True),
        ({"structure_source": "page_fallback", "grobid_outcome": "disabled"}, True),
        ({"structure_source": "page_fallback", "grobid_outcome": "timeout"}, True),
        ({"structure_source": "grobid"}, False),
        ({"grobid_outcome": "used"}, False),
        ({"structure_source": "page_fallback"}, False),
        ({"grobid_outcome": "timeout"}, False),
        ({"structure_source": "grobid", "grobid_outcome": "timeout"}, False),
        ({"structure_source": "page_fallback", "grobid_outcome": "used"}, False),
        ({"structure_source": "ocr", "grobid_outcome": "used"}, False),
        ({"structure_source": "page_fallback", "grobid_outcome": "maybe"}, False),
        ({"last_extraction_failure_code": "pdf_encrypted"}, True),
        ({"last_extraction_failure_code": "nope"}, False),
    ],
)
async def test_paper_provenance_constraints(db_session: AsyncSession, values: dict, valid: bool) -> None:
    ws = await _workspace(db_session, await _user(db_session))
    paper = await _paper(db_session, ws)
    paper_id = paper.id  # read before commit: attributes expire on commit
    await db_session.commit()
    stmt = text(
        "UPDATE papers SET " + ", ".join(f"{k} = :{k}" for k in values) + " WHERE id = :id"
    ) if values else text("UPDATE papers SET title = title WHERE id = :id")
    if valid:
        await db_session.execute(stmt, {**values, "id": paper_id})
        await db_session.commit()
    else:
        with pytest.raises(IntegrityError) as exc_info:
            await db_session.execute(stmt, {**values, "id": paper_id})
        assert violated_constraint(exc_info.value).startswith("ck_papers_")
        await db_session.rollback()


@pytest.mark.parametrize(
    ("values", "constraint"),
    [
        ({"raw_text": None, "title": None}, "ck_paper_references_has_content"),
        ({"page_start": 2, "page_end": None}, "ck_paper_references_page_range_valid"),
        ({"page_start": None, "page_end": 2}, "ck_paper_references_page_range_valid"),
        ({"page_start": 3, "page_end": 2}, "ck_paper_references_page_range_valid"),
        ({"page_start": 0, "page_end": 0}, "ck_paper_references_page_range_valid"),
        ({"publication_year": 1700}, "ck_paper_references_publication_year_range"),
        ({"ref_index": -1}, "ck_paper_references_ref_index_non_negative"),
    ],
)
async def test_reference_constraints(db_session: AsyncSession, values: dict, constraint: str) -> None:
    from app.models import PaperReference

    ws = await _workspace(db_session, await _user(db_session))
    paper = await _paper(db_session, ws)
    reference = PaperReference(paper_id=paper.id, ref_index=0, raw_text="r")
    for key, value in values.items():
        setattr(reference, key, value)
    await _expect_violation(db_session, reference, constraint)


async def test_valid_reference_and_unique_index(db_session: AsyncSession) -> None:
    from app.models import PaperReference

    ws = await _workspace(db_session, await _user(db_session))
    paper = await _paper(db_session, ws)
    db_session.add(PaperReference(paper_id=paper.id, ref_index=0, title="t", page_start=2, page_end=3, authors=None))
    await db_session.commit()
    await _expect_violation(
        db_session, PaperReference(paper_id=paper.id, ref_index=0, raw_text="dup"), "uq_paper_references_paper_id_ref_index"
    )


async def test_chunk_without_token_count_method_is_rejected(db_session: AsyncSession) -> None:
    ws = await _workspace(db_session, await _user(db_session))
    paper = await _paper(db_session, ws)
    ids = {"p": paper.id, "w": ws.id}
    await db_session.commit()
    with pytest.raises(IntegrityError) as exc_info:
        await db_session.execute(
            text(
                "INSERT INTO paper_chunks (paper_id, workspace_id, chunk_index, text, token_count, page_start, page_end) "
                "VALUES (:p, :w, 0, 't', 1, 1, 1)"
            ),
            ids,
        )
    assert "token_count_method" in str(exc_info.value.orig)
    await db_session.rollback()


# --- Day 7: paper_chunk_embeddings ------------------------------------------------------------
# NULL cases are included on purpose (a CHECK that evaluates to NULL passes).

_VEC = [0.05] * 384


def _embedding(chunk: PaperChunk, **overrides) -> PaperChunkEmbedding:
    values = dict(
        chunk_id=chunk.id,
        embedding_config="bge-small-en-v1.5@5c38ec7:text-v1",
        status="embedded",
        reason=None,
        embedding=_VEC,
        input_token_count=12,
        input_sha256=_sha("chunk text"),
    )
    values.update(overrides)
    return PaperChunkEmbedding(**values)


async def _stored_chunk(session: AsyncSession) -> PaperChunk:
    owner = await _user(session)
    paper = await _paper(session, await _workspace(session, owner))
    chunk = _chunk(paper)
    session.add(chunk)
    await session.flush()
    return chunk


@pytest.mark.parametrize(
    ("overrides", "constraint"),
    [
        # An unknown status also breaks the status/reason and status/vector rules; any of them may report.
        (
            {"status": "done"},
            (
                "ck_paper_chunk_embeddings_status_valid",
                "ck_paper_chunk_embeddings_reason_matches_status",
                "ck_paper_chunk_embeddings_vector_only_when_embedded",
            ),
        ),
        ({"reason": "too_long"}, "ck_paper_chunk_embeddings_reason_matches_status"),
        ({"status": "skipped", "embedding": None, "reason": None}, "ck_paper_chunk_embeddings_reason_matches_status"),
        ({"status": "skipped", "embedding": None, "reason": "model_error"},
         "ck_paper_chunk_embeddings_reason_matches_status"),
        ({"status": "failed", "embedding": None, "reason": None}, "ck_paper_chunk_embeddings_reason_matches_status"),
        ({"status": "failed", "embedding": None, "reason": "empty", "input_token_count": 0},
         "ck_paper_chunk_embeddings_reason_matches_status"),
        ({"embedding": None}, "ck_paper_chunk_embeddings_vector_only_when_embedded"),
        ({"status": "failed", "reason": "model_error"}, "ck_paper_chunk_embeddings_vector_only_when_embedded"),
        ({"input_token_count": None}, "ck_paper_chunk_embeddings_embedded_has_token_count"),
        ({"input_token_count": 0}, "ck_paper_chunk_embeddings_embedded_has_token_count"),
        ({"status": "failed", "reason": "model_error", "embedding": None, "input_token_count": -1},
         "ck_paper_chunk_embeddings_input_token_count_non_negative"),
        ({"status": "skipped", "reason": "too_long", "embedding": None, "input_token_count": None},
         "ck_paper_chunk_embeddings_too_long_has_token_count"),
        ({"status": "skipped", "reason": "too_long", "embedding": None, "input_token_count": 0},
         "ck_paper_chunk_embeddings_too_long_has_token_count"),
        ({"status": "skipped", "reason": "empty", "embedding": None, "input_token_count": None},
         "ck_paper_chunk_embeddings_empty_has_zero_tokens"),
        ({"status": "skipped", "reason": "empty", "embedding": None, "input_token_count": 2},
         "ck_paper_chunk_embeddings_empty_has_zero_tokens"),
        ({"input_sha256": "A" * 64}, "ck_paper_chunk_embeddings_input_sha256_hex"),
        ({"embedding_config": ""}, "ck_paper_chunk_embeddings_embedding_config_not_empty"),
        ({"attempts": 0}, "ck_paper_chunk_embeddings_attempts_positive"),
    ],
)
async def test_embedding_check_constraints(
    db_session: AsyncSession, overrides: dict, constraint: str | tuple[str, ...]
) -> None:
    chunk = await _stored_chunk(db_session)
    db_session.add(_embedding(chunk, **overrides))
    with pytest.raises(IntegrityError) as exc_info:
        await db_session.flush()
    expected = constraint if isinstance(constraint, tuple) else (constraint,)
    assert violated_constraint(exc_info.value) in expected
    await db_session.rollback()


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"status": "skipped", "reason": "too_long", "embedding": None, "input_token_count": 513},
        {"status": "skipped", "reason": "empty", "embedding": None, "input_token_count": 0},
        {"status": "failed", "reason": "model_error", "embedding": None, "input_token_count": None},
        {"status": "failed", "reason": "invalid_output", "embedding": None, "input_token_count": 40},
    ],
)
async def test_valid_embedding_rows_are_accepted(db_session: AsyncSession, overrides: dict) -> None:
    chunk = await _stored_chunk(db_session)
    db_session.add(_embedding(chunk, **overrides))
    await db_session.commit()
    row = (await db_session.execute(select(PaperChunkEmbedding))).scalar_one()
    assert row.attempts == 1
    if row.status == "embedded":
        assert len(row.embedding) == 384


@pytest.mark.parametrize(
    ("vector", "message"),
    [([0.1] * 383, "expected 384 dimensions"), ([0.1] * 385, "expected 384 dimensions"),
     ([float("nan")] + [0.1] * 383, "NaN not allowed"), ([float("inf")] + [0.1] * 383, "infinite value")],
)
async def test_database_rejects_wrong_dimension_and_non_finite_vectors(
    db_session: AsyncSession, vector: list[float], message: str
) -> None:
    chunk = await _stored_chunk(db_session)
    db_session.add(_embedding(chunk, embedding=vector))
    with pytest.raises(DBAPIError) as exc_info:
        await db_session.flush()
    assert message in str(exc_info.value)
    await db_session.rollback()


async def test_one_row_per_chunk_and_config(db_session: AsyncSession) -> None:
    chunk = await _stored_chunk(db_session)
    db_session.add(_embedding(chunk))
    await db_session.commit()
    db_session.add(_embedding(chunk, embedding_config="other-model@abc:text-v1"))  # another config is fine
    await db_session.commit()
    await _expect_violation(db_session, _embedding(chunk), "pk_paper_chunk_embeddings")


async def test_deleting_chunks_cascades_to_embeddings_but_not_the_reverse(db_session: AsyncSession) -> None:
    owner = await _user(db_session)
    paper = await _paper(db_session, await _workspace(db_session, owner))
    kept, deleted = _chunk(paper, index=0, text="kept"), _chunk(paper, index=1, text="deleted")
    db_session.add_all([kept, deleted])
    await db_session.flush()
    db_session.add_all([_embedding(kept), _embedding(deleted)])
    await db_session.commit()

    await db_session.execute(text("DELETE FROM paper_chunk_embeddings WHERE chunk_id = :id"), {"id": kept.id})
    await db_session.execute(text("DELETE FROM paper_chunks WHERE id = :id"), {"id": deleted.id})
    await db_session.commit()

    chunks = (await db_session.execute(select(PaperChunk.id, PaperChunk.text))).all()
    assert chunks == [(kept.id, "kept")]  # deleting an embedding never touches its chunk
    assert (await db_session.execute(select(func.count()).select_from(PaperChunkEmbedding))).scalar_one() == 0

    db_session.add(_embedding(kept))
    await db_session.commit()
    await db_session.execute(text("DELETE FROM users WHERE id = :id"), {"id": owner.id})
    await db_session.commit()
    for model in (PaperChunk, PaperChunkEmbedding):
        assert (await db_session.execute(select(func.count()).select_from(model))).scalar_one() == 0
