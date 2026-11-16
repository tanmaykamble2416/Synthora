"""RetrievalRepository (Day 8): owner-scoped vector and keyword SQL on the test database.

Vectors are hand-picked unit directions, so the expected cosine order is exact.
"""

import uuid
from dataclasses import dataclass, fields

import pytest
from sqlalchemy import event, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import PaperChunk, Workspace
from app.repositories.retrieval_repository import ChunkMatch, RetrievalRepository
from tests.retrieval_seed import (
    CONFIG,
    OTHER_CONFIG,
    add_embedding,
    cosine,
    make_chunks,
    make_paper,
    make_section,
    make_user,
    make_workspace,
    unit,
)

QUERY = unit(1, 0, 0)


@dataclass
class World:
    owner: uuid.UUID
    stranger: uuid.UUID
    ws1: uuid.UUID
    ws2: uuid.UUID
    p1: uuid.UUID  # ws1, processed
    p2: uuid.UUID  # ws1, processed
    p4: uuid.UUID  # ws2, processed
    chunks: dict[str, uuid.UUID]


@pytest.fixture
async def world(db_session: AsyncSession) -> World:
    owner = await make_user(db_session, "owner@example.com")
    stranger = await make_user(db_session, "stranger@example.com")
    ws1, ws2 = await make_workspace(db_session, owner), await make_workspace(db_session, owner)
    p1 = await make_paper(db_session, ws1, title="Retrieval survey")
    section = await make_section(db_session, p1, "Methods", "2")
    p2 = await make_paper(db_session, ws1)
    p3 = await make_paper(db_session, ws1, status="uploaded")
    p4 = await make_paper(db_session, ws2)
    theirs = await make_paper(db_session, await make_workspace(db_session, stranger))

    c = {}
    (c["best"], c["good"], c["far"]) = await make_chunks(db_session, p1, [
        "Retrieval augmented generation grounds answers in retrieved passages",
        "Dense retrieval with dual encoders",
        "Cooking pasta",
    ], section=section)
    (c["skipped"], c["failed"], c["other_config"], c["no_row"]) = await make_chunks(db_session, p2, [
        "Retrieval benchmark tables too long for the model",
        "Retrieval failure case",
        "Retrieval under another model",
        "Retrieval chunk that was never embedded",
    ])
    (c["unprocessed"],) = await make_chunks(db_session, p3, ["Retrieval in an unprocessed paper"])
    (c["ws2"],) = await make_chunks(db_session, p4, ["Retrieval in the second workspace"])
    (c["strangers"],) = await make_chunks(db_session, theirs, ["Retrieval augmented generation for strangers"])

    await add_embedding(db_session, c["best"], unit(1, 0.1, 0))
    await add_embedding(db_session, c["good"], unit(1, 1, 0))
    await add_embedding(db_session, c["far"], unit(0, 0, 1))
    await add_embedding(db_session, c["skipped"], None, status="skipped")
    await add_embedding(db_session, c["failed"], None, status="failed")
    await add_embedding(db_session, c["other_config"], QUERY, config=OTHER_CONFIG)
    await add_embedding(db_session, c["unprocessed"], QUERY)
    await add_embedding(db_session, c["ws2"], unit(1, 0.5, 0))
    await add_embedding(db_session, c["strangers"], QUERY)  # identical to the query
    await db_session.commit()
    return World(owner.id, stranger.id, ws1.id, ws2.id, p1.id, p2.id, p4.id, {k: v.id for k, v in c.items()})


def _ids(matches: list[ChunkMatch]) -> list[uuid.UUID]:
    return [m.chunk_id for m in matches]


async def _vector(session, world, limit=10, **filters) -> list[ChunkMatch]:
    return await RetrievalRepository(session).vector_search(
        QUERY, owner_id=world.owner, embedding_config=CONFIG, limit=limit, **filters
    )


async def _keyword(session, world, query, limit=10, **filters) -> list[ChunkMatch]:
    return await RetrievalRepository(session).keyword_search(query, owner_id=world.owner, limit=limit, **filters)


# --- vector search ----------------------------------------------------------------------------------


async def test_vector_search_ranks_by_cosine_similarity(db_session, world) -> None:
    matches = await _vector(db_session, world)
    c = world.chunks
    assert _ids(matches) == [c["best"], c["ws2"], c["good"], c["far"]]
    expected = {
        c["best"]: unit(1, 0.1, 0), c["ws2"]: unit(1, 0.5, 0), c["good"]: unit(1, 1, 0), c["far"]: unit(0, 0, 1)
    }
    for match in matches:
        assert match.score == pytest.approx(cosine(QUERY, expected[match.chunk_id]), abs=1e-6)  # 1 - distance
    assert matches[-1].score == pytest.approx(0.0, abs=1e-6)  # orthogonal


async def test_vector_search_only_uses_embedded_rows_of_the_active_config(db_session, world) -> None:
    ids = set(_ids(await _vector(db_session, world)))
    c = world.chunks
    assert not ids & {c["skipped"], c["failed"], c["no_row"]}  # no vector, never returned
    assert c["other_config"] not in ids  # identical to the query, but stored for another model
    other = await RetrievalRepository(db_session).vector_search(
        QUERY, owner_id=world.owner, embedding_config=OTHER_CONFIG, limit=10
    )
    assert _ids(other) == [c["other_config"]]


async def test_vector_search_never_returns_other_users_or_unprocessed_papers(db_session, world) -> None:
    ids = set(_ids(await _vector(db_session, world)))
    assert world.chunks["strangers"] not in ids and world.chunks["unprocessed"] not in ids
    theirs = await RetrievalRepository(db_session).vector_search(
        QUERY, owner_id=world.stranger, embedding_config=CONFIG, limit=10
    )
    assert _ids(theirs) == [world.chunks["strangers"]]


async def test_vector_search_filters_by_workspace_and_paper(db_session, world) -> None:
    c = world.chunks
    assert _ids(await _vector(db_session, world, workspace_id=world.ws2)) == [c["ws2"]]
    assert _ids(await _vector(db_session, world, paper_id=world.p1)) == [c["best"], c["good"], c["far"]]
    assert _ids(await _vector(db_session, world, workspace_id=world.ws1, paper_id=world.p1)) == [
        c["best"], c["good"], c["far"]
    ]
    assert await _vector(db_session, world, workspace_id=world.ws2, paper_id=world.p1) == []  # paper not in ws2
    # Someone else's ids only narrow the owner's own data: nothing leaks.
    stranger_ws = (await db_session.execute(text("SELECT workspace_id FROM papers p JOIN workspaces w ON "
                                                 "w.id = p.workspace_id WHERE w.owner_id = :o"),
                                            {"o": world.stranger})).scalar_one()
    assert await _vector(db_session, world, workspace_id=stranger_ws) == []


async def test_vector_search_limit_and_empty_results(db_session, world) -> None:
    assert _ids(await _vector(db_session, world, limit=2)) == [world.chunks["best"], world.chunks["ws2"]]
    nobody = await RetrievalRepository(db_session).vector_search(
        QUERY, owner_id=uuid.uuid4(), embedding_config=CONFIG, limit=10
    )
    assert nobody == []


async def test_vector_search_rejects_bad_vectors_and_limits(db_session, world) -> None:
    repo = RetrievalRepository(db_session)
    for bad in ([1.0] * 383, [float("nan")] + [0.0] * 383, [float("inf")] * 384):
        with pytest.raises(ValueError, match="384 finite values"):
            await repo.vector_search(bad, owner_id=world.owner, embedding_config=CONFIG, limit=5)
    with pytest.raises(ValueError, match="limit"):
        await repo.vector_search(QUERY, owner_id=world.owner, embedding_config=CONFIG, limit=0)


async def test_citation_metadata_is_returned_and_vectors_never_are(db_session, world) -> None:
    best = (await _vector(db_session, world, limit=1))[0]
    assert (best.paper_id, best.workspace_id, best.chunk_index, best.page_start, best.page_end) == (
        world.p1, world.ws1, 0, 1, 2
    )
    assert (best.paper_title, best.paper_filename, best.section_heading, best.section_number) == (
        "Retrieval survey", "paper.pdf", "Methods", "2"
    )
    assert best.text.startswith("Retrieval augmented generation") and best.content_type == "text"
    assert {f.name for f in fields(ChunkMatch)}.isdisjoint({"embedding", "vector", "embedding_config"})


async def test_ownership_ordering_and_limits_are_in_the_sql(db_session, world) -> None:
    statements: list[str] = []

    def capture(conn, cursor, statement, parameters, context, executemany) -> None:
        statements.append(statement)

    engine = db_session.bind.sync_engine
    event.listen(engine, "before_cursor_execute", capture)
    try:
        await _vector(db_session, world, limit=3)
        await _keyword(db_session, world, "retrieval", limit=3)
    finally:
        event.remove(engine, "before_cursor_execute", capture)
    vector_sql, keyword_sql = statements[-2], statements[-1]
    for sql in (vector_sql, keyword_sql):
        assert "workspaces.owner_id = $" in sql and "papers.status = $" in sql  # ownership inside the query
        assert "ORDER BY" in sql and "LIMIT $" in sql  # ranked and limited by PostgreSQL
        assert "paper_chunk_embeddings.embedding," not in sql.split("FROM")[0]  # no vector selected
    assert "<=>" in vector_sql
    assert "websearch_to_tsquery" in keyword_sql and "ts_rank_cd" in keyword_sql


# --- keyword search --------------------------------------------------------------------------------


async def test_keyword_search_finds_and_ranks_relevant_chunks(db_session, world) -> None:
    c = world.chunks
    matches = await _keyword(db_session, world, "retrieval augmented generation")
    assert _ids(matches)[0] == c["best"]  # all three words (stemmed), close together
    assert c["strangers"] not in _ids(matches)
    assert all(0 <= m.score < 1 for m in matches)
    assert [m.score for m in matches] == sorted((m.score for m in matches), reverse=True)
    stemmed = await _keyword(db_session, world, "retrieving answer")  # 'retriev' + 'answer'
    assert _ids(stemmed) == [c["best"]]
    phrase = await _keyword(db_session, world, '"dual encoders"')
    assert _ids(phrase) == [c["good"]]


async def test_keyword_search_needs_no_embedding_row(db_session, world) -> None:
    ids = set(_ids(await _keyword(db_session, world, "retrieval")))
    c = world.chunks
    assert {c["skipped"], c["failed"], c["no_row"], c["other_config"]} <= ids  # skipped chunks stay searchable
    assert c["unprocessed"] not in ids and c["strangers"] not in ids


async def test_keyword_search_filters_and_limits(db_session, world) -> None:
    c = world.chunks
    assert _ids(await _keyword(db_session, world, "retrieval", workspace_id=world.ws2)) == [c["ws2"]]
    in_p2 = set(_ids(await _keyword(db_session, world, "retrieval", paper_id=world.p2)))
    assert in_p2 == {c["skipped"], c["failed"], c["other_config"], c["no_row"]}
    assert len(await _keyword(db_session, world, "retrieval", limit=2)) == 2
    assert await _keyword(db_session, world, "retrieval", workspace_id=world.ws2, paper_id=world.p1) == []


@pytest.mark.parametrize(
    "query",
    ["'; DROP TABLE paper_chunks; --", "retrieval) OR 1=1 --", "(((", "a:* & !b <-> c", '"unterminated',
     "\\x00 \\' %_", "the of and", "-retrieval", "😀 émoji Größe"],
)
async def test_keyword_search_handles_hostile_or_odd_text_safely(db_session, world, query) -> None:
    before = (await db_session.execute(select(func.count()).select_from(PaperChunk))).scalar_one()
    matches = await _keyword(db_session, world, query)  # never raises, never leaks
    assert world.chunks["strangers"] not in _ids(matches)
    assert (await db_session.execute(select(func.count()).select_from(PaperChunk))).scalar_one() == before


async def test_keyword_search_rejects_empty_queries_and_bad_limits(db_session, world) -> None:
    repo = RetrievalRepository(db_session)
    for empty in ("", "   "):
        with pytest.raises(ValueError, match="empty"):
            await repo.keyword_search(empty, owner_id=world.owner, limit=5)
    with pytest.raises(ValueError, match="limit"):
        await repo.keyword_search("retrieval", owner_id=world.owner, limit=0)
    assert await _keyword(db_session, world, "zzzznotaword") == []


async def test_keyword_ranking_puts_the_most_relevant_chunks_first(db_session, world) -> None:
    owner = (await db_session.execute(text("SELECT id FROM users WHERE email = 'owner@example.com'"))).scalar_one()
    ws = (await db_session.execute(text("SELECT id FROM workspaces WHERE owner_id = :o ORDER BY id LIMIT 1"),
                                   {"o": owner})).scalar_one()
    paper = await make_paper(db_session, await db_session.get(Workspace, ws))
    weak, strong, medium = await make_chunks(db_session, paper, [
        "a long passage about many unrelated topics that mentions lexicon once near the end",
        "lexicon lexicon lexicon: a lexicon of lexicon terms",
        "the lexicon and the lexicon again",
    ])
    await db_session.commit()
    ranked = await _keyword(db_session, world, "lexicon")
    assert _ids(ranked) == [strong.id, medium.id, weak.id]
    assert ranked[0].score > ranked[1].score > ranked[2].score
    assert _ids(await _keyword(db_session, world, "lexicon", limit=1)) == [strong.id]  # the limit keeps the best
