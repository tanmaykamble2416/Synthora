"""RAG service on REAL Day 8 retrieval (Day 9, Phases E + F), on the test database.

RetrievalService (keyword, vector and hybrid; the fake embedding model for the vector side) feeds
RagService with the fake LLM. Checked here: ownership and filters come from retrieval, citations
carry the database's metadata, nothing is written, and no database transaction (nor any lock on
users) is held while the LLM generates.
"""

import asyncio
import threading
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from sqlalchemy import select, text
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.exceptions import NotFoundError
from app.models import Paper, PaperChunk, PaperChunkEmbedding
from app.services.embedding_provider import BGE_SMALL_EN_V1_5, EmbeddingProviderHolder
from app.services.rag_context import ESTIMATE_COUNTER
from app.services.rag_service import RagService
from app.services.retrieval_service import RetrievalService
from tests.fake_embeddings import FakeEmbeddingProvider, fake_vector
from tests.fake_llm import FakeLLMProvider
from tests.retrieval_seed import add_embedding, make_chunks, make_paper, make_section, make_user, make_workspace

APP_NAME = "synthora-day9-rag-test"
INSTRUCTION = "Represent this sentence for searching relevant passages: "
TEXTS = [
    "Dense passage retrieval outperforms BM25 on open-domain question answering.",
    "| Model | Top-20 accuracy |\n| BM25 | 59.1 |\n| DPR | 78.4 |",
    "Retrieval augmented generation conditions answers on retrieved passages.",
]


@pytest.fixture
async def factory(test_db_url: URL) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine(test_db_url, connect_args={"server_settings": {"application_name": APP_NAME}})
    try:
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()


@pytest.fixture
async def seeded(db_session: AsyncSession) -> dict:
    owner, stranger = await make_user(db_session, "o@example.com"), await make_user(db_session, "s@example.com")
    ws, other_ws = await make_workspace(db_session, owner), await make_workspace(db_session, owner)
    paper = await make_paper(db_session, ws, title="DPR paper")
    section = await make_section(db_session, paper, "Experiments", "4")
    chunks = await make_chunks(db_session, paper, TEXTS, section=section)
    chunks[1].content_type = "table"
    for chunk in chunks:
        await add_embedding(db_session, chunk, fake_vector(INSTRUCTION + chunk.text))
    second = await make_paper(db_session, other_ws)
    (second_chunk,) = await make_chunks(db_session, second, ["Dense passage retrieval in another workspace."])
    await add_embedding(db_session, second_chunk, fake_vector(INSTRUCTION + second_chunk.text))
    hidden = await make_paper(db_session, ws, status="processing")
    (hidden_chunk,) = await make_chunks(db_session, hidden, ["Dense passage retrieval while re-extracting."])
    theirs = await make_paper(db_session, await make_workspace(db_session, stranger))
    (their_chunk,) = await make_chunks(db_session, theirs, ["Dense passage retrieval for strangers only."])
    await add_embedding(db_session, their_chunk, fake_vector(INSTRUCTION + their_chunk.text))
    await db_session.commit()
    return {"owner": owner.id, "stranger": stranger.id, "ws": ws.id, "other_ws": other_ws.id, "paper": paper.id,
            "chunks": [c.id for c in chunks], "second": second_chunk.id, "hidden": hidden_chunk.id,
            "theirs": their_chunk.id, "theirs_paper": theirs.id}


def _rag(factory, llm) -> RagService:
    holder = EmbeddingProviderHolder(lambda: FakeEmbeddingProvider(query_instruction=INSTRUCTION),
                                     spec=BGE_SMALL_EN_V1_5, model_dir=Path("unused"))

    async def counter():
        return ESTIMATE_COUNTER

    return RagService(RetrievalService(factory, holder), llm, token_budget=6000, counter_loader=counter)


async def _snapshot(db: AsyncSession) -> tuple:
    db.expunge_all()
    chunks = (await db.execute(select(PaperChunk.id, PaperChunk.text, PaperChunk.updated_at))).all()
    rows = (await db.execute(select(PaperChunkEmbedding.chunk_id, PaperChunkEmbedding.status,
                                    PaperChunkEmbedding.attempts, PaperChunkEmbedding.updated_at))).all()
    return sorted(map(tuple, chunks)), sorted(map(tuple, rows))


def _cite_all(request) -> str:
    labels = [line.split('"')[1] for line in request.messages[1].content.splitlines() if line.startswith("<source id=")]
    return "Answer " + "".join(f"[{label}]" for label in labels) + "."


@pytest.mark.parametrize("mode", ["keyword", "vector", "hybrid"])
async def test_every_mode_answers_from_the_owners_chunks_only(factory, db_session, seeded, mode) -> None:
    llm = FakeLLMProvider(_cite_all)
    outcome = await _rag(factory, llm).ask(owner_id=seeded["owner"], question="dense passage retrieval",
                                           mode=mode, top_k=8)
    assert outcome.status == "answered" and outcome.llm_called and outcome.citations
    cited = {c.source.hit.chunk.chunk_id for c in outcome.citations}
    assert seeded["theirs"] not in cited and seeded["hidden"] not in cited  # ownership + processed only
    prompt = llm.requests[0].messages[1].content
    assert "strangers only" not in prompt and "re-extracting" not in prompt
    rows = {r.id: r for r in (await db_session.execute(
        select(PaperChunk.id, PaperChunk.text, PaperChunk.page_start, PaperChunk.page_end, PaperChunk.content_type,
               PaperChunk.chunk_index, PaperChunk.paper_id, Paper.title, Paper.workspace_id)
        .join(Paper, Paper.id == PaperChunk.paper_id))).all()}
    for citation in outcome.citations:
        chunk, row = citation.source.hit.chunk, rows[citation.source.hit.chunk.chunk_id]
        assert (chunk.text, chunk.page_start, chunk.page_end, chunk.content_type, chunk.chunk_index, chunk.paper_id,
                chunk.paper_title, chunk.workspace_id) == (row.text, row.page_start, row.page_end, row.content_type,
                                                           row.chunk_index, row.paper_id, row.title,
                                                           row.workspace_id)


async def test_filters_narrow_and_foreign_filters_are_404_without_an_llm_call(factory, seeded) -> None:
    llm = FakeLLMProvider(_cite_all)
    rag = _rag(factory, llm)
    in_other = await rag.ask(owner_id=seeded["owner"], question="dense passage retrieval", mode="keyword", top_k=8,
                             workspace_id=seeded["other_ws"])
    assert {c.source.hit.chunk.chunk_id for c in in_other.citations} == {seeded["second"]}
    in_paper = await rag.ask(owner_id=seeded["owner"], question="retrieval", mode="hybrid", top_k=8,
                             paper_id=seeded["paper"])
    assert {c.source.hit.chunk.paper_id for c in in_paper.citations} == {seeded["paper"]}
    calls = len(llm.requests)
    for filters in ({"workspace_id": uuid.uuid4()}, {"paper_id": seeded["theirs_paper"]},
                    {"workspace_id": seeded["other_ws"], "paper_id": seeded["paper"]}):
        with pytest.raises(NotFoundError):
            await rag.ask(owner_id=seeded["owner"], question="retrieval", mode="hybrid", top_k=8, **filters)
    assert len(llm.requests) == calls  # no LLM call for a 404


async def test_no_matches_return_no_relevant_sources_without_a_call(factory, seeded) -> None:
    llm = FakeLLMProvider("never")
    outcome = await _rag(factory, llm).ask(owner_id=seeded["owner"], question="zzzznotaword", mode="keyword")
    assert (outcome.status, outcome.llm_called, outcome.citations) == ("no_relevant_sources", False, ())
    nobody = await _rag(factory, llm).ask(owner_id=uuid.uuid4(), question="dense retrieval", mode="hybrid")
    assert nobody.status == "no_relevant_sources" and llm.requests == []


async def test_invented_citations_never_reach_real_chunks(factory, seeded) -> None:
    llm = FakeLLMProvider("Supported [S1]. Invented [S42]. Range [S1-S3].")
    outcome = await _rag(factory, llm).ask(owner_id=seeded["owner"], question="dense passage retrieval",
                                           mode="hybrid", top_k=8)
    assert outcome.answer == "Supported [S1]. Invented. Range."
    assert [c.citation_id for c in outcome.citations] == ["S1"]
    assert {w.code for w in outcome.citation_warnings} == {"unknown_source", "malformed_marker"}


async def test_no_transaction_or_users_lock_is_held_while_the_llm_generates(factory, seeded, test_db_url) -> None:
    observed: list = []

    def probe(request) -> str:
        # Runs on the event loop inside generate(): query from another thread with its own loop.
        async def look():
            engine = create_async_engine(test_db_url, poolclass=NullPool)
            try:
                async with engine.connect() as conn:
                    states = [r[0] for r in await conn.execute(
                        text("SELECT state FROM pg_stat_activity WHERE application_name = :n"), {"n": APP_NAME})]
                    lock_sql = text(
                        "SELECT count(*) FROM pg_locks l JOIN pg_class c ON c.oid = l.relation "
                        "WHERE l.locktype = 'relation' AND c.relname IN ('users', 'paper_chunks', "
                        "'paper_chunk_embeddings', 'papers', 'workspaces') AND l.pid <> pg_backend_pid()"
                    )
                    locks = (await conn.execute(lock_sql)).scalar_one()
                    return states, locks
            finally:
                await engine.dispose()

        box: dict = {}
        thread = threading.Thread(target=lambda: box.setdefault("v", asyncio.run(look())))
        thread.start()
        thread.join(30)
        observed.append(box["v"])
        return _cite_all(request)

    outcome = await _rag(factory, FakeLLMProvider(probe)).ask(owner_id=seeded["owner"], question="retrieval",
                                                              mode="hybrid", top_k=8)
    assert outcome.status == "answered"
    ((states, locks),) = observed
    assert "idle in transaction" not in states and "active" not in states
    assert locks == 0


async def test_asking_writes_nothing(factory, db_session, seeded) -> None:
    before = await _snapshot(db_session)
    for mode in ("keyword", "vector", "hybrid"):
        await _rag(factory, FakeLLMProvider(_cite_all)).ask(owner_id=seeded["owner"], question="retrieval",
                                                            mode=mode, top_k=8)
    assert await _snapshot(db_session) == before
