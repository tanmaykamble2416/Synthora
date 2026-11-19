"""RAG context from REAL Day 8 retrieval results (Day 9, Phases C + D), on the test database.

RetrievalService.search() (keyword mode without a model; hybrid with the fake embedding model)
feeds build_context(); the sources must carry exactly the database's metadata, never another
user's chunks, and building the context and prompt must change nothing in the database.
"""

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.models import Paper, PaperChunk, PaperChunkEmbedding
from app.services.embedding_provider import BGE_SMALL_EN_V1_5, EmbeddingProviderHolder
from app.services.rag_context import ESTIMATE_COUNTER, build_context, build_context_async
from app.services.rag_prompt import build_messages, render_source
from app.services.retrieval_service import RetrievalService
from tests.fake_embeddings import FakeEmbeddingProvider, fake_vector
from tests.retrieval_seed import add_embedding, make_chunks, make_paper, make_section, make_user, make_workspace

INSTRUCTION = "Represent this sentence for searching relevant passages: "
TEXTS = [
    "Dense passage retrieval outperforms BM25 on open-domain question answering.",
    "| Model | Top-20 accuracy |\n| BM25 | 59.1 |\n| DPR | 78.4 |",
    "Retrieval augmented generation conditions answers on retrieved passages.",
]


@pytest.fixture
async def factory(test_db_url: URL) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine(test_db_url)
    try:
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()


@pytest.fixture
async def seeded(db_session: AsyncSession) -> dict:
    owner, stranger = await make_user(db_session, "o@example.com"), await make_user(db_session, "s@example.com")
    paper = await make_paper(db_session, await make_workspace(db_session, owner), title="DPR paper")
    section = await make_section(db_session, paper, "Experiments", "4")
    chunks = await make_chunks(db_session, paper, TEXTS, section=section)
    chunks[1].content_type = "table"
    for chunk in chunks:
        await add_embedding(db_session, chunk, fake_vector(INSTRUCTION + chunk.text))
    theirs = await make_paper(db_session, await make_workspace(db_session, stranger))
    (their_chunk,) = await make_chunks(db_session, theirs, ["Dense passage retrieval for strangers only."])
    await add_embedding(db_session, their_chunk, fake_vector(INSTRUCTION + their_chunk.text))
    await db_session.commit()
    return {"owner": owner.id, "paper": paper.id, "chunks": [c.id for c in chunks], "theirs": their_chunk.id}


def _service(factory) -> RetrievalService:
    holder = EmbeddingProviderHolder(lambda: FakeEmbeddingProvider(query_instruction=INSTRUCTION),
                                     spec=BGE_SMALL_EN_V1_5, model_dir=Path("unused"))
    return RetrievalService(factory, holder)


async def _snapshot(db: AsyncSession) -> tuple:
    db.expunge_all()
    chunks = (await db.execute(select(PaperChunk.id, PaperChunk.text, PaperChunk.updated_at))).all()
    rows = (await db.execute(select(PaperChunkEmbedding.chunk_id, PaperChunkEmbedding.status,
                                    PaperChunkEmbedding.attempts, PaperChunkEmbedding.updated_at))).all()
    return sorted(map(tuple, chunks)), sorted(map(tuple, rows))


@pytest.mark.parametrize("mode", ["keyword", "hybrid"])
async def test_sources_carry_the_databases_metadata(factory, db_session, seeded, mode) -> None:
    outcome = await _service(factory).search(owner_id=seeded["owner"], query="dense passage retrieval",
                                             mode=mode, top_k=8)
    context = await build_context_async(outcome.hits, token_budget=6000, counter=ESTIMATE_COUNTER,
                                        render=render_source)
    assert context.sources and [s.label for s in context.sources] == [f"S{i}" for i in
                                                                     range(1, len(context.sources) + 1)]
    assert seeded["theirs"] not in {s.hit.chunk.chunk_id for s in context.sources}  # ownership from retrieval
    rows = {
        r.id: r for r in (await db_session.execute(
            select(PaperChunk.id, PaperChunk.text, PaperChunk.page_start, PaperChunk.page_end,
                   PaperChunk.content_type, PaperChunk.chunk_index, Paper.title)
            .join(Paper, Paper.id == PaperChunk.paper_id).where(PaperChunk.paper_id == seeded["paper"])
        )).all()
    }
    for source in context.sources:
        chunk, row = source.hit.chunk, rows[source.hit.chunk.chunk_id]
        assert (chunk.text, chunk.page_start, chunk.page_end, chunk.content_type, chunk.chunk_index,
                chunk.paper_title) == (row.text, row.page_start, row.page_end, row.content_type, row.chunk_index,
                                       row.title)
        assert (chunk.section_heading, chunk.section_number) == ("Experiments", "4")
        assert source.rendered == render_source(source.label, chunk)
    assert (context.token_method, context.tokens_estimated) == ("estimate:utf8_bytes/3", True)


async def test_the_prompt_from_real_results_contains_the_passages_and_no_one_elses(factory, seeded) -> None:
    outcome = await _service(factory).search(owner_id=seeded["owner"], query="BM25 DPR accuracy", mode="hybrid",
                                             top_k=8)
    context = build_context(outcome.hits, token_budget=6000, counter=ESTIMATE_COUNTER, render=render_source)
    system, user = build_messages("How does DPR compare with BM25?", context)
    table = next(s for s in context.sources if s.hit.chunk.content_type == "table")
    assert table.rendered in user.content and "Type: table" in table.rendered
    assert "| DPR | 78.4 |" in user.content  # table text kept whole
    assert "strangers only" not in user.content and "strangers only" not in system.content


async def test_a_small_budget_excludes_whole_passages_and_reports_them(factory, seeded) -> None:
    outcome = await _service(factory).search(owner_id=seeded["owner"], query="retrieval", mode="keyword", top_k=8)
    assert len(outcome.hits) >= 2
    first_cost = ESTIMATE_COUNTER.count(render_source("S1", outcome.hits[0].chunk))
    context = build_context(outcome.hits, token_budget=first_cost, counter=ESTIMATE_COUNTER, render=render_source)
    assert [s.hit.chunk.chunk_id for s in context.sources] == [outcome.hits[0].chunk.chunk_id]
    assert context.tokens_used <= first_cost
    assert {e.reason for e in context.excluded} <= {"budget_exhausted", "exceeds_budget"} and context.excluded


async def test_building_context_and_prompt_changes_nothing(factory, db_session, seeded) -> None:
    before = await _snapshot(db_session)
    for mode in ("keyword", "hybrid"):
        outcome = await _service(factory).search(owner_id=seeded["owner"], query="retrieval", mode=mode, top_k=8)
        context = await build_context_async(outcome.hits, token_budget=6000, counter=ESTIMATE_COUNTER,
                                            render=render_source)
        build_messages("What is retrieval?", context)
    assert await _snapshot(db_session) == before
