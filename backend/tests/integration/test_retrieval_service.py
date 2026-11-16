"""RetrievalService (Day 8): filters, query embedding, vector/keyword/hybrid ranking, errors.

A FakeEmbeddingProvider stands in for the model; stored vectors are fake_vector(text), which is
what the fake provider would produce, so the fake query embedding ranks them plausibly.
"""

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

import pytest
from sqlalchemy import select, text
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.exceptions import EmbeddingUnavailableError, NotFoundError, SearchQueryError
from app.models import PaperChunk, PaperChunkEmbedding
from app.services.embedding_provider import (
    BGE_SMALL_EN_V1_5,
    EmbeddingInferenceError,
    EmbeddingInputError,
    EmbeddingModelUnavailable,
    EmbeddingProviderHolder,
)
from app.services.retrieval_service import HYBRID_CANDIDATE_POOL, RetrievalService
from tests.fake_embeddings import FakeEmbeddingProvider, fake_vector
from tests.retrieval_seed import CONFIG, add_embedding, make_chunks, make_paper, make_user, make_workspace

APP_NAME = "synthora-day8-retrieval-test"
INSTRUCTION = "Represent this sentence for searching relevant passages: "


@pytest.fixture
async def factory(test_db_url: URL) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine(test_db_url, connect_args={"server_settings": {"application_name": APP_NAME}})
    try:
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()


class Model:
    """A holder around a fake provider; counts loads; can be made unavailable."""

    def __init__(self, provider: FakeEmbeddingProvider | None = None, error: Exception | None = None) -> None:
        self.provider = provider or FakeEmbeddingProvider(query_instruction=INSTRUCTION)
        self.error = error
        self.loads = 0

        def loader():
            self.loads += 1
            if self.error is not None:
                raise self.error
            return self.provider

        self.holder = EmbeddingProviderHolder(loader, spec=BGE_SMALL_EN_V1_5, model_dir=Path("unused"))


@dataclass
class World:
    owner: uuid.UUID
    stranger: uuid.UUID
    ws: uuid.UUID
    other_ws: uuid.UUID
    paper: uuid.UUID
    second: uuid.UUID
    unprocessed: uuid.UUID
    strangers_ws: uuid.UUID
    strangers_paper: uuid.UUID
    chunks: dict[str, uuid.UUID]


TEXTS = {
    "both": "neural retrieval augmented generation for question answering",
    "vector_only": "neural retrieval augmented generation pipelines",  # embedded; shares the vector words
    "keyword_only": "question answering benchmark tables",  # skipped: no vector, keyword only
    "unrelated": "cooking pasta with tomatoes",
}


@pytest.fixture
async def world(db_session: AsyncSession) -> World:
    owner, stranger = await make_user(db_session, "o@example.com"), await make_user(db_session, "s@example.com")
    ws, other_ws = await make_workspace(db_session, owner), await make_workspace(db_session, owner)
    paper = await make_paper(db_session, ws, title="RAG paper")
    second = await make_paper(db_session, other_ws)
    unprocessed = await make_paper(db_session, ws, status="processing")
    strangers_ws = await make_workspace(db_session, stranger)
    strangers_paper = await make_paper(db_session, strangers_ws)

    chunks = dict(zip(TEXTS, await make_chunks(db_session, paper, list(TEXTS.values())), strict=True))
    for name in ("both", "vector_only", "unrelated"):
        await add_embedding(db_session, chunks[name], fake_vector(TEXTS[name]))
    await add_embedding(db_session, chunks["keyword_only"], None, status="skipped")
    (in_second,) = await make_chunks(db_session, second, ["question answering in the second workspace"])
    await add_embedding(db_session, in_second, fake_vector(in_second.text))
    (hidden,) = await make_chunks(db_session, unprocessed, ["question answering being re-extracted"])
    await add_embedding(db_session, hidden, fake_vector(hidden.text))
    (theirs,) = await make_chunks(db_session, strangers_paper, [TEXTS["both"]])
    await add_embedding(db_session, theirs, fake_vector(TEXTS["both"]))
    await db_session.commit()
    ids = {k: v.id for k, v in chunks.items()} | {"second": in_second.id, "hidden": hidden.id, "theirs": theirs.id}
    return World(owner.id, stranger.id, ws.id, other_ws.id, paper.id, second.id, unprocessed.id, strangers_ws.id,
                 strangers_paper.id, ids)


async def _search(factory, model: Model, world: World, query: str, mode: str = "hybrid", top_k: int = 10, **kw):
    return await RetrievalService(factory, model.holder).search(
        owner_id=world.owner, query=query, mode=mode, top_k=top_k, **kw
    )


def _ids(outcome) -> list[uuid.UUID]:
    return [h.chunk.chunk_id for h in outcome.hits]


async def _snapshot(db: AsyncSession) -> tuple:
    db.expunge_all()
    chunks = (await db.execute(select(PaperChunk.id, PaperChunk.text, PaperChunk.updated_at))).all()
    rows = (await db.execute(select(PaperChunkEmbedding.chunk_id, PaperChunkEmbedding.status,
                                    PaperChunkEmbedding.attempts, PaperChunkEmbedding.updated_at))).all()
    return sorted(map(tuple, chunks)), sorted(map(tuple, rows))


# --- modes ------------------------------------------------------------------------------------------


async def test_keyword_mode_never_touches_the_model(factory, world) -> None:
    model = Model(error=EmbeddingModelUnavailable("model_files_missing", "missing"))
    outcome = await _search(factory, model, world, "question answering", mode="keyword")
    c = world.chunks
    assert set(_ids(outcome)) == {c["both"], c["keyword_only"], c["second"]}  # skipped chunk found
    assert model.loads == 0 and outcome.embedding_config == CONFIG
    assert all(h.vector_rank is None and h.keyword_rank == i for i, h in enumerate(outcome.hits, start=1))


async def test_vector_mode_embeds_the_query_with_the_search_instruction(factory, world) -> None:
    model = Model()
    outcome = await _search(factory, model, world, "neural retrieval augmented generation", mode="vector")
    assert model.provider.calls == [[INSTRUCTION + "neural retrieval augmented generation"]]  # embed_query()
    c = world.chunks
    assert _ids(outcome)[:2] in ([c["vector_only"], c["both"]], [c["both"], c["vector_only"]])
    assert c["keyword_only"] not in _ids(outcome)  # no vector
    assert {c["theirs"], c["hidden"]}.isdisjoint(_ids(outcome))
    assert all(h.keyword_rank is None and h.vector_similarity == h.score for h in outcome.hits)
    assert [h.score for h in outcome.hits] == sorted((h.score for h in outcome.hits), reverse=True)


async def test_hybrid_fuses_both_methods_and_deduplicates(factory, world) -> None:
    model = Model()
    outcome = await _search(factory, model, world, "question answering")
    hits = {h.chunk.chunk_id: h for h in outcome.hits}
    c = world.chunks
    assert len(hits) == len(outcome.hits)  # one entry per chunk
    both = hits[c["both"]]
    assert both.vector_rank is not None and both.keyword_rank is not None  # found by both
    assert both.score == pytest.approx(1 / (60 + both.vector_rank) + 1 / (60 + both.keyword_rank))
    keyword_only = hits[c["keyword_only"]]
    assert (keyword_only.vector_rank, keyword_only.vector_similarity) == (None, None)  # only keyword found it
    vector_only = [h for h in outcome.hits if h.keyword_rank is None]
    assert vector_only and all(h.vector_rank is not None for h in vector_only)  # only vector found these
    top = outcome.hits[0]
    assert top.vector_rank is not None and top.keyword_rank is not None  # the winner was found by both
    assert [h.score for h in outcome.hits] == sorted((h.score for h in outcome.hits), reverse=True)
    assert {c["theirs"], c["hidden"]}.isdisjoint(hits)


async def test_hybrid_is_deterministic_and_respects_top_k(factory, world) -> None:
    model = Model()
    first = await _search(factory, model, world, "question answering retrieval", top_k=3)
    second = await _search(factory, model, world, "question answering retrieval", top_k=3)
    assert _ids(first) == _ids(second) and [h.score for h in first.hits] == [h.score for h in second.hits]
    assert len(first.hits) == 3
    full = await _search(factory, model, world, "question answering retrieval", top_k=50)
    assert _ids(full)[:3] == _ids(first)  # top_k cuts the fused list, it does not change it
    assert HYBRID_CANDIDATE_POOL == 50


async def test_no_matches_is_an_empty_list(factory, world) -> None:
    model = Model()
    assert (await _search(factory, model, world, "zzzznotaword", mode="keyword")).hits == []
    assert (await _search(factory, model, world, "the of and", mode="keyword")).hits == []  # stop words only
    nobody = await RetrievalService(factory, model.holder).search(
        owner_id=uuid.uuid4(), query="retrieval", mode="hybrid", top_k=5
    )
    assert nobody.hits == []


# --- filters -----------------------------------------------------------------------------------------


async def test_filters_narrow_every_mode(factory, world) -> None:
    model = Model()
    for mode in ("vector", "keyword", "hybrid"):
        in_other = await _search(factory, model, world, "question answering", mode=mode, workspace_id=world.other_ws)
        assert _ids(in_other) == [world.chunks["second"]]
        in_paper = await _search(factory, model, world, "question answering", mode=mode, paper_id=world.paper)
        assert set(_ids(in_paper)) <= {world.chunks[k] for k in TEXTS} and in_paper.hits
        both = await _search(factory, model, world, "question answering", mode=mode, workspace_id=world.ws,
                             paper_id=world.paper)
        assert _ids(both) == _ids(in_paper)


async def test_filters_that_are_not_the_owners_are_404_before_the_model_loads(factory, world) -> None:
    model = Model()
    cases = [
        ({"workspace_id": world.strangers_ws}, "Workspace not found."),
        ({"workspace_id": uuid.uuid4()}, "Workspace not found."),
        ({"paper_id": world.strangers_paper}, "Paper not found."),
        ({"paper_id": uuid.uuid4()}, "Paper not found."),
        ({"workspace_id": world.other_ws, "paper_id": world.paper}, "Paper not found."),  # not in that workspace
    ]
    for filters, message in cases:
        for mode in ("vector", "keyword", "hybrid"):
            with pytest.raises(NotFoundError) as caught:
                await _search(factory, model, world, "question", mode=mode, **filters)
            assert str(caught.value) == message
    assert model.loads == 0


async def test_an_own_paper_that_is_not_processed_returns_nothing(factory, world) -> None:
    for mode in ("vector", "keyword", "hybrid"):
        outcome = await _search(factory, Model(), world, "question answering", mode=mode, paper_id=world.unprocessed)
        assert outcome.hits == []


# --- errors -------------------------------------------------------------------------------------------


async def test_model_unavailable_is_reported_with_its_code_only(factory, world) -> None:
    model = Model(error=EmbeddingModelUnavailable("tokenizer_unavailable", r"tokenizer: C:\secret\path"))
    for mode in ("vector", "hybrid"):
        with pytest.raises(EmbeddingUnavailableError) as caught:
            await _search(factory, model, world, "question", mode=mode)
        assert str(caught.value) == "Embedding model is unavailable (tokenizer_unavailable)."
    odd = Model(error=EmbeddingModelUnavailable("not a code: C:\\x", "x"))
    with pytest.raises(EmbeddingUnavailableError, match=r"\(unknown\)"):
        await _search(factory, odd, world, "question", mode="vector")


async def test_inference_failure_is_unavailable(factory, world) -> None:
    provider = FakeEmbeddingProvider(fail=lambda texts: EmbeddingInferenceError("model_error", "boom C:\\secret"))
    with pytest.raises(EmbeddingUnavailableError) as caught:
        await _search(factory, Model(provider), world, "question", mode="hybrid")
    assert str(caught.value) == "Embedding model failed to embed the query (model_error)."


async def test_a_query_too_long_for_the_model_counts_the_instruction(factory, world) -> None:
    # A long instruction leaves room for 110 query words (the fake counts words + [CLS] + [SEP]).
    long_instruction = "instruction " * 400

    def model() -> Model:
        return Model(FakeEmbeddingProvider(query_instruction=long_instruction))

    fits = " ".join(["word"] * 110)
    assert len(fits) <= 1000  # well within the request's character limit
    assert (await _search(factory, model(), world, fits, mode="vector")).hits is not None
    with pytest.raises(SearchQueryError) as caught:
        await _search(factory, model(), world, fits + " extra", mode="vector")
    assert str(caught.value).startswith("The query is too long for the embedding model (513 tokens including")
    assert (await _search(factory, model(), world, fits + " extra", mode="keyword")).hits == []  # no model needed
    no_tokens = FakeEmbeddingProvider(fail=lambda texts: EmbeddingInputError("empty", "nothing to embed", 0))
    with pytest.raises(SearchQueryError, match="no searchable content"):
        await _search(factory, Model(no_tokens), world, "​​", mode="vector")


async def test_bad_arguments_are_rejected(factory, world) -> None:
    for kwargs in ({"query": "   "}, {"query": "x" * 1001}, {"mode": "semantic"}, {"top_k": 0}, {"top_k": 51}):
        args = {"query": "question", "mode": "keyword", "top_k": 5} | kwargs
        with pytest.raises(ValueError):
            await RetrievalService(factory, Model().holder).search(owner_id=world.owner, **args)


# --- transactions, data safety, logs -------------------------------------------------------------------


async def test_no_transaction_is_open_while_the_query_is_embedded(factory, world, test_db_url) -> None:
    seen: list[list[str]] = []

    def probe(texts):
        async def states():
            engine = create_async_engine(test_db_url, poolclass=NullPool)
            try:
                async with engine.connect() as conn:
                    rows = await conn.execute(text("SELECT state FROM pg_stat_activity WHERE application_name = :n"),
                                              {"n": APP_NAME})
                    return [r[0] for r in rows]
            finally:
                await engine.dispose()

        seen.append(asyncio.run(states()))  # runs in the model's worker thread
        return None

    model = Model(FakeEmbeddingProvider(query_instruction=INSTRUCTION, fail=probe))
    await _search(factory, model, world, "question answering", mode="hybrid", workspace_id=world.ws)
    assert seen and "idle in transaction" not in seen[0]


async def test_searching_changes_no_chunk_or_embedding(factory, world, db_session) -> None:
    before = await _snapshot(db_session)
    model = Model()
    for mode in ("vector", "keyword", "hybrid"):
        await _search(factory, model, world, "question answering retrieval", mode=mode)
    assert await _snapshot(db_session) == before


async def test_search_text_is_never_logged(factory, world, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    for mode in ("vector", "keyword", "hybrid"):
        await _search(factory, Model(), world, "kumquatmarker question", mode=mode)
    assert "kumquatmarker" not in caplog.text
    assert any(r.getMessage().startswith("Search mode=") for r in caplog.records)
