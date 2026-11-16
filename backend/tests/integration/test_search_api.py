"""Search API (Day 8): POST /api/v1/search on the real app and the guarded test database.

A FAKE model only: build_api_client points EMBEDDING_MODEL_DIR at a missing folder, the `api`
fixture installs a holder around FakeEmbeddingProvider, and an autouse guard fails any test that
tries to load the real ONNX model. Stored vectors are fake_vector(text), as the fake provider
would produce them.
"""

import asyncio
import logging
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, text
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.models import User
from app.schemas.retrieval import SearchResponse
from app.services.embedding_provider import (
    BGE_SMALL_EN_V1_5,
    EmbeddingModelUnavailable,
    EmbeddingProviderHolder,
    OnnxBgeProvider,
)
from tests.fake_embeddings import FakeEmbeddingProvider, fake_vector
from tests.integration.conftest import build_api_client, register_and_login
from tests.pdf_factory import build_pdf, paragraph
from tests.retrieval_seed import CONFIG, add_embedding, make_chunks, make_paper, make_workspace

INSTRUCTION = "Represent this sentence for searching relevant passages: "
MARKER = "quetzalmarker"  # appears only in seeded chunk text; must never reach the logs


@pytest.fixture(autouse=True)
def real_model_loads(monkeypatch: pytest.MonkeyPatch) -> list:
    calls: list = []

    def refuse(*args: Any, **kwargs: Any) -> None:
        calls.append(1)
        raise AssertionError("an API test tried to load the real embedding model")

    monkeypatch.setattr(OnnxBgeProvider, "load", refuse)
    return calls


class FakeModel:
    def __init__(self, app: Any, model_dir: Path) -> None:
        self._app, self._model_dir, self.loads = app, model_dir, 0
        self.install(FakeEmbeddingProvider(query_instruction=INSTRUCTION))

    def install(self, provider: FakeEmbeddingProvider | None = None, *, error: Exception | None = None) -> None:
        self.provider, self.error = provider, error

        def loader() -> FakeEmbeddingProvider:
            self.loads += 1
            if self.error is not None:
                raise self.error
            return self.provider

        self.holder = EmbeddingProviderHolder(loader, spec=BGE_SMALL_EN_V1_5, model_dir=self._model_dir)
        self._app.state.embedding_holder = self.holder


@dataclass
class Api:
    client: TestClient
    model: FakeModel
    original_holder: EmbeddingProviderHolder


@pytest.fixture
def api(monkeypatch, test_db_name, storage_root) -> Iterator[Api]:
    with build_api_client(monkeypatch, test_db_name, storage_root) as client:
        original = client.app.state.embedding_holder
        yield Api(client, FakeModel(client.app, storage_root.parent / "fake-model-dir"), original)


@pytest.fixture
def alice(api: Api) -> dict[str, str]:
    return register_and_login(api.client, "alice@example.com")


@pytest.fixture
def bob(api: Api) -> dict[str, str]:
    return register_and_login(api.client, "bob@example.com")


def _db(test_db_url: URL, work: Callable[[Any], Any]) -> Any:
    async def main() -> Any:
        engine = create_async_engine(test_db_url, poolclass=NullPool)
        try:
            async with async_sessionmaker(engine, expire_on_commit=False)() as session:
                assert (await session.execute(text("SELECT current_database()"))).scalar_one().endswith("_test")
                return await work(session)
        finally:
            await engine.dispose()

    return asyncio.run(main())


def _sql(test_db_url: URL, statement: str, **params: Any) -> list[tuple]:
    async def work(session):
        result = await session.execute(text(statement), params)
        return [tuple(r) for r in result] if result.returns_rows else []

    return _db(test_db_url, work)


@dataclass
class Seeded:
    workspace_id: str
    paper_id: str
    chunk_ids: list[str]


def _seed(test_db_url: URL, email: str, texts: list[str], *, status: str = "processed", embed: bool = True,
          skip: tuple[int, ...] = (), title: str | None = "A seeded paper") -> Seeded:
    """One workspace + one paper of `email`, with chunks; embedded with fake_vector unless skipped."""

    async def work(session):
        user = (await session.execute(select(User).where(User.email == email))).scalar_one()
        workspace = await make_workspace(session, user)
        paper = await make_paper(session, workspace, title=title)
        chunks = await make_chunks(session, paper, texts)
        for i, chunk in enumerate(chunks):
            if i in skip:
                await add_embedding(session, chunk, None, status="skipped")
            elif embed:
                await add_embedding(session, chunk, fake_vector(INSTRUCTION + chunk.text))
        if status != "processed":
            paper.status = status
        await session.commit()
        return Seeded(str(workspace.id), str(paper.id), [str(c.id) for c in chunks])

    return _db(test_db_url, work)


def _search(client: TestClient, headers: dict | None, **body: Any):
    return client.post("/api/v1/search", headers=headers or {}, json=body)


def _state(test_db_url: URL) -> tuple:
    chunks = _sql(test_db_url, "SELECT id, text, updated_at FROM paper_chunks ORDER BY id")
    rows = _sql(test_db_url, "SELECT chunk_id, embedding_config, status, attempts, updated_at "
                             "FROM paper_chunk_embeddings ORDER BY chunk_id, embedding_config")
    return chunks, rows


def _leaves(value: Any) -> Iterator[Any]:
    if isinstance(value, dict):
        for item in value.values():
            yield from _leaves(item)
    elif isinstance(value, list):
        for item in value:
            yield from _leaves(item)
    else:
        yield value


TEXTS = [
    "retrieval augmented generation grounds answers in evidence",
    "dense passage retrieval with dual encoders",
    "benchmark tables for question answering",
]


# --- authentication and validation ---------------------------------------------------------------------


@pytest.mark.parametrize("auth", [None, "Bearer not.a.token"])
@pytest.mark.parametrize("mode", ["vector", "keyword", "hybrid"])
def test_search_requires_authentication(api: Api, auth, mode) -> None:
    response = _search(api.client, {"Authorization": auth} if auth else None, query="retrieval", mode=mode)
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "AUTHENTICATION_FAILED"
    assert response.headers["WWW-Authenticate"] == "Bearer"
    assert api.model.loads == 0


@pytest.mark.parametrize(
    "body",
    [
        {"query": ""}, {"query": "   "}, {"query": "x" * 1001}, {"query": "bad\u0000byte"}, {"query": None},
        {"query": "ok", "mode": "semantic"}, {"query": "ok", "top_k": 0}, {"query": "ok", "top_k": 51},
        {"query": "ok", "top_k": "many"}, {"query": "ok", "workspace_id": "not-a-uuid"},
        {"query": "ok", "paper_id": "123"}, {"query": "ok", "owner_id": str(uuid.uuid4())}, {},
    ],
)
def test_invalid_requests_are_422_and_never_load_the_model(api: Api, alice: dict, body: dict) -> None:
    response = api.client.post("/api/v1/search", headers=alice, json=body)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"
    assert api.model.loads == 0


def test_a_query_too_long_for_the_model_is_422_but_keyword_mode_works(api: Api, alice: dict) -> None:
    api.model.install(FakeEmbeddingProvider(query_instruction="instruction " * 400))  # leaves room for 110 words
    query = " ".join(["word"] * 111)
    response = _search(api.client, alice, query=query, mode="vector")
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "INVALID_SEARCH_QUERY"
    assert error["message"].startswith("The query is too long for the embedding model (513 tokens including")
    assert _search(api.client, alice, query=query, mode="keyword").status_code == 200


# --- ownership and filters -------------------------------------------------------------------------------


def test_users_only_ever_see_their_own_chunks(api: Api, alice: dict, bob: dict, test_db_url) -> None:
    mine = _seed(test_db_url, "alice@example.com", [f"{MARKER} retrieval for alice"])
    theirs = _seed(test_db_url, "bob@example.com", [f"{MARKER} retrieval for bob"])
    for mode in ("vector", "keyword", "hybrid"):
        alice_ids = {r["chunk_id"] for r in _search(api.client, alice, query=f"{MARKER} retrieval",
                                                     mode=mode).json()["results"]}
        bob_ids = {r["chunk_id"] for r in _search(api.client, bob, query=f"{MARKER} retrieval",
                                                   mode=mode).json()["results"]}
        assert alice_ids == set(mine.chunk_ids) and bob_ids == set(theirs.chunk_ids)


def test_filters_owned_by_someone_else_get_the_usual_404(api: Api, alice: dict, bob: dict, test_db_url) -> None:
    theirs = _seed(test_db_url, "bob@example.com", ["bob's retrieval paper"])
    mine = _seed(test_db_url, "alice@example.com", ["alice's retrieval paper"])
    other = _seed(test_db_url, "alice@example.com", ["alice's other workspace"])
    cases = [
        ({"workspace_id": theirs.workspace_id}, {"workspace_id": str(uuid.uuid4())}, "Workspace not found."),
        ({"paper_id": theirs.paper_id}, {"paper_id": str(uuid.uuid4())}, "Paper not found."),
    ]
    for foreign, missing, message in cases:
        for mode in ("vector", "keyword", "hybrid"):
            a = _search(api.client, alice, query="retrieval", mode=mode, **foreign)
            b = _search(api.client, alice, query="retrieval", mode=mode, **missing)
            assert a.status_code == b.status_code == 404
            assert a.json() == b.json() == {"error": {"code": "NOT_FOUND", "message": message, "details": None}}
    mismatch = _search(api.client, alice, query="retrieval", workspace_id=other.workspace_id, paper_id=mine.paper_id)
    assert mismatch.status_code == 404 and mismatch.json()["error"]["message"] == "Paper not found."
    assert api.model.loads == 0  # every 404 came before the model


def test_filters_narrow_the_results(api: Api, alice: dict, test_db_url) -> None:
    first = _seed(test_db_url, "alice@example.com", ["retrieval in the first workspace"])
    second = _seed(test_db_url, "alice@example.com", ["retrieval in the second workspace"])
    for mode in ("vector", "keyword", "hybrid"):
        by_ws = _search(api.client, alice, query="retrieval", mode=mode, workspace_id=second.workspace_id).json()
        assert [r["chunk_id"] for r in by_ws["results"]] == second.chunk_ids
        by_paper = _search(api.client, alice, query="retrieval", mode=mode, paper_id=first.paper_id).json()
        assert [r["chunk_id"] for r in by_paper["results"]] == first.chunk_ids


def test_unprocessed_papers_are_never_searched(api: Api, alice: dict, test_db_url) -> None:
    hidden = _seed(test_db_url, "alice@example.com", ["retrieval while uploading"], status="uploaded")
    reextracting = _seed(test_db_url, "alice@example.com", ["retrieval while re-extracting"], status="processing")
    for mode in ("vector", "keyword", "hybrid"):
        assert _search(api.client, alice, query="retrieval", mode=mode).json()["results"] == []
        for seeded in (hidden, reextracting):
            filtered = _search(api.client, alice, query="retrieval", mode=mode, paper_id=seeded.paper_id)
            assert filtered.status_code == 200 and filtered.json()["results"] == []


# --- modes and the model -----------------------------------------------------------------------------------


def test_keyword_mode_never_loads_the_model(api: Api, alice: dict, test_db_url) -> None:
    seeded = _seed(test_db_url, "alice@example.com", TEXTS, skip=(2,))
    api.model.install(error=EmbeddingModelUnavailable("model_files_missing", r"missing: C:\secret\model"))
    response = _search(api.client, alice, query="question answering benchmark", mode="keyword")
    assert response.status_code == 200
    assert [r["chunk_id"] for r in response.json()["results"]] == [seeded.chunk_ids[2]]  # a skipped chunk
    assert api.model.loads == 0


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_model_unavailable_is_503_without_details(api: Api, alice: dict, test_db_url, mode) -> None:
    _seed(test_db_url, "alice@example.com", TEXTS)
    api.model.install(error=EmbeddingModelUnavailable("tokenizer_unavailable", r"tokenizer: C:\Users\secret\model"))
    response = _search(api.client, alice, query="retrieval", mode=mode)
    assert response.status_code == 503
    assert response.json()["error"] == {
        "code": "EMBEDDING_MODEL_UNAVAILABLE",
        "message": "Embedding model is unavailable (tokenizer_unavailable).",
        "details": None,
    }
    assert "secret" not in response.text and "C:\\" not in response.text


def test_hybrid_combines_both_methods(api: Api, alice: dict, test_db_url) -> None:
    seeded = _seed(test_db_url, "alice@example.com", TEXTS, skip=(2,))
    response = _search(api.client, alice, query="question answering", mode="hybrid", top_k=10)
    assert response.status_code == 200
    body = response.json()
    SearchResponse.model_validate(body)
    results = body["results"]
    assert len({r["chunk_id"] for r in results}) == len(results) == body["total_results"]
    by_id = {r["chunk_id"]: r for r in results}
    skipped = by_id.get(seeded.chunk_ids[2])
    assert skipped is not None and skipped["vector_rank"] is None and skipped["keyword_rank"] is not None
    assert all(r["retrieval_method"] == "hybrid" for r in results)
    assert [r["score"] for r in results] == sorted((r["score"] for r in results), reverse=True)
    assert {seeded.chunk_ids[0], seeded.chunk_ids[1]} <= set(by_id)  # embedded chunks come from the vector side
    assert api.model.provider.calls == [[INSTRUCTION + "question answering"]]  # one query embedding


def test_response_shape_and_citations(api: Api, alice: dict, test_db_url) -> None:
    seeded = _seed(test_db_url, "alice@example.com", TEXTS, title="RAG survey")
    body = _search(api.client, alice, query="dense passage retrieval", mode="vector", top_k=1).json()
    assert (body["query"], body["mode"], body["embedding_config"], body["total_results"]) == (
        "dense passage retrieval", "vector", CONFIG, 1
    )
    (result,) = body["results"]
    assert set(result) == {
        "chunk_id", "paper_id", "workspace_id", "paper_title", "paper_filename", "section_heading",
        "section_number", "chunk_index", "content_type", "text", "page_start", "page_end", "score",
        "retrieval_method", "vector_rank", "keyword_rank", "vector_similarity", "keyword_score",
    }
    assert (result["chunk_id"], result["paper_id"], result["workspace_id"]) == (
        seeded.chunk_ids[1], seeded.paper_id, seeded.workspace_id
    )
    assert (result["paper_title"], result["text"], result["page_start"], result["page_end"]) == (
        "RAG survey", TEXTS[1], 2, 3
    )
    assert (result["vector_rank"], result["keyword_rank"], result["keyword_score"]) == (1, None, None)
    assert result["retrieval_method"] == "vector"
    keyword = _search(api.client, alice, query="dense passage", mode="keyword").json()["results"]
    assert keyword and all(r["retrieval_method"] == "keyword" and r["vector_rank"] is None for r in keyword)
    assert all(not isinstance(leaf, list) for leaf in _leaves(result))  # no vectors anywhere


def test_no_matches_is_200_with_an_empty_list(api: Api, alice: dict, test_db_url) -> None:
    _seed(test_db_url, "alice@example.com", TEXTS)
    for mode in ("keyword", "hybrid"):
        response = _search(api.client, alice, query="zzzznotaword", mode=mode)
        if mode == "keyword":
            assert response.json() == {"query": "zzzznotaword", "mode": "keyword", "embedding_config": CONFIG,
                                       "total_results": 0, "results": []}
        assert response.status_code == 200


def test_upload_extract_embed_then_search(api: Api, alice: dict) -> None:
    pdf = build_pdf([paragraph(f"Section{i} retrieval", 60) for i in range(1, 4)])
    ws = api.client.post("/api/v1/workspaces", json={"name": "lifecycle"}, headers=alice).json()["id"]
    paper_id = api.client.post(f"/api/v1/workspaces/{ws}/papers", files={"file": ("p.pdf", pdf, "application/pdf")},
                               headers=alice).json()["id"]
    assert api.client.post(f"/api/v1/papers/{paper_id}/extract", headers=alice).json()["status"] == "processed"
    embedded = api.client.post(f"/api/v1/papers/{paper_id}/embeddings", headers=alice).json()
    assert embedded["run"]["embedded"] >= 1
    response = _search(api.client, alice, query="section2 retrieval", mode="hybrid", paper_id=paper_id)
    assert response.status_code == 200
    results = response.json()["results"]
    assert results and all(r["paper_id"] == paper_id for r in results)
    assert any(r["vector_rank"] is not None and r["keyword_rank"] is not None for r in results)


# --- safety ------------------------------------------------------------------------------------------------


def test_no_transaction_or_users_lock_is_held_during_query_embedding(api: Api, alice: dict, test_db_url) -> None:
    _seed(test_db_url, "alice@example.com", TEXTS)
    observed: list = []

    def inspect(texts):
        states = [r[0] for r in _sql(
            test_db_url,
            "SELECT state FROM pg_stat_activity WHERE datname = current_database() AND pid <> pg_backend_pid()",
        )]
        users_locks = _sql(
            test_db_url,
            "SELECT count(*) FROM pg_locks l JOIN pg_class c ON c.oid = l.relation WHERE l.locktype = 'relation' "
            "AND c.relname IN ('users', 'pk_users', 'uq_users_email') AND l.pid <> pg_backend_pid()",
        )[0][0]
        observed.append((states, users_locks))
        return None

    api.model.install(FakeEmbeddingProvider(query_instruction=INSTRUCTION, fail=inspect))
    assert _search(api.client, alice, query="retrieval", mode="hybrid").status_code == 200
    ((states, users_locks),) = observed
    assert "idle in transaction" not in states and users_locks == 0


def test_searching_never_changes_chunks_or_embeddings(api: Api, alice: dict, test_db_url) -> None:
    _seed(test_db_url, "alice@example.com", TEXTS, skip=(2,))
    before = _state(test_db_url)
    for mode in ("vector", "keyword", "hybrid"):
        assert _search(api.client, alice, query="retrieval answering", mode=mode).status_code == 200
    assert _state(test_db_url) == before


def test_search_text_and_chunk_text_never_reach_the_logs(api: Api, alice: dict, test_db_url, caplog) -> None:
    caplog.set_level(logging.DEBUG, logger="app")
    _seed(test_db_url, "alice@example.com", [f"{MARKER} retrieval evidence"])
    for mode in ("vector", "keyword", "hybrid"):
        response = _search(api.client, alice, query=f"{MARKER} retrieval", mode=mode)
        assert response.status_code == 200 and response.json()["total_results"] == 1
    assert any(r.getMessage().startswith("Search mode=") for r in caplog.records)
    assert MARKER not in caplog.text


def test_openapi_documents_search(api: Api) -> None:
    spec = api.client.get("/openapi.json").json()
    operation = spec["paths"]["/api/v1/search"]["post"]
    assert operation["tags"] == ["search"]
    assert {"200", "401", "404", "422", "503"} <= set(operation["responses"])
    request = spec["components"]["schemas"]["SearchRequest"]["properties"]
    assert (request["top_k"]["minimum"], request["top_k"]["maximum"], request["top_k"]["default"]) == (1, 50, 10)
    assert (request["query"]["minLength"], request["query"]["maxLength"]) == (1, 1000)
    assert set(request["mode"]["enum"]) == {"vector", "keyword", "hybrid"}
    for name in ("SearchResponse", "SearchResult"):
        properties = set(spec["components"]["schemas"][name]["properties"])
        assert properties.isdisjoint({"embedding", "vector", "vectors", "owner_id", "storage_key", "sha256"})


def test_api_tests_never_use_the_real_model(api: Api, alice: dict, test_db_url, real_model_loads: list) -> None:
    assert api.original_holder.files_present() is False and api.original_holder.loaded is False
    assert api.client.app.state.embedding_holder is api.model.holder
    _seed(test_db_url, "alice@example.com", TEXTS)
    assert _search(api.client, alice, query="retrieval", mode="hybrid").status_code == 200
    assert api.model.loads == 1 and real_model_loads == []
