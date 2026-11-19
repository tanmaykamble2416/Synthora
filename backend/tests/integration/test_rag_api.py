"""RAG API (Day 9, Phase G): POST /api/v1/rag/ask on the real app and the guarded test database.

No real model and no real LLM, ever:
  - build_api_client points EMBEDDING_MODEL_DIR at a missing folder and sets LLM_PROVIDER=disabled;
  - the `api` fixture installs a holder around FakeEmbeddingProvider (vector side of retrieval);
  - autouse guards fail any test that loads the real ONNX model, or that lets the OpenAI-compatible
    provider send a request without an injected httpx MockTransport;
  - tests swap the LLM with app.dependency_overrides[get_llm_provider] (FakeLLMProvider, or the real
    provider class on a MockTransport); the disabled-provider tests use the real dependency.
"""

import asyncio
import json
import logging
import threading
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx2 as httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import select, text
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.api.deps import get_llm_provider
from app.core.config import get_settings
from app.models import User
from app.services.embedding_provider import (
    BGE_SMALL_EN_V1_5,
    EmbeddingModelUnavailable,
    EmbeddingProviderHolder,
    OnnxBgeProvider,
)
from app.services.llm_provider import LLMInvalidResponse, LLMTimeout, LLMUnavailable, OpenAICompatibleProvider
from app.services.rag_prompt import INSUFFICIENT_EVIDENCE
from app.services.rag_service import NO_RELEVANT_SOURCES
from tests.fake_embeddings import FakeEmbeddingProvider, fake_vector
from tests.fake_llm import FakeLLMProvider
from tests.integration.conftest import build_api_client, register_and_login
from tests.retrieval_seed import add_embedding, make_chunks, make_paper, make_section, make_workspace

URL_ASK = "/api/v1/rag/ask"
INSTRUCTION = "Represent this sentence for searching relevant passages: "
Q_MARKER, P_MARKER, A_MARKER = "kumquatquestion", "kumquatpassage", "kumquatanswer"
FAKE_KEY = "sk-kumquat-test-key-0123456789"
FAKE_BASE_URL = "http://127.0.0.1:9/kumquat-base/v1"
TEXTS = [
    "retrieval augmented generation grounds answers in evidence",
    "dense passage retrieval with dual encoders beats sparse retrieval",
    "benchmark tables for retrieval and question answering",
]


# --- guards and fixtures ----------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def real_model_loads(monkeypatch: pytest.MonkeyPatch) -> list:
    calls: list = []

    def refuse(*args: Any, **kwargs: Any) -> None:
        calls.append(1)
        raise AssertionError("an API test tried to load the real embedding model")

    monkeypatch.setattr(OnnxBgeProvider, "load", refuse)
    return calls


@pytest.fixture(autouse=True)
def real_llm_calls(monkeypatch: pytest.MonkeyPatch) -> list:
    """The real provider class may only ever talk to an injected MockTransport."""
    calls: list = []
    original = OpenAICompatibleProvider._post

    async def guarded(self, body):
        if not isinstance(self._transport, httpx.MockTransport):
            calls.append(1)
            raise AssertionError("an API test tried a real LLM HTTP call")
        return await original(self, body)

    monkeypatch.setattr(OpenAICompatibleProvider, "_post", guarded)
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

    def use_llm(self, provider: Any) -> Any:
        self.client.app.dependency_overrides[get_llm_provider] = lambda: provider
        return provider

    def use_real_llm_dependency(self) -> None:
        self.client.app.dependency_overrides.pop(get_llm_provider, None)


def _client(monkeypatch, test_db_name, storage_root, **kwargs):
    return build_api_client(monkeypatch, test_db_name, storage_root, LLM_PROVIDER="disabled", **kwargs)


@pytest.fixture
def api(monkeypatch, test_db_name, storage_root) -> Iterator[Api]:
    with _client(monkeypatch, test_db_name, storage_root) as client:
        assert get_settings().llm_provider == "disabled"
        yield Api(client, FakeModel(client.app, storage_root.parent / "fake-model-dir"))
        client.app.dependency_overrides.clear()


@pytest.fixture
def alice(api: Api) -> dict[str, str]:
    return register_and_login(api.client, "alice@example.com")


@pytest.fixture
def bob(api: Api) -> dict[str, str]:
    return register_and_login(api.client, "bob@example.com")


# --- database helpers (the guarded test database only) ------------------------------------------------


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
        rows = [tuple(r) for r in result] if result.returns_rows else []
        await session.commit()
        return rows

    return _db(test_db_url, work)


@dataclass
class Seeded:
    workspace_id: str
    paper_id: str
    chunk_ids: list[str]


def _seed(test_db_url: URL, email: str, texts: list[str], *, status: str = "processed",
          title: str = "A seeded paper") -> Seeded:
    async def work(session):
        user = (await session.execute(select(User).where(User.email == email))).scalar_one()
        workspace = await make_workspace(session, user)
        paper = await make_paper(session, workspace, title=title)
        section = await make_section(session, paper, "Experiments", "4")
        chunks = await make_chunks(session, paper, texts, section=section)
        for chunk in chunks:
            await add_embedding(session, chunk, fake_vector(INSTRUCTION + chunk.text))
        if status != "processed":
            paper.status = status
        await session.commit()
        return Seeded(str(workspace.id), str(paper.id), [str(c.id) for c in chunks])

    return _db(test_db_url, work)


def _state(test_db_url: URL) -> tuple:
    chunks = _sql(test_db_url, "SELECT id, text, updated_at FROM paper_chunks ORDER BY id")
    rows = _sql(test_db_url, "SELECT chunk_id, embedding_config, status, attempts, updated_at "
                             "FROM paper_chunk_embeddings ORDER BY chunk_id, embedding_config")
    return chunks, rows


def _ask(client: TestClient, headers: dict | None, **body: Any):
    return client.post(URL_ASK, headers=headers or {}, json=body)


def _labels(request) -> list[str]:
    return [line.split('"')[1] for line in request.messages[1].content.splitlines() if line.startswith("<source id=")]


def cite_all(request) -> str:
    return "The passages agree " + "".join(f"[{label}]" for label in _labels(request)) + "."


def _error(response) -> dict:
    body = response.json()
    assert set(body) == {"error"} and set(body["error"]) == {"code", "message", "details"}
    return body["error"]


# --- authentication and validation -------------------------------------------------------------------------


@pytest.mark.parametrize("auth", [None, "Bearer not.a.token", "Basic abc"])
def test_asking_requires_authentication(api: Api, auth) -> None:
    llm = api.use_llm(FakeLLMProvider(cite_all))
    response = _ask(api.client, {"Authorization": auth} if auth else None, query="retrieval")
    assert response.status_code == 401
    assert _error(response)["code"] == "AUTHENTICATION_FAILED" and response.headers["WWW-Authenticate"] == "Bearer"
    assert llm.requests == [] and api.model.loads == 0


def test_a_deactivated_user_is_rejected(api: Api, alice: dict, test_db_url) -> None:
    _seed(test_db_url, "alice@example.com", TEXTS)
    llm = api.use_llm(FakeLLMProvider(cite_all))
    _sql(test_db_url, "UPDATE users SET is_active = false WHERE email = 'alice@example.com'")
    response = _ask(api.client, alice, query="retrieval")
    assert response.status_code == 401 and llm.requests == []


@pytest.mark.parametrize(
    "body",
    [
        {"query": ""}, {"query": "   "}, {"query": "x" * 1001}, {"query": "bad\u0000byte"}, {"query": None},
        {"query": "ok", "mode": "semantic"}, {"query": "ok", "top_k": 0}, {"query": "ok", "top_k": 21},
        {"query": "ok", "top_k": "many"}, {"query": "ok", "workspace_id": "not-a-uuid"},
        {"query": "ok", "paper_id": "123"}, {"query": "ok", "owner_id": str(uuid.uuid4())},
        {"query": "ok", "question": "x"}, {},
    ],
)
def test_invalid_requests_are_422_without_retrieval_or_llm(api: Api, alice: dict, body: dict) -> None:
    llm = api.use_llm(FakeLLMProvider(cite_all))
    response = api.client.post(URL_ASK, headers=alice, json=body)
    assert response.status_code == 422
    error = _error(response)
    assert error["code"] == "VALIDATION_ERROR" and "kumquat" not in json.dumps(error)
    assert llm.requests == [] and api.model.loads == 0


def test_the_owner_always_comes_from_the_token(api: Api, alice: dict, bob: dict, test_db_url) -> None:
    _seed(test_db_url, "bob@example.com", [f"{P_MARKER} retrieval only bob may see"])
    bob_id = _sql(test_db_url, "SELECT id FROM users WHERE email = 'bob@example.com'")[0][0]
    llm = api.use_llm(FakeLLMProvider(cite_all))
    assert _ask(api.client, alice, query="retrieval", owner_id=str(bob_id)).status_code == 422
    response = _ask(api.client, alice, query="retrieval")
    assert response.status_code == 200 and response.json()["status"] == "no_relevant_sources"
    assert llm.requests == []


def test_top_k_defaults_to_eight_and_accepts_its_limits(api: Api, alice: dict, test_db_url) -> None:
    _seed(test_db_url, "alice@example.com", [f"retrieval passage number {i}" for i in range(25)])
    api.use_llm(FakeLLMProvider(cite_all))
    default = _ask(api.client, alice, query="retrieval passage", mode="keyword").json()
    assert (default["retrieval"]["top_k"], default["retrieval"]["hits_retrieved"], len(default["sources"])) == (8, 8, 8)
    for top_k in (1, 20):
        body = _ask(api.client, alice, query="retrieval passage", mode="keyword", top_k=top_k).json()
        assert (body["retrieval"]["top_k"], body["retrieval"]["hits_retrieved"]) == (top_k, top_k)


# --- answering -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["vector", "keyword", "hybrid"])
def test_every_mode_answers_with_citations_from_the_database(api: Api, alice: dict, test_db_url, mode) -> None:
    seeded = _seed(test_db_url, "alice@example.com", TEXTS, title="DPR paper")
    llm = api.use_llm(FakeLLMProvider(cite_all))
    response = _ask(api.client, alice, query="dense passage retrieval", mode=mode)
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["query"], body["status"], body["insufficient_evidence"], body["llm_called"]) == (
        "dense passage retrieval", "answered", False, True
    )
    assert body["retrieval"]["mode"] == mode and body["generation"]["provider"] == "fake"
    assert body["uncited_labels"] == [] and body["citation_warnings"] == []
    assert [c["citation_id"] for c in body["citations"]] == [s["label"] for s in body["sources"]]
    rows = {str(r[0]): r for r in _sql(
        test_db_url,
        "SELECT c.id, c.text, c.page_start, c.page_end, c.chunk_index, c.paper_id, p.title, p.workspace_id, "
        "p.original_filename, s.heading, s.section_number FROM paper_chunks c JOIN papers p ON p.id = c.paper_id "
        "LEFT JOIN paper_sections s ON s.id = c.section_id",
    )}
    assert {s["chunk_id"] for s in body["sources"]} <= set(seeded.chunk_ids)
    for source in body["sources"]:
        row = rows[source["chunk_id"]]
        assert (source["text"], source["page_start"], source["page_end"], source["chunk_index"], source["paper_id"],
                source["paper_title"], source["workspace_id"], source["paper_filename"], source["section_heading"],
                source["section_number"]) == (row[1], row[2], row[3], row[4], str(row[5]), row[6], str(row[7]),
                                              row[8], row[9], row[10])
    by_label = {s["label"]: s for s in body["sources"]}
    for citation in body["citations"]:
        source = by_label[citation["citation_id"]]
        assert {k: citation[k] for k in ("chunk_id", "paper_id", "paper_title", "section_heading", "page_start",
                                         "page_end")} == {k: source[k] for k in ("chunk_id", "paper_id", "paper_title",
                                                                                 "section_heading", "page_start",
                                                                                 "page_end")}
        assert body["answer"][citation["first_position"]:].startswith(f"[{citation['citation_id']}]")
    (request,) = llm.requests
    assert _labels(request) == [s["label"] for s in body["sources"]]


def test_users_only_ever_get_answers_from_their_own_processed_papers(api: Api, alice: dict, bob: dict,
                                                                     test_db_url) -> None:
    mine = _seed(test_db_url, "alice@example.com", ["retrieval evidence for alice"])
    _seed(test_db_url, "bob@example.com", ["retrieval evidence only bob may see"])
    _seed(test_db_url, "alice@example.com", ["retrieval while re-extracting"], status="processing")
    _seed(test_db_url, "alice@example.com", ["retrieval while uploading"], status="uploaded")
    llm = api.use_llm(FakeLLMProvider(cite_all))
    for mode in ("vector", "keyword", "hybrid"):
        body = _ask(api.client, alice, query="retrieval evidence", mode=mode).json()
        assert [s["chunk_id"] for s in body["sources"]] == mine.chunk_ids
    prompts = " ".join(r.messages[1].content for r in llm.requests)
    assert "bob may see" not in prompts and "re-extracting" not in prompts and "uploading" not in prompts


def test_filters_narrow_the_passages(api: Api, alice: dict, test_db_url) -> None:
    first = _seed(test_db_url, "alice@example.com", ["retrieval in the first workspace"])
    second = _seed(test_db_url, "alice@example.com", ["retrieval in the second workspace"])
    api.use_llm(FakeLLMProvider(cite_all))
    for mode in ("vector", "keyword", "hybrid"):
        by_ws = _ask(api.client, alice, query="retrieval", mode=mode, workspace_id=second.workspace_id).json()
        assert [s["chunk_id"] for s in by_ws["sources"]] == second.chunk_ids
        by_paper = _ask(api.client, alice, query="retrieval", mode=mode, paper_id=first.paper_id).json()
        assert [s["chunk_id"] for s in by_paper["sources"]] == first.chunk_ids


def test_foreign_or_unknown_filters_are_404_without_an_llm_call(api: Api, alice: dict, bob: dict,
                                                                 test_db_url) -> None:
    theirs = _seed(test_db_url, "bob@example.com", ["bob's retrieval paper"])
    mine = _seed(test_db_url, "alice@example.com", ["alice's retrieval paper"])
    other = _seed(test_db_url, "alice@example.com", ["alice's other workspace"])
    llm = api.use_llm(FakeLLMProvider(cite_all))
    cases = [
        ({"workspace_id": theirs.workspace_id}, {"workspace_id": str(uuid.uuid4())}, "Workspace not found."),
        ({"paper_id": theirs.paper_id}, {"paper_id": str(uuid.uuid4())}, "Paper not found."),
    ]
    for foreign, missing, message in cases:
        for mode in ("vector", "keyword", "hybrid"):
            a = _ask(api.client, alice, query="retrieval", mode=mode, **foreign)
            b = _ask(api.client, alice, query="retrieval", mode=mode, **missing)
            assert a.status_code == b.status_code == 404
            assert a.json() == b.json() == {"error": {"code": "NOT_FOUND", "message": message, "details": None}}
    mismatch = _ask(api.client, alice, query="retrieval", workspace_id=other.workspace_id, paper_id=mine.paper_id)
    assert mismatch.status_code == 404 and _error(mismatch)["message"] == "Paper not found."
    assert llm.requests == [] and api.model.loads == 0


def test_insufficient_evidence_is_200_with_its_own_status(api: Api, alice: dict, test_db_url) -> None:
    _seed(test_db_url, "alice@example.com", TEXTS)
    api.use_llm(FakeLLMProvider(f"{INSUFFICIENT_EVIDENCE} Only benchmarks are described [S1]."))
    response = _ask(api.client, alice, query="retrieval", mode="keyword")
    body = response.json()
    assert response.status_code == 200
    assert (body["status"], body["insufficient_evidence"], body["llm_called"]) == ("insufficient_evidence", True, True)
    assert [c["citation_id"] for c in body["citations"]] == ["S1"]


def test_invalid_citations_are_removed_and_reported(api: Api, alice: dict, test_db_url) -> None:
    _seed(test_db_url, "alice@example.com", TEXTS)
    api.use_llm(FakeLLMProvider("Grounded [S1]. Invented [S42]. Range [S1-S3]. Zero [S0]."))
    body = _ask(api.client, alice, query="retrieval", mode="keyword").json()
    assert body["status"] == "answered" and body["answer"] == "Grounded [S1]. Invented. Range. Zero."
    assert [c["citation_id"] for c in body["citations"]] == ["S1"]
    assert [(w["code"], w["marker"], w["label"]) for w in body["citation_warnings"]] == [
        ("unknown_source", "[S42]", "S42"), ("malformed_marker", "[S1-S3]", None), ("malformed_marker", "[S0]", None)
    ]
    assert body["uncited_labels"] == [s["label"] for s in body["sources"] if s["label"] != "S1"]


# --- no LLM call, and the disabled provider ---------------------------------------------------------------


@pytest.mark.parametrize("mode", ["vector", "keyword", "hybrid"])
def test_no_results_is_200_without_an_llm_call(api: Api, alice: dict, mode) -> None:
    llm = api.use_llm(FakeLLMProvider(cite_all))
    response = _ask(api.client, alice, query="zzzznotaword", mode=mode)
    assert response.status_code == 200
    body = response.json()
    assert (body["status"], body["answer"], body["insufficient_evidence"], body["llm_called"]) == (
        "no_relevant_sources", NO_RELEVANT_SOURCES, True, False
    )
    assert (body["citations"], body["sources"], body["context"], body["generation"]) == ([], [], None, None)
    assert llm.requests == []


def test_the_disabled_provider_is_200_without_sources_and_503_with_them(api: Api, alice: dict, test_db_url) -> None:
    api.use_real_llm_dependency()
    empty = _ask(api.client, alice, query="retrieval", mode="keyword")
    assert empty.status_code == 200 and empty.json()["status"] == "no_relevant_sources"
    _seed(test_db_url, "alice@example.com", TEXTS)
    response = _ask(api.client, alice, query="retrieval", mode="keyword")
    assert response.status_code == 503
    assert _error(response) == {"code": "LLM_NOT_CONFIGURED", "details": None,
                                "message": "LLM generation is not configured (LLM_PROVIDER=disabled)."}


def test_nothing_fitting_the_context_budget_is_422(api: Api, alice: dict, test_db_url, monkeypatch) -> None:
    _seed(test_db_url, "alice@example.com", ["retrieval " + "longword " * 400])
    llm = api.use_llm(FakeLLMProvider(cite_all))
    monkeypatch.setenv("RAG_CONTEXT_TOKEN_BUDGET", "256")
    get_settings.cache_clear()
    response = _ask(api.client, alice, query="retrieval", mode="keyword")
    assert response.status_code == 422
    assert _error(response) == {"code": "RAG_CONTEXT_OVERFLOW", "details": None, "message": (
        "None of the 1 retrieved passages fits the context budget (256 tokens). "
        "Raise RAG_CONTEXT_TOKEN_BUDGET or ask a narrower question.")}
    assert llm.requests == []


def test_embedding_model_unavailable_is_503_before_any_llm_call(api: Api, alice: dict, test_db_url) -> None:
    _seed(test_db_url, "alice@example.com", TEXTS)
    llm = api.use_llm(FakeLLMProvider(cite_all))
    api.model.install(error=EmbeddingModelUnavailable("model_files_missing", "weights missing at /secret/path"))
    for mode in ("vector", "hybrid"):
        response = _ask(api.client, alice, query="retrieval", mode=mode)
        assert response.status_code == 503 and _error(response)["code"] == "EMBEDDING_MODEL_UNAVAILABLE"
    assert _ask(api.client, alice, query="retrieval", mode="keyword").status_code == 200
    assert len(llm.requests) == 1


# --- provider failures -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("error", "status", "code", "message"),
    [
        (LLMUnavailable("connection_failed", f"refused {FAKE_BASE_URL}"), 503, "LLM_UNAVAILABLE",
         "The LLM provider is unavailable (connection_failed)."),
        (LLMTimeout("timeout", f"slow {FAKE_KEY}"), 504, "LLM_TIMEOUT",
         "The LLM provider did not answer in time (timeout)."),
        (LLMInvalidResponse("not_json", "raw body <html>"), 502, "LLM_INVALID_RESPONSE",
         "The LLM provider returned an unusable response (not_json)."),
    ],
)
def test_provider_errors_keep_their_mappings(api: Api, alice: dict, test_db_url, error, status, code,
                                              message) -> None:
    _seed(test_db_url, "alice@example.com", TEXTS)
    api.use_llm(FakeLLMProvider(error=error))
    response = _ask(api.client, alice, query="retrieval", mode="keyword")
    assert response.status_code == status
    assert _error(response) == {"code": code, "message": message, "details": None}


def test_an_answer_left_empty_by_citation_cleanup_is_502(api: Api, alice: dict, test_db_url) -> None:
    _seed(test_db_url, "alice@example.com", TEXTS)
    api.use_llm(FakeLLMProvider("[S9] [S1-S3]"))
    response = _ask(api.client, alice, query="retrieval", mode="keyword")
    assert response.status_code == 502 and _error(response)["code"] == "LLM_INVALID_RESPONSE"


def _real_provider(handler) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(base_url=FAKE_BASE_URL, model="kumquat-model:1b", api_key=SecretStr(FAKE_KEY),
                                    timeout_seconds=5, transport=httpx.MockTransport(handler))


def test_the_real_provider_class_on_a_mock_transport_never_leaks_the_key(api: Api, alice: dict, test_db_url,
                                                                          caplog) -> None:
    caplog.set_level(logging.DEBUG)
    _seed(test_db_url, "alice@example.com", TEXTS)
    seen: list[httpx.Request] = []

    def ok(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        prompt = json.loads(request.content)["messages"][1]["content"]
        labels = [line.split('"')[1] for line in prompt.splitlines() if line.startswith("<source id=")]
        return httpx.Response(200, json={
            "model": "kumquat-model:1b", "usage": {"prompt_tokens": 900, "completion_tokens": 9},
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": f"Answer [{labels[0]}]."}}],
        })

    api.use_llm(_real_provider(ok))
    response = _ask(api.client, alice, query="retrieval", mode="keyword")
    assert response.status_code == 200, response.text
    generation = response.json()["generation"]
    assert (generation["provider"], generation["model"], generation["reported_output_tokens"]) == (
        "openai_compatible", "kumquat-model:1b", 9
    )
    assert seen[0].headers["Authorization"] == f"Bearer {FAKE_KEY}"  # the key was used...

    def failing(status: int | None):
        def handler(request: httpx.Request) -> httpx.Response:
            if status is None:
                raise httpx.ReadTimeout("timed out", request=request)
            return httpx.Response(status, text=f"upstream error mentioning {FAKE_KEY}")
        return handler

    bodies = [response.text]
    for status, expected in ((500, 503), (401, 503), (None, 504), (200, 502)):
        api.use_llm(_real_provider(failing(status)))
        failed = _ask(api.client, alice, query="retrieval", mode="keyword")
        assert failed.status_code == expected
        bodies.append(failed.text)
    for leaked in (FAKE_KEY, "kumquat-base", "127.0.0.1:9", "upstream error"):  # ...but never shown or logged
        assert all(leaked not in body for body in bodies) and leaked not in caplog.text
    # The HTTP client's own per-request INFO line (it carries LLM_BASE_URL) is silenced by configure_logging.
    assert logging.getLogger("httpx2").getEffectiveLevel() == logging.WARNING
    assert not [r for r in caplog.records if r.name.startswith("httpx")]


def test_an_unexpected_provider_bug_is_a_generic_500(monkeypatch, test_db_name, storage_root, test_db_url) -> None:
    class Broken(FakeLLMProvider):
        async def generate(self, request):
            raise RuntimeError(f"bug with {FAKE_KEY}")

    with _client(monkeypatch, test_db_name, storage_root, raise_server_exceptions=False) as client:
        FakeModel(client.app, storage_root.parent / "fake-model-dir")
        alice = register_and_login(client, "alice@example.com")
        _seed(test_db_url, "alice@example.com", TEXTS)
        client.app.dependency_overrides[get_llm_provider] = lambda: Broken()
        response = _ask(client, alice, query="retrieval", mode="keyword")
        client.app.dependency_overrides.clear()
    assert response.status_code == 500
    assert _error(response) == {"code": "INTERNAL_ERROR", "message": "An unexpected error occurred.", "details": None}


# --- no transaction during generation, no writes, no sensitive logs ----------------------------------------


def test_no_transaction_or_lock_is_held_while_the_llm_generates(api: Api, alice: dict, test_db_url) -> None:
    _seed(test_db_url, "alice@example.com", TEXTS)
    observed: list = []

    def probe(request) -> str:
        # Runs on the app's event loop inside generate(): query the database from another thread.
        def look() -> None:
            states = [r[0] for r in _sql(
                test_db_url,
                "SELECT state FROM pg_stat_activity WHERE datname = current_database() AND pid <> pg_backend_pid()",
            )]
            locks = _sql(
                test_db_url,
                "SELECT count(*) FROM pg_locks l JOIN pg_class c ON c.oid = l.relation WHERE l.locktype = 'relation' "
                "AND c.relname IN ('users', 'pk_users', 'uq_users_email', 'papers', 'workspaces', 'paper_chunks', "
                "'paper_chunk_embeddings') AND l.pid <> pg_backend_pid()",
            )[0][0]
            observed.append((states, locks))

        thread = threading.Thread(target=look)
        thread.start()
        thread.join(30)
        return cite_all(request)

    api.use_llm(FakeLLMProvider(probe))
    for mode in ("vector", "keyword", "hybrid"):
        assert _ask(api.client, alice, query="retrieval", mode=mode).status_code == 200
    assert len(observed) == 3
    for states, locks in observed:
        assert "idle in transaction" not in states and "active" not in states and locks == 0


def test_asking_never_changes_chunks_or_embeddings(api: Api, alice: dict, test_db_url) -> None:
    _seed(test_db_url, "alice@example.com", TEXTS)
    before = _state(test_db_url)
    api.use_llm(FakeLLMProvider(cite_all))
    for mode in ("vector", "keyword", "hybrid"):
        assert _ask(api.client, alice, query="retrieval", mode=mode).status_code == 200
    api.use_llm(FakeLLMProvider(error=LLMTimeout("timeout", "x")))
    assert _ask(api.client, alice, query="retrieval", mode="keyword").status_code == 504
    assert _state(test_db_url) == before


def test_questions_answers_and_passages_never_reach_the_logs(api: Api, alice: dict, test_db_url, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    _seed(test_db_url, "alice@example.com", [f"{P_MARKER} retrieval evidence"])
    api.use_llm(FakeLLMProvider(f"{A_MARKER} [S1]."))
    for mode in ("vector", "keyword", "hybrid"):
        response = _ask(api.client, alice, query=f"{Q_MARKER} or retrieval evidence", mode=mode)
        assert response.status_code == 200 and A_MARKER in response.json()["answer"]
    api.use_llm(FakeLLMProvider(error=LLMTimeout("timeout", f"{Q_MARKER} {P_MARKER}")))
    failed = _ask(api.client, alice, query=f"{Q_MARKER} or retrieval evidence", mode="keyword")
    assert failed.status_code == 504 and "kumquat" not in failed.text
    assert any(r.getMessage().startswith("RAG ask mode=") for r in caplog.records)
    for marker in (Q_MARKER, P_MARKER, A_MARKER):
        assert marker not in caplog.text


# --- OpenAPI and the guards -----------------------------------------------------------------------------------


def test_openapi_documents_the_endpoint(api: Api) -> None:
    spec = api.client.get("/openapi.json").json()
    operation = spec["paths"][URL_ASK]["post"]
    assert operation["tags"] == ["rag"]
    assert {"200", "401", "404", "422", "502", "503", "504"} <= set(operation["responses"])
    assert "does not prove the statement is correct" in operation["description"]
    schemas = spec["components"]["schemas"]
    request = schemas["RagAskRequest"]["properties"]
    assert (request["top_k"]["minimum"], request["top_k"]["maximum"], request["top_k"]["default"]) == (1, 20, 8)
    assert (request["query"]["minLength"], request["query"]["maxLength"]) == (1, 1000)
    assert set(request["mode"]["enum"]) == {"vector", "keyword", "hybrid"} and request["mode"]["default"] == "hybrid"
    assert schemas["RagAskRequest"].get("additionalProperties") is False
    assert "Unicode characters" in schemas["RagCitation"]["properties"]["first_position"]["description"]
    forbidden = {"rendered", "owner_id", "embedding", "vector", "api_key", "base_url", "storage_key", "messages"}
    for name, schema in schemas.items():
        if name.startswith("Rag"):
            assert set(schema.get("properties", {})).isdisjoint(forbidden), name


def test_api_tests_never_use_the_real_model_or_a_real_llm(api: Api, alice: dict, test_db_url,
                                                          real_model_loads: list, real_llm_calls: list) -> None:
    _seed(test_db_url, "alice@example.com", TEXTS)
    api.use_llm(OpenAICompatibleProvider(base_url="http://127.0.0.1:9/v1", model="m"))  # no transport
    with pytest.raises(AssertionError, match="real LLM HTTP call"):  # the guard refused it
        _ask(api.client, alice, query="retrieval", mode="hybrid")
    assert real_llm_calls == [1] and real_model_loads == []
    assert api.client.app.state.embedding_holder is api.model.holder
