"""RAG API (Day 9, Phase G): request validation and the RagOutcome -> response mapping. No database,
no network: outcomes come from the real RagService with a fake retriever and the fake LLM."""

import dataclasses
import json
import logging
import uuid

import pytest
from pydantic import ValidationError

from app.api.v1.endpoints.rag import rag_response
from app.repositories.retrieval_repository import ChunkMatch
from app.schemas.rag import RagAskRequest, RagAskResponse
from app.services.llm_provider import GenerationResult, TokenUsage
from app.services.rag_prompt import INSUFFICIENT_EVIDENCE, PROMPT_VERSION
from app.services.rag_service import NO_RELEVANT_SOURCES, RagOutcome, RagService
from app.services.retrieval_service import SearchHit, SearchOutcome
from tests.fake_llm import FakeLLMProvider

OWNER = uuid.uuid4()
FORBIDDEN_KEYS = {"rendered", "owner_id", "embedding", "vector", "vectors", "api_key", "base_url", "llm_base_url",
                  "storage_key", "sha256", "messages", "prompt"}


class WordCounter:
    method = "test:words"
    estimated = False

    def count(self, text: str) -> int:
        return len(text.split())


class FakeRetriever:
    def __init__(self, hits: list[SearchHit]) -> None:
        self.hits = hits

    async def search(self, **kwargs) -> SearchOutcome:
        return SearchOutcome(mode=kwargs["mode"], embedding_config="cfg@test", hits=list(self.hits))


class ReportingLLM(FakeLLMProvider):
    async def generate(self, request):
        r = await super().generate(request)
        return GenerationResult(r.text, r.provider, r.model, r.finish_reason,
                                TokenUsage(input_tokens=4321, output_tokens=12), latency_ms=37)


def _hit(text: str, rank: int, **chunk) -> SearchHit:
    values = dict(chunk_id=uuid.uuid4(), paper_id=uuid.uuid4(), workspace_id=uuid.uuid4(), chunk_index=rank,
                  text=text, page_start=rank, page_end=rank + 1, content_type="text", paper_title=f"Paper {rank}",
                  paper_filename=f"p{rank}.pdf", section_heading=f"Section {rank}", section_number=str(rank),
                  score=1 / rank) | chunk
    return SearchHit(ChunkMatch(**values), 1 / rank, rank, rank + 10, 0.5 / rank, None)


async def _outcome(hits: list[SearchHit], llm, *, budget: int = 6000) -> RagOutcome:
    async def counter():
        return WordCounter()

    service = RagService(FakeRetriever(hits), llm, token_budget=budget, counter_loader=counter)
    return await service.ask(owner_id=OWNER, question="What did they find?", mode="hybrid", top_k=5)


def _keys(value) -> set[str]:
    if isinstance(value, dict):
        return set(value) | set().union(*(_keys(v) for v in value.values()))
    if isinstance(value, list):
        return set().union(*(_keys(v) for v in value)) if value else set()
    return set()


# --- request ------------------------------------------------------------------------------------------


def test_request_defaults() -> None:
    request = RagAskRequest(query="  what is DPR?  ")
    assert (request.query, request.mode, request.top_k, request.workspace_id, request.paper_id) == (
        "what is DPR?", "hybrid", 8, None, None
    )


@pytest.mark.parametrize(
    "body",
    [
        {"query": ""}, {"query": "   "}, {"query": "x" * 1001}, {"query": "bad\u0000byte"}, {"query": "bell\u0007"},
        {"query": "esc\u001b"}, {"query": None}, {"query": 5}, {"query": "ok", "mode": "semantic"},
        {"query": "ok", "mode": None}, {"query": "ok", "top_k": 0}, {"query": "ok", "top_k": 21},
        {"query": "ok", "top_k": -1}, {"query": "ok", "top_k": "many"}, {"query": "ok", "top_k": 2.5},
        {"query": "ok", "workspace_id": "not-a-uuid"}, {"query": "ok", "paper_id": "123"},
        {"query": "ok", "owner_id": str(uuid.uuid4())}, {"query": "ok", "question": "other"},
        {"query": "ok", "temperature": 2}, {},
    ],
)
def test_invalid_requests_are_rejected(body: dict) -> None:
    with pytest.raises(ValidationError):
        RagAskRequest.model_validate(body)


@pytest.mark.parametrize("top_k", [1, 8, 20])
def test_top_k_limits_are_inclusive(top_k: int) -> None:
    assert RagAskRequest(query="q", top_k=top_k).top_k == top_k


@pytest.mark.parametrize("query", ["x" * 1000, "tabs\tand\nnewlines\r\nok", "Ünïcödé 质量 ✓", "  " + "y" * 1000 + "  "])
def test_accepted_queries(query: str) -> None:
    assert RagAskRequest(query=query).query == query.strip()


@pytest.mark.parametrize("mode", ["vector", "keyword", "hybrid"])
def test_every_mode_is_accepted(mode: str) -> None:
    ws, paper = uuid.uuid4(), uuid.uuid4()
    request = RagAskRequest(query="q", mode=mode, workspace_id=str(ws), paper_id=str(paper))
    assert (request.mode, request.workspace_id, request.paper_id) == (mode, ws, paper)


# --- response mapping -----------------------------------------------------------------------------------


async def test_an_answer_maps_every_field_from_the_outcome() -> None:
    hits = [_hit("Dense retrieval wins.", 1), _hit("BM25 is a baseline.", 2), _hit("Unrelated passage.", 3)]
    llm = ReportingLLM("Dense wins [S1] [S1]; BM25 [S2]. Invented [S9]. Range [S1-S2].", finish_reason="length")
    outcome = await _outcome(hits, llm)
    response = rag_response("What did they find?", outcome)

    assert (response.query, response.status, response.insufficient_evidence, response.llm_called) == (
        "What did they find?", "answered", False, True
    )
    assert response.answer == outcome.answer == "Dense wins [S1] [S1]; BM25 [S2]. Invented. Range."
    assert [(c.citation_id, c.occurrences, c.first_position) for c in response.citations] == [
        ("S1", 2, outcome.answer.index("[S1]")), ("S2", 1, outcome.answer.index("[S2]"))
    ]
    for cited, hit in zip(response.citations, hits, strict=False):
        chunk = hit.chunk
        assert (cited.chunk_id, cited.paper_id, cited.paper_title, cited.section_heading, cited.page_start,
                cited.page_end) == (chunk.chunk_id, chunk.paper_id, chunk.paper_title, chunk.section_heading,
                                    chunk.page_start, chunk.page_end)
    assert [s.label for s in response.sources] == ["S1", "S2", "S3"]
    for source, context_source in zip(response.sources, outcome.context.sources, strict=True):
        hit, chunk = context_source.hit, context_source.hit.chunk
        assert source.model_dump() == {
            "label": context_source.label, "retrieval_rank": context_source.retrieval_rank,
            "chunk_id": chunk.chunk_id, "paper_id": chunk.paper_id, "workspace_id": chunk.workspace_id,
            "paper_title": chunk.paper_title, "paper_filename": chunk.paper_filename,
            "section_heading": chunk.section_heading, "section_number": chunk.section_number,
            "chunk_index": chunk.chunk_index, "content_type": chunk.content_type, "page_start": chunk.page_start,
            "page_end": chunk.page_end, "text": chunk.text, "score": hit.score, "vector_rank": hit.vector_rank,
            "keyword_rank": hit.keyword_rank, "token_count": context_source.token_count,
        }
    assert response.uncited_labels == ["S3"]
    assert [(w.code, w.marker, w.label) for w in response.citation_warnings] == [
        ("unknown_source", "[S9]", "S9"), ("malformed_marker", "[S1-S2]", None), ("answer_truncated", None, None)
    ]
    assert [w.message for w in response.citation_warnings] == [w.message for w in outcome.citation_warnings]
    assert response.retrieval.model_dump() == {"mode": "hybrid", "top_k": 5, "embedding_config": "cfg@test",
                                               "hits_retrieved": 3}
    assert response.context.model_dump() == {
        "token_budget": 6000, "tokens_used": outcome.context.tokens_used, "token_method": "test:words",
        "tokens_estimated": False, "excluded": [],
    }
    assert response.generation.model_dump() == {
        "provider": "fake", "model": "fake-model", "finish_reason": "length", "prompt_version": PROMPT_VERSION,
        "prompt_tokens_estimate": outcome.prompt_tokens_estimate, "reported_input_tokens": 4321,
        "reported_output_tokens": 12, "latency_ms": 37,
    }
    assert response.timing.model_dump() == {"retrieval_ms": outcome.retrieval_ms,
                                            "generation_ms": outcome.generation_ms, "total_ms": outcome.total_ms}


async def test_excluded_passages_are_listed_with_their_reasons() -> None:
    first = _hit("Same words here.", 1)
    hits = [first, _hit("Same words here.", 2), _hit("word " * 300, 3), _hit("  ", 4)]
    outcome = await _outcome(hits, FakeLLMProvider("Answer [S1]."), budget=50)
    excluded = rag_response("q", outcome).context.excluded
    assert [(e.chunk_id, e.retrieval_rank, e.reason, e.duplicate_of) for e in excluded] == [
        (hits[1].chunk.chunk_id, 2, "duplicate_text", "S1"), (hits[2].chunk.chunk_id, 3, "exceeds_budget", None),
        (hits[3].chunk.chunk_id, 4, "empty_text", None),
    ]
    assert excluded[1].token_count == outcome.context.excluded[1].token_count > 50
    assert excluded[0].paper_id == hits[1].chunk.paper_id


async def test_insufficient_evidence_maps_through() -> None:
    outcome = await _outcome([_hit("Only BM25.", 1)], FakeLLMProvider(INSUFFICIENT_EVIDENCE))
    response = rag_response("q", outcome)
    assert (response.status, response.insufficient_evidence, response.llm_called) == (
        "insufficient_evidence", True, True
    )
    assert response.citations == [] and response.uncited_labels == ["S1"] and response.citation_warnings == []


async def test_no_hits_has_no_context_no_generation_and_no_sources() -> None:
    llm = FakeLLMProvider("never")
    response = rag_response("q", await _outcome([], llm))
    assert llm.requests == []
    assert (response.status, response.answer, response.insufficient_evidence, response.llm_called) == (
        "no_relevant_sources", NO_RELEVANT_SOURCES, True, False
    )
    assert (response.context, response.generation, response.sources, response.citations) == (None, None, [], [])
    assert response.retrieval.hits_retrieved == 0 and response.timing.generation_ms == 0


async def test_only_empty_passages_keeps_the_context_but_no_generation() -> None:
    response = rag_response("q", await _outcome([_hit(" ", 1)], FakeLLMProvider("never")))
    assert response.status == "no_relevant_sources" and response.generation is None and response.sources == []
    assert [e.reason for e in response.context.excluded] == ["empty_text"]


async def test_the_response_exposes_no_internal_fields() -> None:
    outcome = await _outcome([_hit("a", 1), _hit("b", 2)], ReportingLLM("A [S1] [S7]."))
    payload = json.loads(rag_response("q", outcome).model_dump_json())
    assert _keys(payload).isdisjoint(FORBIDDEN_KEYS)
    assert outcome.context.sources[0].rendered not in json.dumps(payload)  # the prompt block itself
    for schema in RagAskResponse.model_json_schema()["$defs"].values():
        assert set(schema.get("properties", {})).isdisjoint(FORBIDDEN_KEYS)


async def test_citation_metadata_comes_from_retrieval_even_if_the_model_names_pages() -> None:
    llm = FakeLLMProvider("See page 99 of 'Fake Title' [S1].")
    response = rag_response("q", await _outcome([_hit("text", 1, page_start=3, page_end=4, paper_title="Real")], llm))
    (citation,) = response.citations
    assert (citation.page_start, citation.page_end, citation.paper_title) == (3, 4, "Real")


async def test_timings_and_retrieval_info_come_from_the_outcome_fields() -> None:
    outcome = await _outcome([_hit("text", 1)], FakeLLMProvider("A [S1]."))
    outcome = dataclasses.replace(outcome, retrieval_ms=11, generation_ms=22, total_ms=40, hits_retrieved=7, top_k=9)
    response = rag_response("q", outcome)
    assert response.timing.model_dump() == {"retrieval_ms": 11, "generation_ms": 22, "total_ms": 40}
    assert (response.retrieval.hits_retrieved, response.retrieval.top_k) == (7, 9)


# --- logging: the HTTP client's per-request INFO lines (they carry LLM_BASE_URL) are not logged ----------


def test_configure_logging_quiets_the_http_client_and_keeps_the_rest(monkeypatch) -> None:
    from app.core import logging as app_logging

    calls: list[dict] = []
    monkeypatch.setattr(logging, "basicConfig", lambda **kwargs: calls.append(kwargs))  # leave pytest's handlers
    names = ("httpx2", "httpx", "sqlalchemy.engine", "app", "uvicorn")
    saved = {name: logging.getLogger(name).level for name in names}
    try:
        for name in names:
            logging.getLogger(name).setLevel(logging.NOTSET)
        app_logging.configure_logging("DEBUG")
        assert calls == [{"level": "DEBUG", "format": app_logging.LOG_FORMAT, "force": True}]  # unchanged
        levels = {name: logging.getLogger(name).level for name in names}
        assert levels == {"httpx2": logging.WARNING, "httpx": logging.WARNING, "sqlalchemy.engine": logging.WARNING,
                          "app": logging.NOTSET, "uvicorn": logging.NOTSET}
        assert not logging.getLogger("httpx2").isEnabledFor(logging.INFO)
        assert logging.getLogger("httpx2").isEnabledFor(logging.WARNING)
    finally:
        for name, level in saved.items():
            logging.getLogger(name).setLevel(level)
