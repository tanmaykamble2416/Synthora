"""RAG orchestration (Day 9, Phase F): unit tests with a fake retriever, the fake LLM and a fake
token counter. No database, no network, no real model."""

import logging
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.exceptions import (
    EmbeddingUnavailableError,
    LLMInvalidResponseError,
    LLMNotConfiguredError,
    LLMTimeoutError,
    LLMUnavailableError,
    NotFoundError,
    RagContextOverflowError,
    SearchQueryError,
)
from app.repositories.retrieval_repository import ChunkMatch
from app.services.embedding_provider import BGE_SMALL_EN_V1_5, EmbeddingProviderHolder
from app.services.llm_provider import (
    DisabledLLMProvider,
    GenerationRequest,
    GenerationResult,
    LLMInvalidResponse,
    LLMTimeout,
    LLMUnavailable,
    TokenUsage,
)
from app.services.rag_context import ESTIMATE_METHOD
from app.services.rag_prompt import INSUFFICIENT_EVIDENCE, PROMPT_VERSION, build_messages
from app.services.rag_service import (
    NO_RELEVANT_SOURCES,
    RAG_TOP_K_DEFAULT,
    RagService,
)
from app.services.retrieval_service import SearchHit, SearchOutcome
from tests.fake_llm import FakeLLMProvider

OWNER = uuid.uuid4()
QUESTION = "How does dense retrieval compare with BM25?"
SECRET_QUESTION = "kumquat-question-marker"
SECRET_PASSAGE = "kumquat-passage-marker"
SECRET_ANSWER = "kumquat-answer-marker"


class WordCounter:
    method = "test:words"
    estimated = False

    def __init__(self) -> None:
        self.threads: set[int] = set()

    def count(self, text: str) -> int:
        self.threads.add(threading.get_ident())
        return len(text.split())


@dataclass
class FakeRetriever:
    hits: list[SearchHit] = field(default_factory=list)
    error: Exception | None = None
    calls: list[dict] = field(default_factory=list)

    async def search(self, **kwargs) -> SearchOutcome:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return SearchOutcome(mode=kwargs["mode"], embedding_config="cfg@test", hits=list(self.hits))


def _hit(text: str, rank: int = 1) -> SearchHit:
    chunk = ChunkMatch(
        chunk_id=uuid.uuid4(), paper_id=uuid.uuid4(), workspace_id=uuid.uuid4(), chunk_index=rank, text=text,
        page_start=rank, page_end=rank, content_type="text", paper_title=f"Paper {rank}",
        paper_filename=f"p{rank}.pdf", section_heading=None, section_number=None, score=1 / rank,
    )
    return SearchHit(chunk, 1 / rank, rank, None, 1 / rank, None)


def _service(retriever: FakeRetriever, llm, *, budget: int = 6000, counter=None) -> RagService:
    counter = counter or WordCounter()

    async def load():
        return counter

    return RagService(retriever, llm, token_budget=budget, counter_loader=load)


async def _ask(service: RagService, **overrides):
    args = {"owner_id": OWNER, "question": QUESTION, "mode": "hybrid", "top_k": 5} | overrides
    return await service.ask(**args)


# --- the happy path ------------------------------------------------------------------------------------


async def test_end_to_end_with_the_fake_provider() -> None:
    retriever = FakeRetriever([_hit("Dense retrieval wins.", 1), _hit("BM25 is a strong baseline.", 2)])
    llm = FakeLLMProvider("DPR beats BM25 [S1], although BM25 remains strong [S2].")
    outcome = await _ask(_service(retriever, llm), workspace_id=uuid.uuid4())

    (call,) = retriever.calls
    assert call == {"owner_id": OWNER, "query": QUESTION, "mode": "hybrid", "top_k": 5,
                    "workspace_id": call["workspace_id"], "paper_id": None}
    (request,) = llm.requests
    assert request == GenerationRequest(build_messages(QUESTION, outcome.context))  # exactly the Phase D prompt
    assert (outcome.status, outcome.insufficient_evidence, outcome.llm_called) == ("answered", False, True)
    assert outcome.answer == "DPR beats BM25 [S1], although BM25 remains strong [S2]."
    assert [c.citation_id for c in outcome.citations] == ["S1", "S2"]
    assert [c.source.hit for c in outcome.citations] == retriever.hits  # metadata from retrieval, untouched
    assert (outcome.citation_warnings, outcome.uncited_labels) == ((), ())
    assert (outcome.mode, outcome.top_k, outcome.embedding_config, outcome.hits_retrieved) == ("hybrid", 5,
                                                                                                "cfg@test", 2)
    assert (outcome.prompt_version, outcome.generation.provider, outcome.generation.model) == (PROMPT_VERSION,
                                                                                               "fake", "fake-model")
    assert outcome.prompt_tokens_estimate == sum(len(m.content.split()) for m in request.messages)
    assert outcome.context.token_method == "test:words" and outcome.context.tokens_estimated is False
    assert outcome.total_ms >= outcome.retrieval_ms >= 0 and outcome.generation_ms >= 0


@pytest.mark.parametrize("mode", ["keyword", "vector", "hybrid"])
async def test_every_retrieval_mode_is_passed_through(mode: str) -> None:
    retriever = FakeRetriever([_hit("text", 1)])
    outcome = await _ask(_service(retriever, FakeLLMProvider("Answer [S1].")), mode=mode)
    assert retriever.calls[0]["mode"] == mode and outcome.mode == mode


async def test_the_default_top_k_is_eight() -> None:
    retriever = FakeRetriever([_hit("text")])
    service = _service(retriever, FakeLLMProvider("A [S1]."))
    await service.ask(owner_id=OWNER, question=QUESTION, mode="keyword")
    assert retriever.calls[0]["top_k"] == RAG_TOP_K_DEFAULT == 8


async def test_insufficient_evidence_is_a_status_of_its_own() -> None:
    llm = FakeLLMProvider(f"{INSUFFICIENT_EVIDENCE} The sources only discuss BM25 [S1].")
    outcome = await _ask(_service(FakeRetriever([_hit("BM25 only.")]), llm))
    assert (outcome.status, outcome.insufficient_evidence, outcome.llm_called) == (
        "insufficient_evidence", True, True
    )
    assert [c.citation_id for c in outcome.citations] == ["S1"]


async def test_context_is_built_off_the_event_loop() -> None:
    counter = WordCounter()
    await _ask(_service(FakeRetriever([_hit("text")]), FakeLLMProvider("A [S1]."), counter=counter))
    assert counter.threads and threading.get_ident() not in counter.threads


# --- no LLM call ----------------------------------------------------------------------------------------


async def test_no_hits_means_no_llm_call_and_no_relevant_sources() -> None:
    llm = FakeLLMProvider("never")
    outcome = await _ask(_service(FakeRetriever([]), llm))
    assert llm.requests == []
    assert (outcome.status, outcome.answer, outcome.insufficient_evidence, outcome.llm_called) == (
        "no_relevant_sources", NO_RELEVANT_SOURCES, True, False
    )
    assert (outcome.citations, outcome.context, outcome.generation, outcome.prompt_version) == ((), None, None, None)


async def test_no_hits_is_200_even_when_the_provider_is_disabled() -> None:
    outcome = await _ask(_service(FakeRetriever([]), DisabledLLMProvider()))
    assert outcome.status == "no_relevant_sources" and outcome.llm_called is False


async def test_only_empty_passages_means_no_relevant_sources_without_a_call() -> None:
    llm = FakeLLMProvider("never")
    outcome = await _ask(_service(FakeRetriever([_hit("   ", 1), _hit("\n\t", 2)]), llm))
    assert llm.requests == [] and outcome.status == "no_relevant_sources"
    assert [e.reason for e in outcome.context.excluded] == ["empty_text", "empty_text"]


async def test_nothing_fitting_the_budget_is_a_context_overflow() -> None:
    llm = FakeLLMProvider("never")
    service = _service(FakeRetriever([_hit("word " * 500, 1), _hit("word " * 600 + "x", 2)]), llm, budget=100)
    with pytest.raises(RagContextOverflowError) as caught:
        await _ask(service)
    assert llm.requests == []
    assert (caught.value.status_code, caught.value.code) == (422, "RAG_CONTEXT_OVERFLOW")
    assert str(caught.value) == ("None of the 2 retrieved passages fits the context budget (100 tokens). "
                                 "Raise RAG_CONTEXT_TOKEN_BUDGET or ask a narrower question.")


# --- provider errors ------------------------------------------------------------------------------------


async def test_usable_sources_with_the_disabled_provider_is_503() -> None:
    with pytest.raises(LLMNotConfiguredError) as caught:
        await _ask(_service(FakeRetriever([_hit("text")]), DisabledLLMProvider()))
    assert (caught.value.status_code, caught.value.code) == (503, "LLM_NOT_CONFIGURED")


@pytest.mark.parametrize(
    ("error", "app_error", "status", "code", "message"),
    [
        (LLMUnavailable("connection_failed", "x"), LLMUnavailableError, 503, "LLM_UNAVAILABLE",
         "The LLM provider is unavailable (connection_failed)."),
        (LLMUnavailable("auth_rejected", "x", http_status=401), LLMUnavailableError, 503, "LLM_UNAVAILABLE",
         "The LLM provider is unavailable (auth_rejected)."),
        (LLMTimeout("timeout", "x"), LLMTimeoutError, 504, "LLM_TIMEOUT",
         "The LLM provider did not answer in time (timeout)."),
        (LLMInvalidResponse("not_json", "x"), LLMInvalidResponseError, 502, "LLM_INVALID_RESPONSE",
         "The LLM provider returned an unusable response (not_json)."),
        (LLMUnavailable("Weird Reason with SECRET sk-123", "x"), LLMUnavailableError, 503, "LLM_UNAVAILABLE",
         "The LLM provider is unavailable (unknown)."),
    ],
)
async def test_provider_errors_become_the_approved_http_errors(error, app_error, status, code, message) -> None:
    with pytest.raises(app_error) as caught:
        await _ask(_service(FakeRetriever([_hit("text")]), FakeLLMProvider(error=error)))
    assert (caught.value.status_code, caught.value.code, str(caught.value)) == (status, code, message)
    assert caught.value.__cause__ is None  # provider details are not chained into the response path


async def test_an_answer_left_empty_by_marker_removal_is_invalid() -> None:
    with pytest.raises(LLMInvalidResponseError) as caught:
        await _ask(_service(FakeRetriever([_hit("text")]), FakeLLMProvider("[S9] [S1-S3]")))
    assert caught.value.code == "LLM_INVALID_RESPONSE" and "citation cleanup" in str(caught.value)


async def test_unexpected_errors_are_not_disguised() -> None:
    class Broken(FakeLLMProvider):
        async def generate(self, request):
            raise RuntimeError("bug")

    with pytest.raises(RuntimeError):
        await _ask(_service(FakeRetriever([_hit("text")]), Broken()))


@pytest.mark.parametrize(
    "error", [NotFoundError("Paper not found."), SearchQueryError("too long"), EmbeddingUnavailableError("x")]
)
async def test_retrieval_errors_pass_through_and_the_llm_is_never_called(error) -> None:
    llm = FakeLLMProvider("never")
    with pytest.raises(type(error)):
        await _ask(_service(FakeRetriever(error=error), llm))
    assert llm.requests == []


# --- warnings ---------------------------------------------------------------------------------------------


async def test_citation_warnings_are_reported() -> None:
    llm = FakeLLMProvider("Claim [S1]. Invented [S7]. Range [S1-S2].")
    outcome = await _ask(_service(FakeRetriever([_hit("a", 1), _hit("b", 2)]), llm))
    assert outcome.answer == "Claim [S1]. Invented. Range."
    assert [w.code for w in outcome.citation_warnings] == ["unknown_source", "malformed_marker"]
    assert outcome.uncited_labels == ("S2",)


async def test_truncated_answers_and_truncated_prompts_are_flagged() -> None:
    class Reporting(FakeLLMProvider):
        def __init__(self, reported: int | None, finish: str) -> None:
            super().__init__("Partial [S1]", finish_reason=finish)
            self.reported = reported

        async def generate(self, request):
            result = await super().generate(request)
            return GenerationResult(result.text, result.provider, result.model, result.finish_reason,
                                    TokenUsage(input_tokens=self.reported, output_tokens=3))

    hits = [_hit("passage " * 50, 1)]
    cut = await _ask(_service(FakeRetriever(hits), Reporting(reported=5, finish="length")))
    assert [w.code for w in cut.citation_warnings] == ["answer_truncated", "prompt_possibly_truncated"]
    fine = await _ask(_service(FakeRetriever(hits), Reporting(reported=10_000, finish="stop")))
    assert fine.citation_warnings == ()
    unknown = await _ask(_service(FakeRetriever(hits), Reporting(reported=None, finish="stop")))
    assert unknown.citation_warnings == ()  # no reported count: no guess


async def test_an_uncited_answer_is_flagged_but_still_returned() -> None:
    outcome = await _ask(_service(FakeRetriever([_hit("a")]), FakeLLMProvider("Confident but uncited.")))
    assert outcome.status == "answered" and [w.code for w in outcome.citation_warnings] == ["uncited_answer"]


# --- validation, construction, logging ---------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [{"question": ""}, {"question": "   "}, {"question": "x" * 1001}, {"question": None}, {"mode": "semantic"},
     {"top_k": 0}, {"top_k": 21}],
)
async def test_bad_arguments_are_rejected_before_retrieval(overrides: dict) -> None:
    retriever = FakeRetriever([_hit("text")])
    with pytest.raises(ValueError):
        await _ask(_service(retriever, FakeLLMProvider("x")), **overrides)
    assert retriever.calls == []


async def test_top_k_limits_and_question_trimming() -> None:
    retriever = FakeRetriever([_hit("text")])
    service = _service(retriever, FakeLLMProvider("A [S1]."))
    await _ask(service, top_k=1, question="  padded question  ")
    await _ask(service, top_k=20)
    assert [c["top_k"] for c in retriever.calls] == [1, 20] and retriever.calls[0]["query"] == "padded question"
    with pytest.raises(ValueError, match="token_budget"):
        RagService(retriever, FakeLLMProvider(), token_budget=0, counter_loader=None)


async def test_from_settings_uses_the_budget_and_the_pinned_local_tokenizer(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, postgres_user="u", postgres_password="p", postgres_db="d",
                        jwt_secret_key="a-valid-test-secret-that-is-long-enough-123456", rag_context_token_budget=256)
    holder = EmbeddingProviderHolder(lambda: None, spec=BGE_SMALL_EN_V1_5, model_dir=tmp_path / "no-model")
    retriever = FakeRetriever([_hit("word " * 100)])
    service = RagService.from_settings(settings, retriever, FakeLLMProvider("A [S1]."), holder)
    outcome = await _ask(service)
    assert outcome.context.token_budget == 256
    assert (outcome.context.token_method, outcome.context.tokens_estimated) == (ESTIMATE_METHOD, True)  # no file


async def test_logs_carry_counts_only(caplog) -> None:
    caplog.set_level(logging.DEBUG)
    retriever = FakeRetriever([_hit(f"{SECRET_PASSAGE} text")])
    await _ask(_service(retriever, FakeLLMProvider(f"{SECRET_ANSWER} [S1].")), question=f"{SECRET_QUESTION}?")
    with pytest.raises(LLMTimeoutError):
        await _ask(_service(retriever, FakeLLMProvider(error=LLMTimeout("timeout", "sk-secret"))))
    lines = [r.getMessage() for r in caplog.records if r.name == "app.services.rag_service"]
    assert any(line.startswith("RAG ask mode=hybrid top_k=5 hits=1 sources=1") for line in lines)
    for secret in (SECRET_QUESTION, SECRET_PASSAGE, SECRET_ANSWER, "sk-secret"):
        assert secret not in caplog.text
