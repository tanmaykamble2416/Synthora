"""RAG orchestration (Day 9, Phase F): question -> Day 8 retrieval -> context -> prompt -> LLM ->
validated citations. Provider-independent; nothing is persisted.

    1. validate      question (1-1000 characters), mode, top_k (1-20)
    2. retrieve      RetrievalService.search(owner_id=...): the ONLY data access. Ownership, the
                     workspace/paper filters and processed-paper rules are Day 8's, unchanged; its
                     errors (404 filter not found, 422 query, 503 embedding model) pass through.
                     It opens and closes its own short transactions before returning.
    3. no hits       200 "no_relevant_sources", fixed answer, no citations, no LLM call
    4. context       Phase C, in a worker thread. No source left:
                       - because of the budget  -> 422 RAG_CONTEXT_OVERFLOW
                       - otherwise (empty text) -> 200 "no_relevant_sources"
                     either way, no LLM call
    5. prompt        Phase D (system rules + user question and sources)
    6. generate      the injected LLMProvider, with NO database session or transaction open. The
                     disabled provider raises here, so usable sources + LLM_PROVIDER=disabled is
                     503 LLM_NOT_CONFIGURED. Provider errors become the approved HTTP errors.
    7. citations     Phase E: markers resolved against the context only; an answer left empty by
                     marker removal is 502 LLM_INVALID_RESPONSE. Extra warnings: answer_truncated
                     (finish_reason "length") and prompt_possibly_truncated (provider-reported
                     prompt tokens below half the estimate: e.g. a model context window too small).
    8. status        "answered" | "insufficient_evidence" (the model said so) | "no_relevant_sources"

Logs carry counts, timings, provider and model only: never the question, the answer, passages or
keys. Error messages are fixed text (app_error_handler logs them).
"""

import asyncio
import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal, Protocol

from app.core.config import Settings
from app.core.exceptions import (
    AppError,
    LLMInvalidResponseError,
    LLMNotConfiguredError,
    LLMTimeoutError,
    LLMUnavailableError,
    RagContextOverflowError,
)
from app.services.embedding_provider import EmbeddingProviderHolder
from app.services.llm_provider import (
    GenerationRequest,
    GenerationResult,
    LLMError,
    LLMInvalidResponse,
    LLMNotConfigured,
    LLMProvider,
    LLMTimeout,
    LLMUnavailable,
)
from app.services.rag_citations import Citation, CitationWarning, map_citations, warning
from app.services.rag_context import (
    ContextTokenCounter,
    RagContext,
    build_context_async,
    load_context_token_counter_async,
)
from app.services.rag_prompt import PROMPT_VERSION, build_messages, estimate_prompt_tokens, render_source
from app.services.retrieval_service import SEARCH_MODES, SEARCH_QUERY_MAX_LENGTH, SearchMode, SearchOutcome

logger = logging.getLogger(__name__)

RAG_TOP_K_MIN, RAG_TOP_K_MAX, RAG_TOP_K_DEFAULT = 1, 20, 8
RAG_QUESTION_MAX_LENGTH = SEARCH_QUERY_MAX_LENGTH  # the question is also the retrieval query
NO_RELEVANT_SOURCES = "No relevant research passages were found in your papers for this question."
PROMPT_TRUNCATION_RATIO = 0.5

RagStatus = Literal["answered", "insufficient_evidence", "no_relevant_sources"]
_BUDGET_REASONS = frozenset({"exceeds_budget", "budget_exhausted"})
_SAFE_REASON = re.compile(r"^[a-z][a-z_]{0,39}$")


class Retriever(Protocol):
    """What the RAG service needs from Day 8 (RetrievalService satisfies it as is)."""

    async def search(
        self,
        *,
        owner_id: uuid.UUID,
        query: str,
        mode: SearchMode,
        top_k: int,
        workspace_id: uuid.UUID | None = None,
        paper_id: uuid.UUID | None = None,
    ) -> SearchOutcome: ...


CounterLoader = Callable[[], Awaitable[ContextTokenCounter]]


@dataclass(frozen=True, slots=True)
class RagOutcome:
    status: RagStatus
    answer: str
    insufficient_evidence: bool  # True for "insufficient_evidence" and "no_relevant_sources"
    llm_called: bool
    mode: SearchMode
    top_k: int
    embedding_config: str
    hits_retrieved: int
    context: RagContext | None  # None when retrieval found nothing
    citations: tuple[Citation, ...]
    citation_warnings: tuple[CitationWarning, ...]
    uncited_labels: tuple[str, ...]
    prompt_version: str | None  # set when the LLM was called
    prompt_tokens_estimate: int | None
    generation: GenerationResult | None  # provider, model, finish reason, reported usage, latency
    retrieval_ms: int
    generation_ms: int
    total_ms: int


class RagService:
    def __init__(
        self,
        retriever: Retriever,
        llm: LLMProvider,
        *,
        token_budget: int,
        counter_loader: CounterLoader,
    ) -> None:
        if token_budget < 1:
            raise ValueError("token_budget must be at least 1")
        self._retriever = retriever
        self._llm = llm
        self._token_budget = token_budget
        self._counter_loader = counter_loader

    @classmethod
    def from_settings(
        cls, settings: Settings, retriever: Retriever, llm: LLMProvider, holder: EmbeddingProviderHolder
    ) -> "RagService":
        """RAG_CONTEXT_TOKEN_BUDGET from the settings; tokens counted with the local BGE tokenizer
        (pinned SHA-256) in the embedding model folder, or the labelled estimate."""
        tokenizer_path = holder.model_dir / holder.spec.tokenizer_file

        async def counter() -> ContextTokenCounter:
            return await load_context_token_counter_async(
                tokenizer_path, expected_sha256=holder.spec.tokenizer_sha256, name=holder.spec.name
            )

        return cls(retriever, llm, token_budget=settings.rag_context_token_budget, counter_loader=counter)

    async def ask(
        self,
        *,
        owner_id: uuid.UUID,
        question: str,
        mode: SearchMode,
        top_k: int = RAG_TOP_K_DEFAULT,
        workspace_id: uuid.UUID | None = None,
        paper_id: uuid.UUID | None = None,
    ) -> RagOutcome:
        question = question.strip() if isinstance(question, str) else question
        if not isinstance(question, str) or not question or len(question) > RAG_QUESTION_MAX_LENGTH:
            raise ValueError(f"question must be 1-{RAG_QUESTION_MAX_LENGTH} characters")
        if mode not in SEARCH_MODES:
            raise ValueError(f"mode must be one of {SEARCH_MODES}")
        if not RAG_TOP_K_MIN <= top_k <= RAG_TOP_K_MAX:
            raise ValueError(f"top_k must be between {RAG_TOP_K_MIN} and {RAG_TOP_K_MAX}")
        started = time.perf_counter()

        outcome = await self._retriever.search(
            owner_id=owner_id, query=question, mode=mode, top_k=top_k, workspace_id=workspace_id, paper_id=paper_id
        )
        retrieval_ms = _ms(started)
        base = {"mode": mode, "top_k": top_k, "embedding_config": outcome.embedding_config,
                "hits_retrieved": len(outcome.hits), "retrieval_ms": retrieval_ms}
        if not outcome.hits:
            return self._finish(_no_sources(None, base, started))

        counter = await self._counter_loader()
        context = await build_context_async(
            outcome.hits, token_budget=self._token_budget, counter=counter, render=render_source
        )
        if not context.sources:
            if any(e.reason in _BUDGET_REASONS for e in context.excluded):
                raise RagContextOverflowError(
                    f"None of the {len(outcome.hits)} retrieved passages fits the context budget "
                    f"({self._token_budget} tokens). Raise RAG_CONTEXT_TOKEN_BUDGET or ask a narrower question."
                )
            return self._finish(_no_sources(context, base, started))

        messages = build_messages(question, context)
        prompt_tokens = await asyncio.to_thread(estimate_prompt_tokens, messages, counter)
        generation_started = time.perf_counter()
        try:
            result = await self._llm.generate(GenerationRequest(messages))  # no DB session is open here
        except LLMError as exc:
            raise _to_app_error(exc) from None
        generation_ms = _ms(generation_started)

        mapped = map_citations(result.text, context)
        if not mapped.answer:
            raise LLMInvalidResponseError(
                "The LLM provider returned an unusable response (no answer text after citation cleanup)."
            )
        warnings = list(mapped.warnings)
        if result.finish_reason == "length":
            warnings.append(warning("answer_truncated"))
        reported = result.usage.input_tokens
        if reported is not None and reported < PROMPT_TRUNCATION_RATIO * prompt_tokens:
            warnings.append(warning("prompt_possibly_truncated"))

        status: RagStatus = "insufficient_evidence" if mapped.insufficient_evidence else "answered"
        return self._finish(
            RagOutcome(
                status=status, answer=mapped.answer, insufficient_evidence=mapped.insufficient_evidence,
                llm_called=True, context=context, citations=mapped.citations, citation_warnings=tuple(warnings),
                uncited_labels=mapped.uncited_labels, prompt_version=PROMPT_VERSION,
                prompt_tokens_estimate=prompt_tokens, generation=result, generation_ms=generation_ms,
                total_ms=_ms(started), **base,
            )
        )

    def _finish(self, outcome: RagOutcome) -> RagOutcome:
        context = outcome.context
        logger.info(
            "RAG ask mode=%s top_k=%d hits=%d sources=%d excluded=%d tokens=%s/%d method=%s status=%s "
            "llm_called=%s provider=%s model=%s citations=%d warnings=%d retrieval_ms=%d generation_ms=%d total_ms=%d",
            outcome.mode, outcome.top_k, outcome.hits_retrieved, len(context.sources) if context else 0,
            len(context.excluded) if context else 0, context.tokens_used if context else 0, self._token_budget,
            context.token_method if context else "-", outcome.status, outcome.llm_called,
            outcome.generation.provider if outcome.generation else "-",
            outcome.generation.model if outcome.generation else "-", len(outcome.citations),
            len(outcome.citation_warnings), outcome.retrieval_ms, outcome.generation_ms, outcome.total_ms,
        )
        return outcome


def _no_sources(context: RagContext | None, base: dict, started: float) -> RagOutcome:
    return RagOutcome(
        status="no_relevant_sources", answer=NO_RELEVANT_SOURCES, insufficient_evidence=True, llm_called=False,
        context=context, citations=(), citation_warnings=(), uncited_labels=(), prompt_version=None,
        prompt_tokens_estimate=None, generation=None, generation_ms=0, total_ms=_ms(started), **base,
    )


def _to_app_error(exc: LLMError) -> AppError:
    """Provider-independent errors -> the approved HTTP errors, with fixed messages only."""
    reason = exc.reason if isinstance(exc.reason, str) and _SAFE_REASON.fullmatch(exc.reason) else "unknown"
    if isinstance(exc, LLMNotConfigured):
        return LLMNotConfiguredError("LLM generation is not configured (LLM_PROVIDER=disabled).")
    if isinstance(exc, LLMTimeout):
        return LLMTimeoutError(f"The LLM provider did not answer in time ({reason}).")
    if isinstance(exc, LLMInvalidResponse):
        return LLMInvalidResponseError(f"The LLM provider returned an unusable response ({reason}).")
    if isinstance(exc, LLMUnavailable):
        return LLMUnavailableError(f"The LLM provider is unavailable ({reason}).")
    return LLMUnavailableError("The LLM provider failed (unknown).")


def _ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)
