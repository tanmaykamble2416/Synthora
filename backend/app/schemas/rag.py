"""Day 9, Phase G: request and response of POST /api/v1/rag/ask.

Every response field comes from the RAG service's outcome (or echoes the request). Citation and
source metadata comes from retrieval, never from model-generated text. The answer and the warning
markers ARE model-generated: clients must render them as plain text, never as HTML.
"""

import unicodedata
import uuid
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.schemas.common import InputSchema
from app.services.rag_citations import CitationWarningCode
from app.services.rag_context import ExclusionReason
from app.services.rag_service import (
    RAG_QUESTION_MAX_LENGTH,
    RAG_TOP_K_DEFAULT,
    RAG_TOP_K_MAX,
    RAG_TOP_K_MIN,
    RagStatus,
)
from app.services.retrieval_service import SearchMode


class RagAskRequest(InputSchema):
    query: str = Field(
        min_length=1,
        max_length=RAG_QUESTION_MAX_LENGTH,
        description="The question (1-1000 characters). It is also the retrieval query.",
    )
    mode: SearchMode = Field(
        default="hybrid",
        description="Retrieval: vector (semantic), keyword (full-text) or hybrid (both, fused by RRF).",
    )
    workspace_id: uuid.UUID | None = Field(default=None, description="Only this workspace (must be yours).")
    paper_id: uuid.UUID | None = Field(default=None, description="Only this paper (must be yours).")
    top_k: int = Field(
        default=RAG_TOP_K_DEFAULT,
        ge=RAG_TOP_K_MIN,
        le=RAG_TOP_K_MAX,
        description="How many passages to retrieve (1-20); those that fit the context budget are sent to the LLM.",
    )

    @field_validator("query")
    @classmethod
    def no_control_characters(cls, value: str) -> str:
        # NUL and other control characters cannot be searched or stored; tabs and newlines are fine.
        if any(unicodedata.category(ch) == "Cc" and ch not in "\t\n\r" for ch in value):
            raise ValueError("query must not contain control characters")
        return value


class RagSource(BaseModel):
    """A retrieved passage that was given to the LLM, labelled S1, S2, ... in retrieval order."""

    label: str = Field(description='The label the answer cites it by, e.g. "S1" for the marker [S1].')
    retrieval_rank: int = Field(description="1-based position in the retrieval results.")
    chunk_id: uuid.UUID
    paper_id: uuid.UUID
    workspace_id: uuid.UUID
    paper_title: str | None
    paper_filename: str
    section_heading: str | None
    section_number: str | None
    chunk_index: int
    content_type: Literal["text", "table"] | None
    page_start: int
    page_end: int
    text: str = Field(description="The passage text, as stored for your paper.")
    score: float = Field(description="Retrieval score; comparable only within one response.")
    vector_rank: int | None
    keyword_rank: int | None
    token_count: int = Field(description="Tokens this passage used in the context (see context.token_method).")


class RagCitation(BaseModel):
    """A source the answer cites. Shows which passage a statement refers to; it does NOT verify that the
    statement is correct or supported by that passage."""

    citation_id: str = Field(description="The source label; the marker [citation_id] remains in the answer.")
    occurrences: int = Field(description="How many markers in the answer cite this source.")
    first_position: int = Field(
        description="Offset of the first marker in `answer`, counted in Unicode characters (code points, as in "
        "Python), not UTF-16 code units as in JavaScript."
    )
    chunk_id: uuid.UUID
    paper_id: uuid.UUID
    paper_title: str | None
    section_heading: str | None
    page_start: int
    page_end: int


class RagCitationWarning(BaseModel):
    code: CitationWarningCode
    marker: str | None = Field(description="The removed marker as the model wrote it (model text: untrusted).")
    label: str | None
    message: str


class RagRetrievalInfo(BaseModel):
    mode: SearchMode
    top_k: int
    embedding_config: str
    hits_retrieved: int


class RagExcludedSource(BaseModel):
    chunk_id: uuid.UUID
    paper_id: uuid.UUID
    retrieval_rank: int
    reason: ExclusionReason
    token_count: int | None
    duplicate_of: str | None = Field(description="Label of the kept copy (duplicates only).")


class RagContextInfo(BaseModel):
    token_budget: int
    tokens_used: int
    token_method: str = Field(description="How tokens were counted: the local tokenizer or a labelled estimate.")
    tokens_estimated: bool
    excluded: list[RagExcludedSource]


class RagGenerationInfo(BaseModel):
    provider: str
    model: str
    finish_reason: str | None
    prompt_version: str | None
    prompt_tokens_estimate: int | None = Field(description="Our count of the prompt (see context.token_method).")
    reported_input_tokens: int | None = Field(description="As reported by the provider (null: not reported).")
    reported_output_tokens: int | None = Field(description="As reported by the provider (null: not reported).")
    latency_ms: int


class RagTiming(BaseModel):
    retrieval_ms: int
    generation_ms: int
    total_ms: int


class RagAskResponse(BaseModel):
    query: str
    status: RagStatus = Field(
        description="answered | insufficient_evidence (the model said the sources are not enough) | "
        "no_relevant_sources (nothing usable was retrieved; the LLM was not called)."
    )
    answer: str = Field(description="Model-generated text (or a fixed message when nothing was found): untrusted.")
    insufficient_evidence: bool
    llm_called: bool
    citations: list[RagCitation]
    sources: list[RagSource]
    uncited_labels: list[str] = Field(description="Labels of sources the answer never cites.")
    citation_warnings: list[RagCitationWarning]
    retrieval: RagRetrievalInfo
    context: RagContextInfo | None = Field(description="Null when retrieval found nothing.")
    generation: RagGenerationInfo | None = Field(description="Null when the LLM was not called.")
    timing: RagTiming
