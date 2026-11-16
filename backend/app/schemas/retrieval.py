"""Day 8: search request and response (POST /api/v1/search)."""

import unicodedata
import uuid
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.schemas.common import InputSchema
from app.services.retrieval_service import SEARCH_QUERY_MAX_LENGTH, SEARCH_TOP_K_MAX

SearchModeLiteral = Literal["vector", "keyword", "hybrid"]


class SearchRequest(InputSchema):
    query: str = Field(min_length=1, max_length=SEARCH_QUERY_MAX_LENGTH, description="Search text (1-1000 characters).")
    mode: SearchModeLiteral = Field(
        default="hybrid",
        description="vector (semantic), keyword (full-text) or hybrid (both, fused by Reciprocal Rank Fusion).",
    )
    workspace_id: uuid.UUID | None = Field(default=None, description="Only this workspace (must be yours).")
    paper_id: uuid.UUID | None = Field(default=None, description="Only this paper (must be yours).")
    top_k: int = Field(default=10, ge=1, le=SEARCH_TOP_K_MAX, description="How many results (1-50).")

    @field_validator("query")
    @classmethod
    def no_control_characters(cls, value: str) -> str:
        # NUL and other control characters cannot be stored or searched; tabs and newlines are fine.
        if any(unicodedata.category(ch) == "Cc" and ch not in "\t\n\r" for ch in value):
            raise ValueError("query must not contain control characters")
        return value


class SearchResult(BaseModel):
    chunk_id: uuid.UUID
    paper_id: uuid.UUID
    workspace_id: uuid.UUID
    paper_title: str | None
    paper_filename: str
    section_heading: str | None
    section_number: str | None
    chunk_index: int
    content_type: Literal["text", "table"] | None
    text: str
    page_start: int
    page_end: int
    score: float = Field(
        description="vector: cosine similarity; keyword: normalised full-text rank; hybrid: RRF score. "
        "Comparable only within one response."
    )
    retrieval_method: SearchModeLiteral
    vector_rank: int | None = Field(description="1-based rank among the vector candidates (null: not found by it).")
    keyword_rank: int | None = Field(description="1-based rank among the keyword candidates (null: not found by it).")
    vector_similarity: float | None
    keyword_score: float | None


class SearchResponse(BaseModel):
    query: str
    mode: SearchModeLiteral
    embedding_config: str
    total_results: int
    results: list[SearchResult]
