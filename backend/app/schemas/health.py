from typing import Literal

from pydantic import BaseModel


class LivenessResponse(BaseModel):
    status: Literal["ok"]
    app_name: str
    version: str
    environment: str


class DatabaseHealthResponse(BaseModel):
    status: Literal["ok"]
    database: str
    server_version: str
    pgvector_version: str
    latency_ms: float


class EmbeddingHealthResponse(BaseModel):
    """Does not load the model (loading takes seconds); it reports whether the pinned model files
    are present and whether this process has already loaded them. The folder path is not included."""

    status: Literal["ok"]
    model: str
    revision: str
    dimension: int
    max_input_tokens: int
    pooling: str
    embedding_config: str
    loaded: bool


class GrobidHealthResponse(BaseModel):
    """status "disabled": GROBID_ENABLED=false (extraction uses the page fallback).
    The GROBID URL is deliberately not included."""

    status: Literal["ok", "disabled"]
    latency_ms: float | None
