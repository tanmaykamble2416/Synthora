"""Day 7, Phase E8: embedding API responses (POST and GET /papers/{paper_id}/embeddings).

Two separate responses, because they describe different things:
  * EmbeddingRunResponse (POST): what THIS request's run did (per-run counters, committed batches
    only), plus the two paper-state numbers the run counted at its end;
  * EmbeddingStatusResponse (GET): the paper's state right now (paper-state counters).

Only ids, counts, booleans, fixed labels and fixed messages: never chunk text, vectors, model
paths, raw exception messages or database details.
"""

import uuid
from typing import Literal

from pydantic import BaseModel, Field

PaperStatus = Literal["uploaded", "processing", "processed", "failed"]  # = app.models.paper.PAPER_STATUSES
# HTTP 200 outcomes. 'model_unavailable' and 'database_error' are returned as 503 errors instead.
RunStopReason = Literal["completed", "batch_limit", "paper_changed"]
PaperChangeCode = Literal["paper_missing", "paper_not_processed", "paper_reextracted", "chunks_changed"]


class EmbeddingStopDetail(BaseModel):
    """Why a run stopped with stopped_reason = 'paper_changed'. message is a fixed sentence."""

    stage: Literal["scope"]
    code: PaperChangeCode
    message: str


class EmbeddingRunStats(BaseModel):
    """Per-run counters: this request's run only, counting committed batches only."""

    discovered: int = Field(description="Pending chunks read by this run.")
    embedded: int
    skipped: int = Field(description="Saved as skipped (too long for the model, or empty).")
    failed: int = Field(description="Saved as failed; retried by a later run until the attempt limit.")
    already_embedded: int = Field(description="A valid embedding already existed and was kept.")
    vanished: int = Field(description="Chunks that changed or disappeared before they were saved.")
    batches_processed: int
    duration_ms: int
    stopped_reason: RunStopReason
    stop_detail: EmbeddingStopDetail | None = Field(description="Set only when stopped_reason is 'paper_changed'.")


class EmbeddingStateAfterRun(BaseModel):
    """Paper-state numbers counted when the run ended (null if they could not be counted)."""

    remaining_pending: int | None = Field(description="Chunks a new run would pick up.")
    exhausted: int | None = Field(description="Failed chunks that used all their attempts.")


class EmbeddingRunResponse(BaseModel):
    paper_id: uuid.UUID
    embedding_config: str
    run: EmbeddingRunStats
    paper: EmbeddingStateAfterRun


class EmbeddingStatusResponse(BaseModel):
    """The paper's embedding state now; also a dry run (would_process). Reading it never loads the
    model, takes no lock and writes nothing, so run_in_progress may change right after."""

    paper_id: uuid.UUID
    embedding_config: str
    paper_status: PaperStatus
    total_chunks: int
    embedded: int
    skipped: int
    skipped_too_long: int
    skipped_empty: int
    failed: int
    retryable_failed: int = Field(description="Failed with attempts left: the next run retries them.")
    exhausted: int = Field(description="Failed with no attempts left: never retried automatically.")
    not_attempted: int
    remaining_pending: int = Field(description="not_attempted + retryable_failed.")
    would_process: int = Field(description="What a run started now would read (0 unless the paper is processed).")
    max_attempts: int
    run_in_progress: bool
    model_files_present: bool = Field(description="The model files exist (they are not loaded to check).")
