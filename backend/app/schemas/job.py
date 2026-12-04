"""Day 10: background job request/response schemas (used by the job endpoints in Phase F).

Only ids, fixed labels, counts and timestamps: never lease ids, task ids, broker details, chunk
text, paths or raw error messages. The lease is an internal detail and is not exposed.
"""

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.schemas.common import InputSchema

JobKind = Literal["extraction", "embedding"]  # = app.models.processing_job.JOB_KINDS
JobStatus = Literal["queued", "running", "succeeded", "failed"]  # = JOB_STATUSES
JobErrorCode = Literal[  # = JOB_ERROR_CODES
    "dispatch_failed",
    "retries_exhausted",
    "worker_lost",
    "internal_error",
    "database_error",
    "broker_unavailable",
    "extraction_failed",
    "superseded",
    "paper_busy",
    "paper_not_processed",
    "paper_changed",
    "model_unavailable",
    "embedding_run_active",
    "conflict",
]


class JobCreate(InputSchema):
    """Body of POST /papers/{paper_id}/jobs. Unknown fields (owner_id, paper_id, ...) are rejected."""

    kind: JobKind


class JobRead(BaseModel):
    id: uuid.UUID
    paper_id: uuid.UUID
    kind: JobKind
    status: JobStatus
    error_code: JobErrorCode | None = Field(description="Why the job failed; set only when status is 'failed'.")
    result: dict[str, Any] | None = Field(description="Counts and fixed labels only.")
    retry_count: int
    slices_completed: int
    dispatched: bool = Field(description="The current message was confirmed as handed to the broker.")
    stalled: bool = Field(description="Queued but not picked up in time; submitting the same kind again re-dispatches it.")
    next_attempt_at: datetime
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
