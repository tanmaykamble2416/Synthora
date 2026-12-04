"""Background job for one paper (Day 10): extraction or embedding, run by a Celery worker.

PostgreSQL is the ONLY source of truth for a job's state; Redis carries just the job id.

  queued     waiting for a worker (first dispatch, a retry, or the next embedding slice)
  running    held by exactly one execution, identified by lease_id; the lease expires at
             lease_expires_at unless the execution renews it (heartbeat)
  succeeded  terminal
  failed     terminal, error_code says why

One active job per paper, whatever its kind: the partial unique index
uq_processing_jobs_active_paper allows at most one row per paper_id with status queued or
running. An embedding job stays active between its slices (queued), so an extraction job can
never start in between.

Lease fencing: every write made by an execution (heartbeat, release, next slice, finish) carries
its lease_id in the WHERE clause, so an execution whose lease was taken over can change nothing.

Rows are deleted with their paper (composite FK -> papers(id, workspace_id), ON DELETE CASCADE),
which also keeps workspace_id equal to the paper's workspace.
"""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKeyConstraint,
    Index,
    Integer,
    SmallInteger,
    String,
    Uuid,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin

JOB_KINDS = ("extraction", "embedding")
JOB_STATUSES = ("queued", "running", "succeeded", "failed")
ACTIVE_JOB_STATUSES = ("queued", "running")
TERMINAL_JOB_STATUSES = ("succeeded", "failed")
# Fixed vocabulary for error_code (why a job failed) and last_error_code (the most recent
# transient problem of a job that may still succeed). Never free text.
JOB_ERROR_CODES = (
    # dispatch and execution lifecycle
    "dispatch_failed",
    "retries_exhausted",
    "worker_lost",
    "internal_error",
    "database_error",
    "broker_unavailable",
    # extraction
    "extraction_failed",
    "superseded",
    "paper_busy",
    # embedding
    "paper_not_processed",
    "paper_changed",
    "model_unavailable",
    "embedding_run_active",
    "conflict",
)
# Celery task ids are UUID strings; the bound leaves room for any task id format.
LEASE_TASK_ID_MAX_LENGTH = 155
ACTIVE_JOB_INDEX = "uq_processing_jobs_active_paper"


def _quoted(values: tuple[str, ...]) -> str:
    return ", ".join(f"'{v}'" for v in values)


class ProcessingJob(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "processing_jobs"

    paper_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    # Copied from the paper; the composite FK guarantees it equals papers.workspace_id. Owner
    # checks go through workspaces.owner_id, exactly like papers.
    workspace_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    kind: Mapped[str] = mapped_column(String(20), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, server_default="queued")
    error_code: Mapped[str | None] = mapped_column(String(40))
    last_error_code: Mapped[str | None] = mapped_column(String(40))
    # Counts and fixed labels only: never chunk text, vectors, paths or raw error messages.
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONB(none_as_null=True))

    # --- lease: set exactly while running -------------------------------------------------------
    lease_id: Mapped[uuid.UUID | None] = mapped_column(Uuid)
    # The Celery task id of the message whose execution holds the lease (kept across self.retry()).
    lease_task_id: Mapped[str | None] = mapped_column(String(LEASE_TASK_ID_MAX_LENGTH))
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # Consecutive interrupted or failed executions; reset by committed progress.
    retry_count: Mapped[int] = mapped_column(SmallInteger, nullable=False, server_default="0")
    # Embedding: committed slices so far.
    slices_completed: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    # Embedding: papers.processed_at when the job was submitted. A slice runs only while the paper
    # still has this processed_at, so an embedding job never continues into a new extraction.
    paper_processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # --- dispatch state ------------------------------------------------------------------------
    # When the current message was confirmed as published; NULL = publish not (yet) confirmed.
    dispatched_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # When a worker is expected to pick the job up (now, or after a retry countdown).
    next_attempt_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        ForeignKeyConstraint(
            ["paper_id", "workspace_id"],
            ["papers.id", "papers.workspace_id"],
            ondelete="CASCADE",
        ),
        CheckConstraint(f"kind IN ({_quoted(JOB_KINDS)})", name="kind_valid"),
        CheckConstraint(f"status IN ({_quoted(JOB_STATUSES)})", name="status_valid"),
        CheckConstraint(
            f"error_code IS NULL OR error_code IN ({_quoted(JOB_ERROR_CODES)})", name="error_code_valid"
        ),
        CheckConstraint(
            f"last_error_code IS NULL OR last_error_code IN ({_quoted(JOB_ERROR_CODES)})",
            name="last_error_code_valid",
        ),
        # A failed job always says why; no other status carries an error_code.
        CheckConstraint("(status = 'failed') = (error_code IS NOT NULL)", name="error_code_only_when_failed"),
        # The three lease columns are all set while running and all NULL otherwise.
        CheckConstraint(
            "(status = 'running' AND lease_id IS NOT NULL AND lease_task_id IS NOT NULL"
            " AND lease_expires_at IS NOT NULL)"
            " OR (status <> 'running' AND lease_id IS NULL AND lease_task_id IS NULL AND lease_expires_at IS NULL)",
            name="lease_only_when_running",
        ),
        CheckConstraint("lease_task_id IS NULL OR lease_task_id <> ''", name="lease_task_id_not_empty"),
        CheckConstraint("status <> 'running' OR started_at IS NOT NULL", name="running_has_started"),
        CheckConstraint(
            f"(status IN ({_quoted(TERMINAL_JOB_STATUSES)})) = (finished_at IS NOT NULL)",
            name="finished_only_when_terminal",
        ),
        CheckConstraint("retry_count >= 0", name="retry_count_non_negative"),
        CheckConstraint("slices_completed >= 0", name="slices_completed_non_negative"),
        # One active job per paper, across BOTH kinds (cross-kind exclusion).
        Index(
            ACTIVE_JOB_INDEX,
            "paper_id",
            unique=True,
            postgresql_where=text(f"status IN ({_quoted(ACTIVE_JOB_STATUSES)})"),
        ),
        # Recovery scans (queued by next_attempt_at, running by status).
        Index(None, "status", "next_attempt_at"),
        # Listing a paper's jobs; also serves the cascade from papers.
        Index(None, "paper_id", "created_at"),
        Index(None, "workspace_id", "created_at"),
    )

    def __repr__(self) -> str:
        return f"<ProcessingJob id={self.id} kind={self.kind} status={self.status}>"
