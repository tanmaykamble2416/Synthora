"""processing jobs (Day 10)

Revision ID: 0006
Revises: 0005
Create Date: 2026-11-19

Written by hand from the model (app/models/processing_job.py), then checked against it:
  * Creates ONE new table, processing_jobs, and its four indexes. No existing table, column,
    constraint, index or row is changed, and nothing is copied or backfilled: jobs exist only
    when a user submits one.
  * PostgreSQL is the only source of truth for background job state (Redis carries a job id).
  * (paper_id, workspace_id) -> papers(id, workspace_id) ON DELETE CASCADE, the same composite key
    paper_chunks uses: a job's workspace always equals its paper's, and deleting a paper (or its
    workspace or owner) deletes its jobs.
  * uq_processing_jobs_active_paper: a PARTIAL UNIQUE index on (paper_id) WHERE status IN
    ('queued', 'running'), so PostgreSQL itself allows at most one active job per paper across
    BOTH kinds (extraction and embedding), also under concurrent submissions.
  * The lease columns (lease_id, lease_task_id, lease_expires_at) are all set exactly while
    status = 'running' and all NULL otherwise; finished_at is set exactly in terminal statuses;
    error_code is set exactly when status = 'failed'. Every CHECK is NULL-safe.
  * downgrade() drops only this table (its indexes go with it). It discards job history by
    design; papers, chunks and embeddings are untouched.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Frozen copies (a migration must not change if application constants change later).
KINDS = ("extraction", "embedding")
STATUSES = ("queued", "running", "succeeded", "failed")
ACTIVE_STATUSES = ("queued", "running")
TERMINAL_STATUSES = ("succeeded", "failed")
ERROR_CODES = (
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
)


def _quoted(values: Sequence[str]) -> str:
    return ", ".join(f"'{v}'" for v in values)


def upgrade() -> None:
    op.create_table(
        "processing_jobs",
        sa.Column("id", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("paper_id", sa.Uuid(), nullable=False),
        sa.Column("workspace_id", sa.Uuid(), nullable=False),
        sa.Column("kind", sa.String(length=20), nullable=False),
        sa.Column("status", sa.String(length=20), server_default="queued", nullable=False),
        sa.Column("error_code", sa.String(length=40), nullable=True),
        sa.Column("last_error_code", sa.String(length=40), nullable=True),
        sa.Column("result", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("lease_id", sa.Uuid(), nullable=True),
        sa.Column("lease_task_id", sa.String(length=155), nullable=True),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("retry_count", sa.SmallInteger(), server_default="0", nullable=False),
        sa.Column("slices_completed", sa.Integer(), server_default="0", nullable=False),
        sa.Column("paper_processed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("dispatched_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("next_attempt_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.CheckConstraint(f"kind IN ({_quoted(KINDS)})", name=op.f("ck_processing_jobs_kind_valid")),
        sa.CheckConstraint(f"status IN ({_quoted(STATUSES)})", name=op.f("ck_processing_jobs_status_valid")),
        sa.CheckConstraint(
            f"error_code IS NULL OR error_code IN ({_quoted(ERROR_CODES)})",
            name=op.f("ck_processing_jobs_error_code_valid"),
        ),
        sa.CheckConstraint(
            f"last_error_code IS NULL OR last_error_code IN ({_quoted(ERROR_CODES)})",
            name=op.f("ck_processing_jobs_last_error_code_valid"),
        ),
        sa.CheckConstraint(
            "(status = 'failed') = (error_code IS NOT NULL)",
            name=op.f("ck_processing_jobs_error_code_only_when_failed"),
        ),
        sa.CheckConstraint(
            "(status = 'running' AND lease_id IS NOT NULL AND lease_task_id IS NOT NULL"
            " AND lease_expires_at IS NOT NULL)"
            " OR (status <> 'running' AND lease_id IS NULL AND lease_task_id IS NULL AND lease_expires_at IS NULL)",
            name=op.f("ck_processing_jobs_lease_only_when_running"),
        ),
        sa.CheckConstraint(
            "lease_task_id IS NULL OR lease_task_id <> ''", name=op.f("ck_processing_jobs_lease_task_id_not_empty")
        ),
        sa.CheckConstraint(
            "status <> 'running' OR started_at IS NOT NULL", name=op.f("ck_processing_jobs_running_has_started")
        ),
        sa.CheckConstraint(
            f"(status IN ({_quoted(TERMINAL_STATUSES)})) = (finished_at IS NOT NULL)",
            name=op.f("ck_processing_jobs_finished_only_when_terminal"),
        ),
        sa.CheckConstraint("retry_count >= 0", name=op.f("ck_processing_jobs_retry_count_non_negative")),
        sa.CheckConstraint("slices_completed >= 0", name=op.f("ck_processing_jobs_slices_completed_non_negative")),
        sa.ForeignKeyConstraint(
            ["paper_id", "workspace_id"],
            ["papers.id", "papers.workspace_id"],
            name=op.f("fk_processing_jobs_paper_id_workspace_id_papers"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_processing_jobs")),
    )
    op.create_index(
        "uq_processing_jobs_active_paper",
        "processing_jobs",
        ["paper_id"],
        unique=True,
        postgresql_where=sa.text(f"status IN ({_quoted(ACTIVE_STATUSES)})"),
    )
    op.create_index(
        op.f("ix_processing_jobs_status_next_attempt_at"), "processing_jobs", ["status", "next_attempt_at"]
    )
    op.create_index(op.f("ix_processing_jobs_paper_id_created_at"), "processing_jobs", ["paper_id", "created_at"])
    op.create_index(
        op.f("ix_processing_jobs_workspace_id_created_at"), "processing_jobs", ["workspace_id", "created_at"]
    )


def downgrade() -> None:
    # Dropping the table drops its indexes and constraints with it; nothing else is touched.
    op.drop_table("processing_jobs")
