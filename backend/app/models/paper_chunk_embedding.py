"""Vector embedding of one paper chunk for one embedding configuration (Day 7).

One row per (chunk, embedding_config). The row also records chunks that were NOT embedded,
so the status report can say why:

  embedded  the vector is stored (embedding NOT NULL, reason NULL)
  skipped   deliberately not embedded: 'too_long' (more tokens than the model accepts; the
            text is never truncated) or 'empty' (no text to embed; input_token_count = 0)
  failed    the model or its output failed ('model_error', 'invalid_output'); retried on the
            next run

Rows are deleted with their chunk (ON DELETE CASCADE), so a re-extraction, which replaces a
paper's chunks, can never leave stale vectors behind. The chunk itself is never modified.
"""

import uuid

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import CHAR, CheckConstraint, ForeignKey, Integer, SmallInteger, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin

# Fixed by the column type vector(384). A model with another dimension needs a new migration.
EMBEDDING_DIMENSION = 384

EMBEDDING_STATUSES = ("embedded", "skipped", "failed")
SKIP_REASONS = ("too_long", "empty")
FAILURE_REASONS = ("model_error", "invalid_output")


def _quoted(values: tuple[str, ...]) -> str:
    return ", ".join(f"'{v}'" for v in values)


class PaperChunkEmbedding(TimestampMixin, Base):
    __tablename__ = "paper_chunk_embeddings"

    chunk_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("paper_chunks.id", ondelete="CASCADE"), primary_key=True
    )
    # Model + revision + how the input text was built, e.g. "bge-small-en-v1.5@5c38ec7:text-v1".
    embedding_config: Mapped[str] = mapped_column(String(100), primary_key=True)
    status: Mapped[str] = mapped_column(String(10), nullable=False)
    reason: Mapped[str | None] = mapped_column(String(30))
    embedding: Mapped[list[float] | None] = mapped_column(VECTOR(EMBEDDING_DIMENSION))
    # Tokens the model would receive, including special tokens ([CLS], [SEP]); 0 for 'empty'.
    input_token_count: Mapped[int | None] = mapped_column(Integer)
    # sha256 (lowercase hex) of the exact UTF-8 text that was embedded.
    input_sha256: Mapped[str] = mapped_column(CHAR(64), nullable=False)
    attempts: Mapped[int] = mapped_column(SmallInteger, nullable=False, server_default="1")

    __table_args__ = (
        CheckConstraint(f"status IN ({_quoted(EMBEDDING_STATUSES)})", name="status_valid"),
        # NULL-safe on purpose: a CHECK passes when it evaluates to NULL, so every comparison
        # with a nullable column is guarded by an explicit IS NOT NULL.
        CheckConstraint(
            "(status = 'embedded' AND reason IS NULL)"
            f" OR (status = 'skipped' AND reason IS NOT NULL AND reason IN ({_quoted(SKIP_REASONS)}))"
            f" OR (status = 'failed' AND reason IS NOT NULL AND reason IN ({_quoted(FAILURE_REASONS)}))",
            name="reason_matches_status",
        ),
        CheckConstraint("(status = 'embedded') = (embedding IS NOT NULL)", name="vector_only_when_embedded"),
        CheckConstraint("input_token_count IS NULL OR input_token_count >= 0", name="input_token_count_non_negative"),
        CheckConstraint(
            "status <> 'embedded' OR (input_token_count IS NOT NULL AND input_token_count > 0)",
            name="embedded_has_token_count",
        ),
        CheckConstraint(
            "reason IS DISTINCT FROM 'too_long' OR (input_token_count IS NOT NULL AND input_token_count > 0)",
            name="too_long_has_token_count",
        ),
        CheckConstraint(
            "reason IS DISTINCT FROM 'empty' OR (input_token_count IS NOT NULL AND input_token_count = 0)",
            name="empty_has_zero_tokens",
        ),
        CheckConstraint("input_sha256 ~ '^[0-9a-f]{64}$'", name="input_sha256_hex"),
        CheckConstraint("embedding_config <> ''", name="embedding_config_not_empty"),
        CheckConstraint("attempts >= 1", name="attempts_positive"),
    )

    def __repr__(self) -> str:
        return f"<PaperChunkEmbedding chunk_id={self.chunk_id} config={self.embedding_config} status={self.status}>"
