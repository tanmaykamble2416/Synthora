"""Day 10, Phase D: how every service outcome becomes a job decision (pure; no database).

Retry rules under test: transient database errors are retried with backoff, live claims/locks are
deferred, deterministic outcomes are terminal, and nothing is retried forever (the repository caps
retries; these functions never return an unbounded wait).
"""

import random
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.exc import DBAPIError, IntegrityError, InterfaceError, OperationalError

from app.core.config import Settings
from app.core.exceptions import ConflictError, DatabaseUnavailableError, NotFoundError
from app.models.processing_job import JOB_ERROR_CODES
from app.schemas.extraction import ExtractionSummary
from app.services.embedding_service import EmbeddingRunResult
from app.services.extraction_service import ALREADY_PROCESSING, SUPERSEDED
from app.services.job_runner import (
    BACKOFF_BASE_SECONDS,
    BACKOFF_MAX_SECONDS,
    EMBEDDING_LOCK_RETRY_SECONDS,
    Finish,
    NextSlice,
    Release,
    Skip,
    backoff_seconds,
    embedding_progress,
    is_transient_error,
    map_embedding_error,
    map_embedding_result,
    map_extraction_error,
    map_extraction_summary,
    paper_busy_countdown,
)
from app.services.job_service import is_stalled

SETTINGS = Settings(_env_file=None, postgres_user="u", postgres_password="p", postgres_db="d",
                    jwt_secret_key="a-valid-test-secret-that-is-long-enough-123456")
PAPER = uuid.uuid4()


def _summary(status: str = "processed", failure_code: str | None = None) -> ExtractionSummary:
    return ExtractionSummary(
        paper_id=PAPER, status=status, paper_status="processed" if status == "processed" else "failed",
        failure_code=failure_code, retained_previous_extraction=False, page_count=3, text_pages=3, low_text_pages=0,
        empty_pages=0, needs_ocr_pages=0, total_characters=100, total_words=20,
        structure_source="page_fallback" if status == "processed" else None,
        grobid_outcome="disabled" if status == "processed" else None,
        section_count=1, chunk_count=2, reference_count=0, metadata_fields_filled=[], processed_at=None,
    )


def _run(stopped: str, *, remaining: int | None = 5, embedded: int = 16) -> EmbeddingRunResult:
    return EmbeddingRunResult(
        paper_id=PAPER, embedding_config="cfg", discovered=embedded, embedded=embedded, skipped=0, failed=0,
        already_embedded=0, vanished=0, batches_processed=1 if embedded else 0, stopped_reason=stopped,
        remaining_pending=remaining, exhausted=0,
    )


def _operational() -> OperationalError:
    return OperationalError("SELECT 1", {}, ConnectionRefusedError("refused"))


# --- transient errors and backoff ------------------------------------------------------------------------


@pytest.mark.parametrize("exc", [
    _operational(), InterfaceError("x", {}, Exception()), DatabaseUnavailableError("db down"),
    ConnectionResetError(), TimeoutError(), OSError("network"),
    DBAPIError("x", {}, Exception(), connection_invalidated=True),
])
def test_transient_errors(exc: BaseException) -> None:
    assert is_transient_error(exc)


@pytest.mark.parametrize("exc", [
    IntegrityError("x", {}, Exception()), DBAPIError("x", {}, Exception()), ValueError("bug"),
    ConflictError("c"), NotFoundError("n"), RuntimeError("boom"),
])
def test_non_transient_errors(exc: BaseException) -> None:
    assert not is_transient_error(exc)


def test_backoff_grows_exponentially_with_bounded_jitter() -> None:
    rng = random.Random(7)
    for attempt, base in [(0, 30), (1, 60), (2, 120), (3, 240), (4, 480), (5, 600), (20, 600)]:
        value = backoff_seconds(attempt, rng)
        assert base <= value <= base * 1.1 + 1e-9
    assert BACKOFF_BASE_SECONDS == 30 and BACKOFF_MAX_SECONDS == 600


# --- extraction -------------------------------------------------------------------------------------------


def test_extraction_success_and_handled_failure_are_terminal() -> None:
    assert map_extraction_summary(_summary()) == Finish("succeeded", result=_summary().model_dump(mode="json"))
    failed = map_extraction_summary(_summary("failed", "pdf_corrupted"))
    assert (failed.status, failed.error_code, failed.result["failure_code"]) == ("failed", "extraction_failed", "pdf_corrupted")


def test_a_live_extraction_claim_defers_past_the_stale_window() -> None:
    decision = map_extraction_error(ConflictError(ALREADY_PROCESSING), settings=SETTINGS, attempt=0)
    assert decision == Release(paper_busy_countdown(SETTINGS), "paper_busy")
    assert paper_busy_countdown(SETTINGS) == (SETTINGS.extraction_stale_minutes + 1) * 60
    # The deferral fits inside the broker's visibility timeout (validated by the settings).
    assert paper_busy_countdown(SETTINGS) < SETTINGS.celery_visibility_timeout_seconds


def test_a_superseded_attempt_is_terminal() -> None:
    assert map_extraction_error(ConflictError(SUPERSEDED), settings=SETTINGS, attempt=0) == Finish("failed", "superseded")


@pytest.mark.parametrize(("processing", "expected"), [(True, "paper_busy"), (False, "superseded"), (None, "superseded")])
def test_an_unknown_conflict_is_decided_from_the_paper(processing: bool | None, expected: str) -> None:
    decision = map_extraction_error(ConflictError("other"), settings=SETTINGS, attempt=0, paper_processing=processing)
    assert getattr(decision, "error_code") == expected


def test_extraction_transient_missing_and_unexpected_errors() -> None:
    decision = map_extraction_error(_operational(), settings=SETTINGS, attempt=1, rng=random.Random(1))
    assert isinstance(decision, Release) and decision.error_code == "database_error" and 60 <= decision.countdown_seconds <= 66
    assert map_extraction_error(NotFoundError("gone"), settings=SETTINGS, attempt=0) == Skip("paper_missing")
    assert map_extraction_error(RuntimeError("bug"), settings=SETTINGS, attempt=0) == Finish("failed", "internal_error")


# --- embedding --------------------------------------------------------------------------------------------


def test_embedding_completed_and_last_slice_succeed() -> None:
    assert map_embedding_result(_run("completed", remaining=0), previous=None, attempt=0).status == "succeeded"
    assert map_embedding_result(_run("batch_limit", remaining=0), previous=None, attempt=0).status == "succeeded"


def test_embedding_batch_limit_with_work_left_continues() -> None:
    decision = map_embedding_result(_run("batch_limit", remaining=7), previous=None, attempt=0)
    assert isinstance(decision, NextSlice) and decision.result["remaining_pending"] == 7


@pytest.mark.parametrize(("stopped", "code"), [("paper_changed", "paper_changed"), ("model_unavailable", "model_unavailable")])
def test_embedding_terminal_stops(stopped: str, code: str) -> None:
    decision = map_embedding_result(_run(stopped, embedded=0), previous={"embedded": 32}, attempt=0)
    assert (decision.status, decision.error_code, decision.result["embedded"]) == ("failed", code, 32)


def test_embedding_database_error_is_retried() -> None:
    decision = map_embedding_result(_run("database_error", embedded=0), previous=None, attempt=0, rng=random.Random(2))
    assert isinstance(decision, Release) and decision.error_code == "database_error"


def test_embedding_progress_is_summed_across_slices() -> None:
    progress = embedding_progress({"embedded": 16, "batches_processed": 1, "discovered": 16}, _run("batch_limit", embedded=16))
    assert (progress["embedded"], progress["batches_processed"], progress["discovered"]) == (32, 2, 32)
    assert progress["stopped_reason"] == "batch_limit" and progress["remaining_pending"] == 5


@pytest.mark.parametrize(("processed", "expected"), [
    (False, Finish("failed", "paper_not_processed")),
    (True, Release(EMBEDDING_LOCK_RETRY_SECONDS, "embedding_run_active")),
    (None, Release(EMBEDDING_LOCK_RETRY_SECONDS, "embedding_run_active")),
])
def test_embedding_conflicts(processed: bool | None, expected: object) -> None:
    assert map_embedding_error(ConflictError("x"), paper_processed=processed, attempt=0) == expected


def test_embedding_missing_transient_and_unexpected_errors() -> None:
    assert map_embedding_error(NotFoundError("gone"), paper_processed=None, attempt=0) == Skip("paper_missing")
    assert map_embedding_error(_operational(), paper_processed=None, attempt=0).error_code == "database_error"
    assert map_embedding_error(KeyError("bug"), paper_processed=True, attempt=0) == Finish("failed", "internal_error")


def test_every_decision_code_is_in_the_schema_vocabulary() -> None:
    codes = {"paper_busy", "superseded", "database_error", "internal_error", "extraction_failed", "paper_changed",
             "model_unavailable", "paper_not_processed", "embedding_run_active"}
    assert codes <= set(JOB_ERROR_CODES)


# --- stalled flag ------------------------------------------------------------------------------------------


class _Job:
    def __init__(self, status: str, dispatched_at: datetime | None, next_attempt_at: datetime) -> None:
        self.status, self.dispatched_at, self.next_attempt_at = status, dispatched_at, next_attempt_at


def test_stalled_flag() -> None:
    now = datetime(2026, 11, 19, 12, 0, tzinfo=UTC)
    grace = timedelta(seconds=SETTINGS.job_dispatch_grace_seconds)
    requeue = timedelta(minutes=SETTINGS.job_requeue_grace_minutes)
    assert is_stalled(_Job("queued", None, now - grace - timedelta(seconds=1)), now, SETTINGS)
    assert not is_stalled(_Job("queued", None, now - grace + timedelta(seconds=1)), now, SETTINGS)
    assert is_stalled(_Job("queued", now, now - requeue - timedelta(seconds=1)), now, SETTINGS)
    assert not is_stalled(_Job("queued", now, now - requeue + timedelta(seconds=1)), now, SETTINGS)
    for status in ("running", "succeeded", "failed"):
        assert not is_stalled(_Job(status, None, now - timedelta(days=1)), now, SETTINGS)
