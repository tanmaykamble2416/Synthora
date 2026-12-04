"""Day 10, Phase C: the pure rules of the job repository (no database).

classify_claim_miss decides what a delivery does when claim() takes nothing. The invariant under
test: a delivery never silently drops a job that has no live owner.
"""

import uuid

import pytest
from pydantic import ValidationError

from app.models.processing_job import JOB_ERROR_CODES, JOB_KINDS, JOB_STATUSES
from app.repositories.job_repository import (
    CLAIMABLE_RETRY_SECONDS,
    OWN_LEASE_RETRY_MARGIN_SECONDS,
    JobRepository,
    JobState,
    classify_claim_miss,
)
from app.schemas.job import JobCreate, JobErrorCode, JobKind, JobStatus

TASK = "task-a"
MAX = 5


def _state(status: str, *, task: str | None = None, remaining: float | None = None, retries: int = 0) -> JobState:
    return JobState(status=status, lease_task_id=task, lease_remaining_seconds=remaining, retry_count=retries)


def test_missing_job_is_acknowledged() -> None:
    assert classify_claim_miss(None, task_id=TASK, max_retries=MAX).reason == "missing"


@pytest.mark.parametrize("status", ["succeeded", "failed"])
def test_terminal_job_is_a_duplicate_delivery(status: str) -> None:
    miss = classify_claim_miss(_state(status), task_id=TASK, max_retries=MAX)
    assert (miss.reason, miss.retry_in_seconds) == ("terminal", None)


def test_own_live_lease_waits_for_expiry_instead_of_acknowledging() -> None:
    miss = classify_claim_miss(_state("running", task=TASK, remaining=42.0), task_id=TASK, max_retries=MAX)
    assert miss.reason == "own_live_lease"
    assert miss.retry_in_seconds == pytest.approx(42.0 + OWN_LEASE_RETRY_MARGIN_SECONDS)


def test_foreign_live_lease_is_left_to_its_owner() -> None:
    miss = classify_claim_miss(_state("running", task="task-b", remaining=10.0), task_id=TASK, max_retries=MAX)
    assert (miss.reason, miss.retry_in_seconds) == ("foreign_live_lease", None)


@pytest.mark.parametrize("remaining", [0.0, -3.0, None])
def test_expired_lease_below_the_cap_is_claimable_again(remaining: float | None) -> None:
    miss = classify_claim_miss(_state("running", task=TASK, remaining=remaining, retries=3), task_id=TASK, max_retries=MAX)
    assert (miss.reason, miss.retry_in_seconds) == ("claimable", CLAIMABLE_RETRY_SECONDS)


def test_expired_lease_at_the_cap_is_exhausted() -> None:
    miss = classify_claim_miss(_state("running", task="x", remaining=-1.0, retries=4), task_id=TASK, max_retries=MAX)
    assert miss.reason == "exhausted"


def test_queued_job_is_claimable_or_exhausted() -> None:
    assert classify_claim_miss(_state("queued", retries=4), task_id=TASK, max_retries=MAX).reason == "claimable"
    assert classify_claim_miss(_state("queued", retries=5), task_id=TASK, max_retries=MAX).reason == "exhausted"


def test_no_non_terminal_state_is_silently_acknowledged() -> None:
    """Every outcome that acknowledges without action is either missing, terminal, or a LIVE lease
    held by another execution (whose own unacknowledged message is its recovery path)."""
    for status in ("queued", "running"):
        for task in (TASK, "other", None):
            for remaining in (-5.0, 0.0, 5.0, None):
                for retries in range(0, MAX + 1):
                    miss = classify_claim_miss(
                        _state(status, task=task, remaining=remaining, retries=retries), task_id=TASK, max_retries=MAX
                    )
                    if miss.reason == "foreign_live_lease":
                        assert status == "running" and remaining is not None and remaining > 0 and task != TASK
                    else:
                        assert miss.reason in ("own_live_lease", "claimable", "exhausted")
                        if miss.reason != "exhausted":
                            assert miss.retry_in_seconds is not None and miss.retry_in_seconds > 0


# --- argument validation happens before any statement is sent ----------------------------------------

REPO = JobRepository(None)  # type: ignore[arg-type]  # validation fails before the session is used
JOB = uuid.uuid4()


async def test_claim_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError):
        await REPO.claim(JOB, task_id="", lease_seconds=60, max_retries=5)
    with pytest.raises(ValueError):
        await REPO.claim(JOB, task_id="x" * 156, lease_seconds=60, max_retries=5)
    with pytest.raises(ValueError):
        await REPO.claim(JOB, task_id="t", lease_seconds=0, max_retries=5)
    with pytest.raises(ValueError):
        await REPO.claim(JOB, task_id="t", lease_seconds=60, max_retries=0)


async def test_release_and_finish_reject_inconsistent_outcomes() -> None:
    lease = uuid.uuid4()
    with pytest.raises(ValueError):
        await REPO.release_for_retry(JOB, lease, countdown_seconds=1, error_code="not_a_code", max_retries=5)
    with pytest.raises(ValueError):
        await REPO.release_for_retry(JOB, lease, countdown_seconds=-1, error_code="database_error", max_retries=5)
    with pytest.raises(ValueError):
        await REPO.finish(JOB, lease, status="queued")
    with pytest.raises(ValueError):
        await REPO.finish(JOB, lease, status="failed")  # a failed job needs a code
    with pytest.raises(ValueError):
        await REPO.finish(JOB, lease, status="succeeded", error_code="conflict")
    with pytest.raises(ValueError):
        await REPO.finish(JOB, lease, status="failed", error_code="made_up")
    with pytest.raises(ValueError):
        await REPO.heartbeat(JOB, lease, lease_seconds=0)


async def test_submit_and_recover_reject_bad_arguments() -> None:
    from datetime import timedelta

    with pytest.raises(ValueError):
        await REPO.submit(paper_id=JOB, owner_id=JOB, kind="ocr", extraction_stale_after=timedelta(minutes=15))
    with pytest.raises(ValueError):
        await REPO.recover(dispatch_grace=timedelta(), requeue_grace=timedelta(), max_retries=5, limit=0)


# --- schemas mirror the model's vocabularies ----------------------------------------------------------


def test_schema_literals_match_the_model() -> None:
    assert set(JobKind.__args__) == set(JOB_KINDS)
    assert set(JobStatus.__args__) == set(JOB_STATUSES)
    assert set(JobErrorCode.__args__) == set(JOB_ERROR_CODES)


def test_job_create_accepts_only_a_kind() -> None:
    assert JobCreate(kind="embedding").kind == "embedding"
    for body in ({"kind": "ocr"}, {"kind": "extraction", "owner_id": str(uuid.uuid4())},
                 {"kind": "extraction", "paper_id": str(uuid.uuid4())}, {}):
        with pytest.raises(ValidationError):
            JobCreate(**body)
