"""The two Celery tasks (Day 10, Phase E): one extraction delivery, one embedding slice.

Each task is a thin shell around JobRunner (app/services/job_runner.py, via runtime.run_job):

  message   ONE argument, the job id. Anything else (owner, paper, kind of work) is read from
            PostgreSQL; a malformed id is acknowledged and dropped (no job can be affected).
  disabled  JOBS_ENABLED=false: acknowledged WITHOUT touching the job (it stays queued; once jobs
            are enabled again, worker-startup recovery or the CLI re-dispatches it).
  outcome   done / continued / ack -> return (the message is acknowledged; no result is stored)
            retry                  -> self.retry(countdown=...): the SAME task id, so the job lease
                                      recognises this message's earlier attempt
            Celery retries exhausted -> acknowledged; the job's persisted state (queued with a planned
                                      attempt, or running with an expiring lease) is found by recovery.

Delivery guarantees come from celery_app (acks_late, reject_on_worker_lost, prefetch 1) and the job
lease; no time limits (unsupported by the Windows solo pool): tasks stay short instead (one
extraction, or ONE embedding batch per slice; the next slice is a new message).
"""

import logging
import uuid
from typing import Any

from celery import Celery, Task
from celery.exceptions import MaxRetriesExceededError

from app.core.config import get_settings
from app.worker import runtime
from app.worker.celery_app import EMBEDDING_TASK, EXTRACTION_TASK

logger = logging.getLogger(__name__)

# Celery-level retries of ONE message (lease waits, claim failures, released retries). The job itself is
# capped separately by JOB_MAX_RETRIES in PostgreSQL.
MAX_TASK_RETRIES = 20
TASK_OPTIONS: dict[str, Any] = {
    "bind": True,
    "acks_late": True,
    "reject_on_worker_lost": True,
    "ignore_result": True,
    "max_retries": MAX_TASK_RETRIES,
    "autoretry_for": (),  # retries are decided by JobRunner only
}


def execute_delivery(task: Task, kind: str, raw_job_id: Any) -> dict[str, Any]:
    """Run one delivery. Returns a small summary (ignored by Celery; used by tests and logs)."""
    try:
        job_id = uuid.UUID(str(raw_job_id))
    except (ValueError, TypeError, AttributeError):
        logger.error("Dropping a %s message with a malformed job id", kind)
        return {"action": "ack", "reason": "invalid_job_id"}
    if not get_settings().jobs_enabled:
        logger.warning("Job %s not run: JOBS_ENABLED=false (it stays queued)", job_id)
        return {"action": "ack", "reason": "jobs_disabled"}

    task_id = task.request.id
    attempt = int(task.request.retries or 0)
    outcome = runtime.run_job(job_id, task_id=task_id, attempt=attempt)
    if outcome.action == "retry":
        try:
            raise task.retry(countdown=outcome.countdown_seconds, max_retries=MAX_TASK_RETRIES)
        except MaxRetriesExceededError:
            logger.warning("Job %s: Celery retries of message %s exhausted (%s); recovery will find the job",
                           job_id, task_id, outcome.reason)
            return {"action": "ack", "reason": "task_retries_exhausted"}
    return {"action": outcome.action, "reason": outcome.reason, "job_status": outcome.job_status,
            "error_code": outcome.error_code}


def register_tasks(app: Celery) -> dict[str, Task]:
    """Register the two tasks on `app` under their fixed names. Opens no connection."""

    @app.task(name=EXTRACTION_TASK, **TASK_OPTIONS)
    def run_extraction_job(self: Task, job_id: str) -> dict[str, Any]:
        return execute_delivery(self, "extraction", job_id)

    @app.task(name=EMBEDDING_TASK, **TASK_OPTIONS)
    def run_embedding_job(self: Task, job_id: str) -> dict[str, Any]:
        return execute_delivery(self, "embedding", job_id)

    return {EXTRACTION_TASK: run_extraction_job, EMBEDDING_TASK: run_embedding_job}
