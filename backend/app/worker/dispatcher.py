"""The Celery implementation of JobDispatcher (Day 10, Phase E).

Publishes ONE message per call, by task NAME (send_task), so publishing never needs the task code:

  * the message's only argument is the job id (a UUID string); owner, paper, paths and
    everything else are read from PostgreSQL by the task;
  * the queue follows the job kind (extraction | embedding);
  * every publish gets a NEW Celery task id. Retries of that message keep it (self.retry), which is
    how the job lease recognises "my own earlier attempt" (see JobRepository.claim / classify_claim_miss).

Any broker failure (connection refused, timeout, Redis out of memory under noeviction, ...) becomes
DispatchError with a fixed message: the broker URL and driver text are never propagated or logged.
Publishing blocks (bounded by the fail-fast connect/socket timeouts and publish retry policy in
celery_app); the service layer calls dispatch() from a worker thread.
"""

import logging
import uuid

from celery import Celery
from kombu.exceptions import KombuError
from redis.exceptions import RedisError

from app.services.job_dispatch import DispatchError
from app.worker.celery_app import EMBEDDING_QUEUE, EMBEDDING_TASK, EXTRACTION_QUEUE, EXTRACTION_TASK

logger = logging.getLogger(__name__)

TASK_FOR_KIND = {
    "extraction": (EXTRACTION_TASK, EXTRACTION_QUEUE),
    "embedding": (EMBEDDING_TASK, EMBEDDING_QUEUE),
}
_BROKER_ERRORS = (KombuError, RedisError, OSError, TimeoutError)


class CeleryJobDispatcher:
    def __init__(self, app: Celery) -> None:
        self._app = app

    def dispatch(self, kind: str, job_id: uuid.UUID) -> None:
        if kind not in TASK_FOR_KIND:
            raise ValueError(f"unknown job kind: {kind!r}")
        if not isinstance(job_id, uuid.UUID):
            raise ValueError("job_id must be a UUID")
        task_name, queue = TASK_FOR_KIND[kind]
        task_id = str(uuid.uuid4())
        try:
            self._app.send_task(task_name, args=[str(job_id)], queue=queue, task_id=task_id)
        except _BROKER_ERRORS as exc:
            logger.warning("Publishing %s job %s failed (%s)", kind, job_id, type(exc).__name__)
            raise DispatchError("message broker unavailable") from None
        logger.info("Published %s job %s (task %s)", kind, job_id, task_id)
