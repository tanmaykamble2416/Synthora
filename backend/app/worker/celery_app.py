"""The Celery application (Day 10): configuration (Phase B) and the two job tasks (Phase E,
app/worker/tasks.py, registered by create_celery_app).

Run the worker on the Windows host with the SOLO pool (one task at a time):

    celery -A app.worker.celery_app worker --pool=solo -Q extraction,embedding --loglevel=INFO

Design (see the Day 10 architecture report):
  * Redis is the BROKER ONLY. There is no result backend and results are ignored: PostgreSQL
    (processing_jobs) is the single source of truth for job state. Nothing here stores state.
  * Task messages are JSON and will carry ONLY a job id. Owner, paper and paths are read from
    PostgreSQL by the task, never from the message.
  * At-least-once delivery: a message is acknowledged after the task returns (acks_late), and a
    task whose worker dies is re-delivered (reject_on_worker_lost). Duplicate deliveries are made
    harmless by the job lease in PostgreSQL, not by Celery.
  * One message at a time per worker process (prefetch multiplier 1).
  * Publishing fails fast (short connect/socket timeouts, two quick publish retries), so the API
    can answer 503 instead of hanging while Redis is down.
  * Windows development runs the worker with the SOLO pool, which supports neither time limits nor
    worker_max_tasks_per_child; tasks are kept short by design instead (one embedding batch per
    slice). Neither time limit is configured here.

Importing this module never connects to Redis and never reads .env: the app is built on first
access of `celery_app` (worker: `celery -A app.worker.celery_app worker ...`), or explicitly with
create_celery_app(settings) (tests).
"""

import logging
from functools import lru_cache
from typing import Any

from celery import Celery
from celery.signals import setup_logging

from app.core.config import Settings, get_settings
from app.core.logging import configure_logging

APP_NAME = "synthora"

EXTRACTION_QUEUE = "extraction"
EMBEDDING_QUEUE = "embedding"
QUEUES = (EXTRACTION_QUEUE, EMBEDDING_QUEUE)

# Task names are fixed strings (not derived from module paths), so moving code never orphans
# messages already in the queue. The tasks themselves are added in Phase E.
EXTRACTION_TASK = "synthora.jobs.run_extraction_job"
EMBEDDING_TASK = "synthora.jobs.run_embedding_job"
TASK_ROUTES = {
    EXTRACTION_TASK: {"queue": EXTRACTION_QUEUE},
    EMBEDDING_TASK: {"queue": EMBEDDING_QUEUE},
}

# Fail-fast publishing: seconds to connect / wait on a Redis socket, and quick publish retries.
BROKER_CONNECT_TIMEOUT_SECONDS = 3
BROKER_SOCKET_TIMEOUT_SECONDS = 5
PUBLISH_RETRY_POLICY = {"max_retries": 2, "interval_start": 0, "interval_step": 0.5, "interval_max": 1}

logger = logging.getLogger(__name__)


def celery_config(settings: Settings) -> dict[str, Any]:
    """The complete Celery configuration, as plain data (asserted by the unit tests)."""
    return {
        "broker_url": settings.celery_broker_url.get_secret_value(),
        # --- no result backend: PostgreSQL is the only job state ---
        "result_backend": None,
        "task_ignore_result": True,
        "task_store_errors_even_if_ignored": False,
        "task_track_started": False,
        # --- serialization: JSON only (never pickle) ---
        "task_serializer": "json",
        "accept_content": ["json"],
        "result_serializer": "json",
        # --- delivery guarantees ---
        "task_acks_late": True,
        "task_reject_on_worker_lost": True,
        "task_acks_on_failure_or_timeout": True,
        "worker_prefetch_multiplier": 1,
        # On a lost broker connection, cancel running acks_late tasks so they are re-delivered
        # (the job lease makes the re-delivery safe) instead of finishing unacknowledged.
        "worker_cancel_long_running_tasks_on_connection_loss": True,
        # --- broker connection ---
        "broker_connection_retry_on_startup": True,
        "broker_connection_timeout": BROKER_CONNECT_TIMEOUT_SECONDS,
        "broker_transport_options": {
            "visibility_timeout": settings.celery_visibility_timeout_seconds,
            "socket_connect_timeout": BROKER_CONNECT_TIMEOUT_SECONDS,
            "socket_timeout": BROKER_SOCKET_TIMEOUT_SECONDS,
            "retry_on_timeout": False,
        },
        "task_publish_retry": True,
        "task_publish_retry_policy": dict(PUBLISH_RETRY_POLICY),
        # --- queues and routing ---
        "task_default_queue": EXTRACTION_QUEUE,
        "task_routes": dict(TASK_ROUTES),
        "task_create_missing_queues": True,
        # --- events and logging: the app's own logging configuration is used ---
        "worker_send_task_events": False,
        "task_send_sent_event": False,
        "worker_hijack_root_logger": False,
        "worker_redirect_stdouts": False,
        # --- time ---
        "enable_utc": True,
        "timezone": "UTC",
    }


def create_celery_app(settings: Settings) -> Celery:
    """Build a configured Celery app with its two tasks registered (Phase E). Opens no connection
    (Celery connects lazily, on the first publish or when a worker starts)."""
    from app.worker.tasks import register_tasks  # here, not at import: tasks import the runtime

    app = Celery(APP_NAME, set_as_current=False)
    app.conf.update(celery_config(settings))
    register_tasks(app)
    return app


@lru_cache
def get_celery_app() -> Celery:
    """The process-wide app, built from the cached settings on first use."""
    settings = get_settings()
    app = create_celery_app(settings)
    logger.debug("Celery app configured for broker %s", settings.celery_broker_url_redacted)
    return app


def __getattr__(name: str) -> Any:
    # PEP 562: the app is built lazily on first attribute access, so a plain
    # `import app.worker.celery_app` reads no settings and opens no connection.
    # `celery -A app.worker.celery_app` looks up the name "celery" (Celery's own convention);
    # `-A app.worker.celery_app:celery_app` and Python code use "celery_app".
    if name in ("celery_app", "celery"):
        return get_celery_app()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@setup_logging.connect
def _configure_worker_logging(**_: Any) -> None:
    """Worker processes log with the same format and levels as the API (never chunk text)."""
    configure_logging(get_settings().log_level)
