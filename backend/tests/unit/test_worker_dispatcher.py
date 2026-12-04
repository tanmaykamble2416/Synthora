"""Day 10, Phase E: CeleryJobDispatcher. Nothing is published: a recording stand-in replaces the Celery
app, and the one real-app test points at a closed port (127.0.0.1:1) to prove failures are mapped.
"""

import time
import uuid

import pytest
from kombu.exceptions import OperationalError as KombuOperationalError
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import ResponseError

from app.core.config import Settings
from app.services.job_dispatch import DispatchError
from app.worker.celery_app import (
    EMBEDDING_QUEUE,
    EMBEDDING_TASK,
    EXTRACTION_QUEUE,
    EXTRACTION_TASK,
    create_celery_app,
)
from app.worker.dispatcher import CeleryJobDispatcher

SECRET = "a-valid-test-secret-that-is-long-enough-123456"


class RecordingApp:
    def __init__(self, error: Exception | None = None) -> None:
        self.calls: list[dict] = []
        self.error = error

    def send_task(self, name, args=None, kwargs=None, **options):
        self.calls.append({"name": name, "args": args, "kwargs": kwargs, **options})
        if self.error is not None:
            raise self.error


@pytest.mark.parametrize(("kind", "task", "queue"), [
    ("extraction", EXTRACTION_TASK, EXTRACTION_QUEUE), ("embedding", EMBEDDING_TASK, EMBEDDING_QUEUE),
])
def test_a_message_carries_only_the_job_id_on_the_kinds_queue(kind: str, task: str, queue: str) -> None:
    app = RecordingApp()
    job_id = uuid.uuid4()
    CeleryJobDispatcher(app).dispatch(kind, job_id)
    (call,) = app.calls
    assert (call["name"], call["args"], call["kwargs"], call["queue"]) == (task, [str(job_id)], None, queue)
    assert set(call) == {"name", "args", "kwargs", "queue", "task_id"}  # nothing else travels
    uuid.UUID(call["task_id"])


def test_every_publish_gets_a_new_task_id() -> None:
    app = RecordingApp()
    dispatcher, job_id = CeleryJobDispatcher(app), uuid.uuid4()
    for _ in range(3):
        dispatcher.dispatch("embedding", job_id)
    assert len({c["task_id"] for c in app.calls}) == 3


@pytest.mark.parametrize("error", [
    KombuOperationalError("Error 10061 connecting to redis://:secret@127.0.0.1:6379/0"),
    RedisConnectionError("refused"), ResponseError("OOM command not allowed when used memory > 'maxmemory'"),
    ConnectionRefusedError(), TimeoutError(), OSError("network unreachable"),
])
def test_broker_failures_become_a_fixed_dispatch_error(error: Exception) -> None:
    with pytest.raises(DispatchError) as exc_info:
        CeleryJobDispatcher(RecordingApp(error)).dispatch("extraction", uuid.uuid4())
    assert str(exc_info.value) == "message broker unavailable"  # no URL, no driver text
    assert exc_info.value.__cause__ is None and exc_info.value.__suppress_context__


def test_invalid_arguments_are_rejected_before_publishing() -> None:
    app = RecordingApp()
    with pytest.raises(ValueError):
        CeleryJobDispatcher(app).dispatch("ocr", uuid.uuid4())
    with pytest.raises(ValueError):
        CeleryJobDispatcher(app).dispatch("extraction", "not-a-uuid")  # type: ignore[arg-type]
    assert app.calls == []


def test_an_unreachable_broker_fails_fast_through_the_real_app() -> None:
    settings = Settings(_env_file=None, postgres_user="u", postgres_password="p", postgres_db="d",
                        jwt_secret_key=SECRET, celery_broker_url="redis://127.0.0.1:1/0")
    started = time.monotonic()
    with pytest.raises(DispatchError):
        CeleryJobDispatcher(create_celery_app(settings)).dispatch("embedding", uuid.uuid4())
    assert time.monotonic() - started < 15
