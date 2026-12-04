"""Day 10, Phase B: the Celery application's configuration. No Redis, no worker, no tasks.

The one test that "publishes" points the app at a closed port (127.0.0.1:1) to check that an
unreachable broker fails fast; nothing is ever delivered anywhere.
"""

import subprocess
import sys
import time
from pathlib import Path

import pytest
from celery import Celery
from kombu.exceptions import OperationalError

from app.core.config import Settings
from app.worker import celery_app as module
from app.worker.celery_app import (
    EMBEDDING_QUEUE,
    EMBEDDING_TASK,
    EXTRACTION_QUEUE,
    EXTRACTION_TASK,
    celery_config,
    create_celery_app,
)

BACKEND_DIR = Path(__file__).resolve().parents[2]
VALID_SECRET = "a-valid-test-secret-that-is-long-enough-123456"
CLOSED_BROKER = "redis://127.0.0.1:1/0"  # port 1: never a Redis server -> connection refused


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "postgres_user": "u",
        "postgres_password": "p",
        "postgres_db": "d",
        "jwt_secret_key": VALID_SECRET,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


@pytest.fixture
def lazy_app_cache():
    module.get_celery_app.cache_clear()
    yield
    module.get_celery_app.cache_clear()


def test_redis_is_the_broker_only_and_results_are_never_stored() -> None:
    config = celery_config(_settings())
    assert config["broker_url"] == "redis://127.0.0.1:6379/0"
    assert config["result_backend"] is None
    assert config["task_ignore_result"] is True
    assert config["task_store_errors_even_if_ignored"] is False
    assert config["task_track_started"] is False


def test_messages_are_json_only() -> None:
    config = celery_config(_settings())
    assert config["task_serializer"] == "json"
    assert config["accept_content"] == ["json"]  # pickle can never be accepted


def test_at_least_once_delivery_one_message_at_a_time() -> None:
    config = celery_config(_settings())
    assert config["task_acks_late"] is True
    assert config["task_reject_on_worker_lost"] is True
    assert config["worker_prefetch_multiplier"] == 1
    assert config["worker_cancel_long_running_tasks_on_connection_loss"] is True


def test_visibility_timeout_comes_from_settings() -> None:
    options = celery_config(_settings(celery_visibility_timeout_seconds=5000))["broker_transport_options"]
    assert options["visibility_timeout"] == 5000
    assert options["socket_connect_timeout"] <= 5 and options["socket_timeout"] <= 10


def test_publishing_fails_fast() -> None:
    config = celery_config(_settings())
    assert config["task_publish_retry"] is True
    assert config["task_publish_retry_policy"]["max_retries"] <= 3
    assert config["broker_connection_timeout"] <= 5


def test_tasks_are_routed_to_their_own_queues() -> None:
    config = celery_config(_settings())
    assert config["task_routes"] == {
        EXTRACTION_TASK: {"queue": EXTRACTION_QUEUE},
        EMBEDDING_TASK: {"queue": EMBEDDING_QUEUE},
    }
    assert {EXTRACTION_QUEUE, EMBEDDING_QUEUE} == {"extraction", "embedding"}


def test_no_time_limits_and_no_app_logging_takeover() -> None:
    # The Windows solo pool supports no time limits; tasks are kept short by design instead.
    app = create_celery_app(_settings())
    assert app.conf.task_time_limit is None and app.conf.task_soft_time_limit is None
    assert app.conf.worker_hijack_root_logger is False
    assert app.conf.worker_send_task_events is False


def test_create_app_opens_no_connection_and_is_not_global() -> None:
    import celery

    before = celery.current_app
    app = create_celery_app(_settings(celery_broker_url=CLOSED_BROKER))  # would fail if it connected
    assert isinstance(app, Celery)
    assert app.conf.broker_url == CLOSED_BROKER
    assert celery.current_app is before  # set_as_current=False: never the implicit default app


def test_exactly_the_two_job_tasks_are_registered() -> None:
    # Phase B registered none; Phase E adds exactly these two (no periodic or other tasks, no Beat).
    app = create_celery_app(_settings())
    assert sorted(name for name in app.tasks if not name.startswith("celery.")) == sorted([EMBEDDING_TASK, EXTRACTION_TASK])
    assert not app.conf.beat_schedule


def test_unreachable_broker_fails_fast_when_publishing() -> None:
    app = create_celery_app(_settings(celery_broker_url=CLOSED_BROKER))
    started = time.monotonic()
    with pytest.raises(OperationalError):
        app.send_task("synthora.test.never_delivered", args=["00000000-0000-0000-0000-000000000000"])
    assert time.monotonic() - started < 15


def test_importing_the_module_reads_no_settings_and_builds_no_app() -> None:
    # A fresh interpreter: importing must not parse .env, build the app or touch Redis.
    code = (
        "import app.worker.celery_app as m\n"
        "from app.core.config import get_settings\n"
        "assert m.get_celery_app.cache_info().currsize == 0\n"
        "assert get_settings.cache_info().currsize == 0\n"
        "print('ok')\n"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=BACKEND_DIR, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip() == "ok"


def test_worker_cli_names_resolve_to_the_lazy_app(unit_env: None, lazy_app_cache: None) -> None:
    from celery.app.utils import find_app

    app = find_app("app.worker.celery_app")  # Celery's own lookup: the "celery" attribute
    assert app is module.celery_app is find_app("app.worker.celery_app:celery_app")
    assert app.conf.task_acks_late is True
    with pytest.raises(AttributeError):
        module.not_an_attribute  # noqa: B018
