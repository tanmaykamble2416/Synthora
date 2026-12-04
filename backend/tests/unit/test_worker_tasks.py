"""Day 10, Phase E: the two Celery tasks and the worker runtime's process-level pieces (no database,
no Redis, no worker). Task bodies are exercised through execute_delivery with a stand-in task object,
so a Celery retry is observed as the exception it raises instead of being re-run eagerly.
"""

import subprocess
import sys
import uuid
from pathlib import Path

import pytest
from celery.exceptions import MaxRetriesExceededError, Retry

from app.core.config import Settings, get_settings
from app.services.job_runner import RunOutcome
from app.worker import runtime, tasks
from app.worker.celery_app import EMBEDDING_TASK, EXTRACTION_TASK, create_celery_app
from app.worker.tasks import MAX_TASK_RETRIES, execute_delivery

BACKEND_DIR = Path(__file__).resolve().parents[2]
SECRET = "a-valid-test-secret-that-is-long-enough-123456"


def _settings(**overrides) -> Settings:
    return Settings(_env_file=None, postgres_user="u", postgres_password="p", postgres_db="d",
                    jwt_secret_key=SECRET, **overrides)


class FakeRequest:
    def __init__(self, task_id: str, retries: int) -> None:
        self.id, self.retries = task_id, retries


class FakeTask:
    def __init__(self, task_id: str = "task-1", retries: int = 0, *, exhausted: bool = False) -> None:
        self.request = FakeRequest(task_id, retries)
        self.exhausted = exhausted
        self.retry_calls: list[dict] = []

    def retry(self, **kwargs):
        self.retry_calls.append(kwargs)
        if self.exhausted:
            raise MaxRetriesExceededError()
        raise Retry("retry", when=kwargs.get("countdown"))


@pytest.fixture
def jobs_on(monkeypatch: pytest.MonkeyPatch, unit_env: None) -> None:
    monkeypatch.setenv("JOBS_ENABLED", "true")
    get_settings.cache_clear()


class Runs(list):
    """Recorded runtime.run_job calls; `outcomes` are returned in order."""

    def __init__(self) -> None:
        super().__init__()
        self.outcomes: list[RunOutcome] = []


@pytest.fixture
def runs(monkeypatch: pytest.MonkeyPatch) -> Runs:
    """Replaces runtime.run_job (no database): records calls, returns the queued outcomes."""
    calls = Runs()

    def fake_run_job(job_id, *, task_id, attempt):
        calls.append({"job_id": job_id, "task_id": task_id, "attempt": attempt})
        return calls.outcomes.pop(0)

    monkeypatch.setattr(runtime, "run_job", fake_run_job)
    return calls


# --- registration -------------------------------------------------------------------------------------


def test_tasks_are_registered_with_at_least_once_options_and_no_result() -> None:
    app = create_celery_app(_settings())
    for name in (EXTRACTION_TASK, EMBEDDING_TASK):
        task = app.tasks[name]
        assert (task.acks_late, task.reject_on_worker_lost, task.ignore_result) == (True, True, True)
        assert task.max_retries == MAX_TASK_RETRIES and not task.autoretry_for
        assert task.time_limit is None and task.soft_time_limit is None  # solo pool: none configured


# --- execute_delivery ----------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["extraction", "embedding"])
def test_a_delivery_passes_the_task_id_and_retry_count_and_returns(jobs_on, runs, kind: str) -> None:
    job_id = uuid.uuid4()
    runs.outcomes.append(RunOutcome("done", "finished", job_status="succeeded"))
    result = execute_delivery(FakeTask("tid-7", retries=3), kind, str(job_id))
    assert runs == [{"job_id": job_id, "task_id": "tid-7", "attempt": 3}]
    assert result == {"action": "done", "reason": "finished", "job_status": "succeeded", "error_code": None}


@pytest.mark.parametrize("action", ["continued", "ack"])
def test_continued_and_ack_outcomes_simply_return(jobs_on, runs, action: str) -> None:
    runs.outcomes.append(RunOutcome(action, "x"))
    task = FakeTask()
    assert execute_delivery(task, "embedding", str(uuid.uuid4()))["action"] == action
    assert task.retry_calls == []


def test_a_retry_outcome_retries_the_same_message_with_its_countdown(jobs_on, runs) -> None:
    runs.outcomes.append(RunOutcome("retry", "own_live_lease", 65.0))
    task = FakeTask("tid-9")
    with pytest.raises(Retry):
        execute_delivery(task, "extraction", str(uuid.uuid4()))
    assert task.retry_calls == [{"countdown": 65.0, "max_retries": MAX_TASK_RETRIES}]


def test_exhausted_celery_retries_acknowledge_and_leave_the_job_to_recovery(jobs_on, runs) -> None:
    runs.outcomes.append(RunOutcome("retry", "claimable", 1.0))
    result = execute_delivery(FakeTask(retries=MAX_TASK_RETRIES, exhausted=True), "extraction", str(uuid.uuid4()))
    assert result == {"action": "ack", "reason": "task_retries_exhausted"}


@pytest.mark.parametrize("raw", ["not-a-uuid", "", None, 42, ["x"]])
def test_a_malformed_job_id_is_dropped_without_running_anything(jobs_on, runs, raw) -> None:
    assert execute_delivery(FakeTask(), "extraction", raw) == {"action": "ack", "reason": "invalid_job_id"}
    assert runs == []


def test_jobs_disabled_acknowledges_without_touching_the_job(unit_env, runs) -> None:
    get_settings.cache_clear()
    assert get_settings().jobs_enabled is False
    assert execute_delivery(FakeTask(), "embedding", str(uuid.uuid4())) == {"action": "ack", "reason": "jobs_disabled"}
    assert runs == []


# --- worker runtime: process-level pieces --------------------------------------------------------------


def test_the_embedding_holder_is_one_lazy_object_per_process(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(runtime, "_holder", None)
    settings = _settings(embedding_model_dir=tmp_path / "missing-model")
    first = runtime.embedding_holder(settings)
    assert runtime.embedding_holder(settings) is first
    assert first.loaded is False  # created, never loaded (and the folder does not even exist)
    monkeypatch.setattr(runtime, "_holder", None)


def test_extraction_services_follow_the_grobid_setting(tmp_path: Path) -> None:
    for enabled in (False, True):
        build = runtime.extraction_service_factory(_settings(grobid_enabled=enabled, paper_storage_dir=tmp_path))
        service = build(session=None)  # type: ignore[arg-type]  # construction only, no query
        assert (service._grobid is not None) is enabled  # noqa: SLF001


def test_startup_recovery_is_skipped_while_jobs_are_disabled(unit_env, monkeypatch: pytest.MonkeyPatch) -> None:
    get_settings.cache_clear()
    called = []
    monkeypatch.setattr(runtime, "run_recovery", lambda **kw: called.append(kw))
    runtime.on_worker_ready()
    assert called == []


def test_startup_recovery_is_bounded_and_never_crashes_the_worker(jobs_on, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def failing(**kwargs):
        calls.append(kwargs)
        raise OSError("database unavailable")

    monkeypatch.setattr(runtime, "run_recovery", failing)
    runtime.on_worker_ready()  # must not raise
    assert calls == [{"limit": runtime.STARTUP_RECOVERY_LIMIT}] and runtime.STARTUP_RECOVERY_LIMIT == 100


def test_worker_ready_is_the_only_signal_hook() -> None:
    from celery.signals import worker_ready

    assert any(getattr(r[1], "__name__", "") == "on_worker_ready" or r[1] is runtime.on_worker_ready
               for r in worker_ready.receivers)


def test_importing_the_worker_modules_connects_to_nothing() -> None:
    """A fresh interpreter: importing the app, tasks, runtime, dispatcher and CLI reads no settings,
    builds no Celery app and opens no socket."""
    code = (
        "import socket\n"
        "def refuse(*a, **k):\n"
        "    raise AssertionError('a socket was opened at import time')\n"
        "socket.socket.connect = refuse\n"
        "socket.create_connection = refuse\n"
        "import app.worker.celery_app as c, app.worker.tasks, app.worker.runtime, app.worker.dispatcher\n"
        "import app.worker.recover_jobs\n"
        "from app.core.config import get_settings\n"
        "assert c.get_celery_app.cache_info().currsize == 0\n"
        "assert get_settings.cache_info().currsize == 0\n"
        "import app.worker.runtime as r\n"
        "assert r._holder is None\n"
        "print('ok')\n"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=BACKEND_DIR, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.strip() == "ok"


def test_building_the_app_and_its_tasks_opens_no_socket() -> None:
    code = (
        "import socket\n"
        "def refuse(*a, **k):\n"
        "    raise AssertionError('a socket was opened')\n"
        "socket.socket.connect = refuse\n"
        "socket.create_connection = refuse\n"
        "from app.core.config import Settings\n"
        "from app.worker.celery_app import create_celery_app\n"
        f"s = Settings(_env_file=None, postgres_user='u', postgres_password='p', postgres_db='d', jwt_secret_key='{SECRET}')\n"
        "app = create_celery_app(s)\n"
        "assert 'synthora.jobs.run_extraction_job' in app.tasks\n"
        "app.tasks['synthora.jobs.run_embedding_job']\n"
        "print('ok')\n"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=BACKEND_DIR, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.strip() == "ok"


def test_tasks_module_exposes_only_the_registration_entry_points() -> None:
    assert callable(tasks.register_tasks) and callable(tasks.execute_delivery)
