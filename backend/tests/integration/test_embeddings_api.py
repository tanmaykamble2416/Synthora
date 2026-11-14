"""Embedding API (Day 7, Phase E8): POST/GET /api/v1/papers/{paper_id}/embeddings.

The real app (TestClient) on the guarded test database, with a FAKE model: build_api_client points
EMBEDDING_MODEL_DIR at a missing folder, the `api` fixture replaces the app's model holder with one
around FakeEmbeddingProvider, and an autouse guard makes any attempt to load the real ONNX model
fail the test. Coordinator internals are covered by test_embedding_service.py; these tests check
the HTTP layer: authentication, ownership, status codes, response shapes, the released auth
transaction, and that nothing sensitive leaves the API.
"""

import asyncio
import hashlib
import logging
import math
import threading
import typing
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.models import Paper, PaperChunk, User, Workspace
from app.models.paper import PAPER_STATUSES
from app.repositories.embedding_repository import EmbeddingRecord, EmbeddingRepository, input_sha256
from app.schemas.embedding import EmbeddingRunResponse, EmbeddingStatusResponse, PaperStatus
from app.services import embedding_service as service_module
from app.services.embedding_provider import (
    BGE_SMALL_EN_V1_5,
    EmbeddingModelUnavailable,
    EmbeddingProviderHolder,
    OnnxBgeProvider,
)
from app.services.embedding_service import EmbeddingService
from tests.fake_embeddings import FakeEmbeddingProvider
from tests.integration.conftest import build_api_client, register_and_login
from tests.pdf_factory import build_pdf, paragraph

CONFIG = BGE_SMALL_EN_V1_5.config_key
OTHER_CONFIG = "other-model@0000000:text-v1"
BATCH_SIZE = 2
MARKER = "zanzibarquokka"  # appears in every chunk of PDF; must never leave the API or reach the logs
PDF = build_pdf([paragraph(f"{MARKER}{i}", 150) for i in range(1, 7)])


# --- fixtures and helpers ------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def real_model_loads(monkeypatch: pytest.MonkeyPatch) -> list:
    """Any attempt to load the real ONNX model fails the test (and is recorded)."""
    calls: list = []

    def refuse(*args: Any, **kwargs: Any) -> None:
        calls.append(1)
        raise AssertionError("an API test tried to load the real embedding model")

    monkeypatch.setattr(OnnxBgeProvider, "load", refuse)
    return calls


class FakeModel:
    """Replaces app.state.embedding_holder with a holder around a fake provider; counts loads."""

    def __init__(self, app: Any, model_dir: Path) -> None:
        self._app = app
        self._model_dir = model_dir
        self.loads = 0
        self.install(FakeEmbeddingProvider())

    def install(self, provider: FakeEmbeddingProvider | None = None, *, error: Exception | None = None) -> None:
        self.provider, self.error = provider, error

        def loader() -> FakeEmbeddingProvider:
            self.loads += 1
            if self.error is not None:
                raise self.error
            return self.provider

        self.holder = EmbeddingProviderHolder(loader, spec=BGE_SMALL_EN_V1_5, model_dir=self._model_dir)
        self._app.state.embedding_holder = self.holder


@dataclass
class Api:
    client: TestClient
    model: FakeModel
    original_holder: EmbeddingProviderHolder
    no_model_dir: Path


@contextmanager
def _api(monkeypatch, test_db_name, storage_root, *, raise_server_exceptions: bool = True) -> Iterator[Api]:
    with build_api_client(
        monkeypatch, test_db_name, storage_root, raise_server_exceptions=raise_server_exceptions,
        EMBEDDING_BATCH_SIZE=str(BATCH_SIZE),
    ) as client:
        original = client.app.state.embedding_holder
        model = FakeModel(client.app, storage_root.parent / "fake-model-dir")
        yield Api(client, model, original, storage_root.parent / "no-embedding-model")


@pytest.fixture
def api(monkeypatch, test_db_name, storage_root) -> Iterator[Api]:
    with _api(monkeypatch, test_db_name, storage_root) as value:
        yield value


@pytest.fixture
def lenient_api(monkeypatch, test_db_name, storage_root) -> Iterator[Api]:
    with _api(monkeypatch, test_db_name, storage_root, raise_server_exceptions=False) as value:
        yield value


@pytest.fixture
def alice(api: Api) -> dict[str, str]:
    return register_and_login(api.client, "alice@example.com")


@pytest.fixture
def bob(api: Api) -> dict[str, str]:
    return register_and_login(api.client, "bob@example.com")


def _db(test_db_url: URL, work: Callable[[Any], Any]) -> Any:
    """Run `work(session)` on its own engine and event loop (from the test thread or a worker thread)."""

    async def main() -> Any:
        engine = create_async_engine(test_db_url, poolclass=NullPool)
        try:
            async with async_sessionmaker(engine, expire_on_commit=False)() as session:
                assert (await session.execute(text("SELECT current_database()"))).scalar_one().endswith("_test")
                return await work(session)
        finally:
            await engine.dispose()

    return asyncio.run(main())


def _sql(test_db_url: URL, statement: str, **params: Any) -> list[tuple]:
    async def work(session):
        result = await session.execute(text(statement), params)
        rows = [tuple(r) for r in result] if result.returns_rows else []
        await session.commit()
        return rows

    return _db(test_db_url, work)


def _seed_paper(test_db_url: URL, email: str, texts: list[str], *, status: str = "processed") -> tuple[str, list]:
    async def work(session):
        user = (await session.execute(select(User).where(User.email == email))).scalar_one()
        workspace = Workspace(owner_id=user.id, name=f"ws-{uuid.uuid4().hex[:8]}")
        session.add(workspace)
        await session.flush()
        paper = Paper(
            workspace_id=workspace.id, original_filename="p.pdf", storage_key=f"papers/{uuid.uuid4()}.pdf",
            sha256=hashlib.sha256(uuid.uuid4().bytes).hexdigest(), file_size_bytes=10, status="processed",
        )
        session.add(paper)
        await session.flush()
        chunks = [
            PaperChunk(paper_id=paper.id, workspace_id=workspace.id, chunk_index=i, text=t,
                       token_count=max(1, len(t.split())), token_count_method="word_proxy", page_start=1, page_end=1)
            for i, t in enumerate(texts)
        ]
        session.add_all(chunks)
        await session.commit()
        return str(paper.id), [c.id for c in chunks]

    paper_id, chunk_ids = _db(test_db_url, work)
    if status != "processed":
        _sql(test_db_url, "UPDATE papers SET status = :status WHERE id = :id", status=status, id=paper_id)
    return paper_id, chunk_ids


def _seed_row(test_db_url: URL, chunk_id, chunk_text: str, status: str, *, reason: str | None = None,
              attempts: int = 1, config: str = CONFIG) -> None:
    reason = reason or {"embedded": None, "skipped": "too_long", "failed": "model_error"}[status]
    tokens = {"too_long": 600, "empty": 0}.get(reason, 5 if status == "embedded" else None)
    record = EmbeddingRecord(chunk_id, status, reason, [0.05] * 384 if status == "embedded" else None, tokens,
                             input_sha256(chunk_text))

    async def work(session):
        assert (await EmbeddingRepository(session).save_results(config, [record])).written == 1
        await session.execute(
            text("UPDATE paper_chunk_embeddings SET attempts = :a WHERE chunk_id = :c AND embedding_config = :cfg"),
            {"a": attempts, "c": chunk_id, "cfg": config},
        )
        await session.commit()

    _db(test_db_url, work)


def _rows(test_db_url: URL, paper_id: str | None = None) -> set[tuple]:
    where = "WHERE c.paper_id = :pid" if paper_id else ""
    return set(_sql(
        test_db_url,
        "SELECT e.chunk_id, e.embedding_config, e.status, e.reason, e.attempts, e.updated_at "
        f"FROM paper_chunk_embeddings e JOIN paper_chunks c ON c.id = e.chunk_id {where}",
        **({"pid": paper_id} if paper_id else {}),
    ))


def _chunks(test_db_url: URL) -> list[tuple]:
    return _sql(test_db_url, "SELECT id, text, token_count, updated_at FROM paper_chunks ORDER BY id")


def _advisory_locks(test_db_url: URL) -> int:
    return _sql(
        test_db_url,
        "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND granted "
        "AND database = (SELECT oid FROM pg_database WHERE datname = current_database())",
    )[0][0]


@contextmanager
def _hold_run_lock(test_db_url: URL, paper_id: str) -> Iterator[None]:
    """Hold the paper's embedding-run lock on a separate connection, as an active run would."""
    acquired, release, state = threading.Event(), threading.Event(), {}

    async def hold() -> None:
        engine = create_async_engine(test_db_url, poolclass=NullPool)
        try:
            async with engine.connect() as conn:
                await conn.execution_options(isolation_level="AUTOCOMMIT")
                state["ok"] = (await conn.execute(
                    text("SELECT pg_try_advisory_lock(hashtextextended(:key, 0))"),
                    {"key": service_module._lock_key(uuid.UUID(paper_id))},
                )).scalar_one()
                acquired.set()
                await asyncio.to_thread(release.wait, 30)
        finally:
            await engine.dispose()

    def target() -> None:
        try:
            asyncio.run(hold())
        except BaseException as exc:  # reported to the test thread
            state["error"] = exc
            acquired.set()

    thread = threading.Thread(target=target)
    thread.start()
    assert acquired.wait(30) and state.get("ok") is True, state.get("error")
    try:
        yield
    finally:
        release.set()
        thread.join(30)
        assert not thread.is_alive()


def _upload_and_extract(client: TestClient, headers: dict, pdf: bytes = PDF) -> tuple[str, dict]:
    ws = client.post("/api/v1/workspaces", json={"name": f"ws-{uuid.uuid4().hex[:8]}"}, headers=headers)
    assert ws.status_code == 201, ws.text
    uploaded = client.post(f"/api/v1/workspaces/{ws.json()['id']}/papers",
                           files={"file": ("paper.pdf", pdf, "application/pdf")}, headers=headers)
    assert uploaded.status_code == 201, uploaded.text
    paper_id = uploaded.json()["id"]
    summary = client.post(f"/api/v1/papers/{paper_id}/extract", headers=headers)
    assert summary.status_code == 200 and summary.json()["status"] == "processed", summary.text
    return paper_id, summary.json()


def _post(client: TestClient, headers: dict | None, paper_id: str, **params: Any):
    return client.post(f"/api/v1/papers/{paper_id}/embeddings", headers=headers or {}, params=params)


def _get(client: TestClient, headers: dict | None, paper_id: str):
    return client.get(f"/api/v1/papers/{paper_id}/embeddings", headers=headers or {})


def _leaves(value: Any) -> Iterator[Any]:
    if isinstance(value, dict):
        for item in value.values():
            yield from _leaves(item)
    else:
        yield value


# --- lifecycle (1-5) ------------------------------------------------------------------------------------


def test_upload_extract_embed_and_status_lifecycle(api: Api, alice: dict, test_db_url: URL) -> None:
    paper_id, summary = _upload_and_extract(api.client, alice)
    chunk_count = summary["chunk_count"]
    assert chunk_count >= 3  # several batches of BATCH_SIZE

    response = _post(api.client, alice, paper_id)
    assert response.status_code == 200, response.text
    body = response.json()
    EmbeddingRunResponse.model_validate(body)
    run = body["run"]
    assert (body["paper_id"], body["embedding_config"]) == (paper_id, CONFIG)
    assert run["discovered"] == run["embedded"] + run["skipped"] == chunk_count
    assert (run["failed"], run["already_embedded"], run["vanished"]) == (0, 0, 0)
    assert run["batches_processed"] == math.ceil(chunk_count / BATCH_SIZE)
    assert (run["stopped_reason"], run["stop_detail"]) == ("completed", None)
    assert body["paper"] == {"remaining_pending": 0, "exhausted": 0}

    rows = _rows(test_db_url, paper_id)  # the response counts match what was persisted
    assert len(rows) == chunk_count
    assert sum(1 for r in rows if r[2] == "embedded") == run["embedded"]
    assert sum(1 for r in rows if r[2] == "skipped") == run["skipped"]

    status = _get(api.client, alice, paper_id)
    assert status.status_code == 200
    state = status.json()
    EmbeddingStatusResponse.model_validate(state)
    assert (state["paper_status"], state["total_chunks"], state["embedded"]) == ("processed", chunk_count,
                                                                                run["embedded"])
    assert (state["remaining_pending"], state["would_process"], state["run_in_progress"]) == (0, 0, False)

    again = _post(api.client, alice, paper_id)  # nothing left: no duplicates, nothing rewritten
    assert again.status_code == 200
    assert (again.json()["run"]["discovered"], again.json()["run"]["batches_processed"]) == (0, 0)
    assert _rows(test_db_url, paper_id) == rows  # same rows, same attempts, same updated_at
    assert api.model.loads == 1


def test_max_batches_stops_at_the_limit_and_the_next_post_resumes(api: Api, alice: dict, test_db_url) -> None:
    paper_id, _ = _seed_paper(test_db_url, "alice@example.com", [f"chunk number {i}" for i in range(5)])

    first = _post(api.client, alice, paper_id, max_batches=1).json()
    assert (first["run"]["stopped_reason"], first["run"]["batches_processed"], first["run"]["discovered"]) == (
        "batch_limit", 1, BATCH_SIZE
    )
    assert first["paper"]["remaining_pending"] == 5 - BATCH_SIZE

    rest = _post(api.client, alice, paper_id, max_batches=1000).json()  # the upper bound is accepted
    assert (rest["run"]["stopped_reason"], rest["run"]["discovered"]) == ("completed", 5 - BATCH_SIZE)
    assert rest["paper"]["remaining_pending"] == 0
    assert len(_rows(test_db_url, paper_id)) == 5


# --- authentication and ownership (6-12) ----------------------------------------------------------------


@pytest.mark.parametrize("method", ["post", "get"])
@pytest.mark.parametrize("auth", [None, "Bearer not.a.token"])
def test_unauthenticated_requests_return_401(api: Api, alice: dict, test_db_url, method: str, auth) -> None:
    paper_id, _ = _seed_paper(test_db_url, "alice@example.com", ["alpha"])
    call = _post if method == "post" else _get
    response = call(api.client, {"Authorization": auth} if auth else None, paper_id)
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "AUTHENTICATION_FAILED"
    assert response.headers["WWW-Authenticate"] == "Bearer"
    assert _rows(test_db_url) == set() and api.model.loads == 0


@pytest.mark.parametrize("method", ["post", "get"])
def test_foreign_and_missing_papers_get_identical_404s(api: Api, alice: dict, bob: dict, test_db_url, method) -> None:
    paper_id, _ = _seed_paper(test_db_url, "alice@example.com", ["alice's chunk"])
    call = _post if method == "post" else _get

    foreign = call(api.client, bob, paper_id)
    missing = call(api.client, bob, str(uuid.uuid4()))
    assert foreign.status_code == missing.status_code == 404
    assert foreign.json() == missing.json() == {"error": {"code": "NOT_FOUND", "message": "Paper not found.",
                                                          "details": None}}

    malformed = getattr(api.client, method)("/api/v1/papers/not-a-uuid/embeddings", headers=alice)
    assert malformed.status_code == 422 and malformed.json()["error"]["code"] == "VALIDATION_ERROR"
    assert _rows(test_db_url) == set() and api.model.loads == 0


def test_another_user_cannot_probe_the_lock_state(api: Api, alice: dict, bob: dict, test_db_url) -> None:
    paper_id, _ = _seed_paper(test_db_url, "alice@example.com", ["alice's chunk"])
    idle = [(r.status_code, r.json()) for r in (_post(api.client, bob, paper_id), _get(api.client, bob, paper_id))]

    with _hold_run_lock(test_db_url, paper_id):  # as if alice's run were active
        locked = [(r.status_code, r.json()) for r in (_post(api.client, bob, paper_id),
                                                       _get(api.client, bob, paper_id))]
        assert locked == idle  # bob sees exactly the same 404s
        assert _post(api.client, alice, paper_id).status_code == 409  # the owner still gets the conflict
    assert all(code == 404 for code, _ in idle)


# --- paper state and concurrency (13-16) ----------------------------------------------------------------


@pytest.mark.parametrize("status", ["uploaded", "failed", "processing"])
def test_post_for_a_paper_that_is_not_processed_is_409(api: Api, alice: dict, test_db_url, status: str) -> None:
    paper_id, _ = _seed_paper(test_db_url, "alice@example.com", ["alpha"], status=status)
    response = _post(api.client, alice, paper_id)
    assert response.status_code == 409
    error = response.json()["error"]
    assert (error["code"], error["message"]) == (
        "CONFLICT", f"Paper is '{status}'; only processed papers can be embedded."
    )
    assert _rows(test_db_url) == set() and api.model.loads == 0


def test_an_active_run_gets_409_and_get_reports_it(api: Api, alice: dict, test_db_url) -> None:
    paper_id, _ = _seed_paper(test_db_url, "alice@example.com", ["alpha", "beta"])
    with _hold_run_lock(test_db_url, paper_id):
        response = _post(api.client, alice, paper_id)
        assert response.status_code == 409
        assert response.json()["error"] == {
            "code": "CONFLICT", "message": "An embedding run for this paper is already in progress.", "details": None
        }
        assert _get(api.client, alice, paper_id).json()["run_in_progress"] is True
        assert _advisory_locks(test_db_url) == 1  # only the run's lock: the API added none
    assert api.model.loads == 0 and _rows(test_db_url) == set()
    assert _get(api.client, alice, paper_id).json()["run_in_progress"] is False
    assert _post(api.client, alice, paper_id).status_code == 200


# --- model and database failures (17-24) ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "shown"),
    [("tokenizer_unavailable", "tokenizer_unavailable"), (r"bad code C:\Users\secret-user", "unknown")],
)
def test_model_unavailable_is_503_and_records_nothing(api: Api, alice: dict, test_db_url, code, shown) -> None:
    texts = ["retry me", "new one"]
    paper_id, ids = _seed_paper(test_db_url, "alice@example.com", texts)
    _seed_row(test_db_url, ids[0], texts[0], "failed", attempts=1)
    before = _rows(test_db_url)
    secret_path = r"C:\Users\secret-user\fake-model\tokenizer.json"
    api.model.install(error=EmbeddingModelUnavailable(code, f"tokenizer unavailable: {secret_path}"))

    response = _post(api.client, alice, paper_id)

    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "EMBEDDING_MODEL_UNAVAILABLE"
    assert error["message"] == f"Embedding model is unavailable ({shown}); batches saved before it stopped are kept."
    for leak in ("secret-user", "fake-model", "tokenizer.json", "C:\\"):
        assert leak not in response.text
    assert _rows(test_db_url) == before  # no 'failed' rows added, attempts unchanged
    assert api.model.loads == 1


def test_nothing_pending_is_200_without_loading_a_missing_model(api: Api, alice: dict, test_db_url) -> None:
    texts = ["done already"]
    paper_id, ids = _seed_paper(test_db_url, "alice@example.com", texts)
    _seed_row(test_db_url, ids[0], texts[0], "embedded")
    api.model.install(error=EmbeddingModelUnavailable("model_files_missing", "missing"))
    response = _post(api.client, alice, paper_id)
    assert response.status_code == 200
    assert (response.json()["run"]["stopped_reason"], response.json()["run"]["discovered"]) == ("completed", 0)
    assert api.model.loads == 0


def test_database_failure_mid_run_is_503_and_keeps_committed_batches(
    api: Api, alice: dict, test_db_url, monkeypatch
) -> None:
    paper_id, ids = _seed_paper(test_db_url, "alice@example.com", [f"chunk {i}" for i in range(4)])
    real_save_one = EmbeddingRepository._save_one
    writes = []

    async def flaky_save_one(self, config, record):
        writes.append(record.chunk_id)
        if len(writes) == BATCH_SIZE + 1:  # the second batch fails after its first insert
            await real_save_one(self, config, record)
            raise OperationalError("INSERT INTO secret_table VALUES ...", {"text": "SECRET-PARAM chunk 2"},
                                   Exception("connection reset by peer"))
        return await real_save_one(self, config, record)

    monkeypatch.setattr(EmbeddingRepository, "_save_one", flaky_save_one)
    response = _post(api.client, alice, paper_id)

    assert response.status_code == 503
    assert response.json()["error"] == {
        "code": "DATABASE_UNAVAILABLE",
        "message": "A database error stopped the embedding run; batches saved before it are kept. Retry to resume.",
        "details": None,
    }
    for leak in ("SECRET", "secret_table", "INSERT", "OperationalError", "connection reset"):
        assert leak not in response.text
    assert {r[0] for r in _rows(test_db_url, paper_id)} == set(ids[:BATCH_SIZE])  # batch 1 kept
    assert _advisory_locks(test_db_url) == 0  # lock released

    monkeypatch.setattr(EmbeddingRepository, "_save_one", real_save_one)
    resumed = _post(api.client, alice, paper_id).json()
    assert (resumed["run"]["discovered"], resumed["paper"]["remaining_pending"]) == (4 - BATCH_SIZE, 0)


def test_unexpected_error_is_a_generic_500_and_releases_the_lock(lenient_api: Api, test_db_url) -> None:
    alice = register_and_login(lenient_api.client, "alice@example.com")
    paper_id, _ = _seed_paper(test_db_url, "alice@example.com", ["alpha", "beta"])
    lenient_api.model.install(FakeEmbeddingProvider(vectors=lambda texts: [[0.1] * 383 for _ in texts]))  # a bug

    response = _post(lenient_api.client, alice, paper_id)

    assert response.status_code == 500
    assert response.json() == {"error": {"code": "INTERNAL_ERROR", "message": "An unexpected error occurred.",
                                         "details": None}}
    assert _advisory_locks(test_db_url) == 0 and _rows(test_db_url) == set()
    lenient_api.model.install(FakeEmbeddingProvider())
    assert _post(lenient_api.client, alice, paper_id).status_code == 200


# --- validation (25-29) ---------------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["0", "-1", "1001", "abc", "1.5", ""])
def test_invalid_max_batches_is_422_and_does_nothing(api: Api, alice: dict, test_db_url, value: str) -> None:
    paper_id, _ = _seed_paper(test_db_url, "alice@example.com", ["alpha"])
    response = _post(api.client, alice, paper_id, max_batches=value)
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "VALIDATION_ERROR"
    assert [d["loc"] for d in error["details"]] == [["query", "max_batches"]]
    assert api.model.loads == 0 and _rows(test_db_url) == set()


# --- GET status (30-36) ---------------------------------------------------------------------------------


def test_status_counts_every_kind_of_row_and_predicts_the_next_post(api: Api, alice: dict, test_db_url) -> None:
    texts = ["embedded one", "w " * 600, "   ", "retry a", "retry b", "exhausted", "new a", "new b"]
    paper_id, ids = _seed_paper(test_db_url, "alice@example.com", texts)
    _seed_row(test_db_url, ids[0], texts[0], "embedded")
    _seed_row(test_db_url, ids[1], texts[1], "skipped", reason="too_long")
    _seed_row(test_db_url, ids[2], texts[2], "skipped", reason="empty")
    _seed_row(test_db_url, ids[3], texts[3], "failed", attempts=1)
    _seed_row(test_db_url, ids[4], texts[4], "failed", attempts=2)
    _seed_row(test_db_url, ids[5], texts[5], "failed", attempts=3)
    _seed_row(test_db_url, ids[6], texts[6], "failed", attempts=3, config=OTHER_CONFIG)  # another model: ignored

    response = _get(api.client, alice, paper_id)
    assert response.status_code == 200
    assert response.json() == {
        "paper_id": paper_id, "embedding_config": CONFIG, "paper_status": "processed",
        "total_chunks": 8, "embedded": 1, "skipped": 2, "skipped_too_long": 1, "skipped_empty": 1,
        "failed": 3, "retryable_failed": 2, "exhausted": 1, "not_attempted": 2,
        "remaining_pending": 4, "would_process": 4, "max_attempts": 3,
        "run_in_progress": False, "model_files_present": False,
    }

    run = _post(api.client, alice, paper_id).json()
    assert run["run"]["discovered"] == response.json()["would_process"]  # the prediction is exact
    assert run["paper"] == {"remaining_pending": 0, "exhausted": 1}
    after = _get(api.client, alice, paper_id).json()
    assert (after["embedded"], after["retryable_failed"], after["exhausted"], after["would_process"]) == (5, 0, 1, 0)


def test_get_is_read_only_loads_no_model_and_takes_no_lock(
    api: Api, alice: dict, test_db_url, monkeypatch
) -> None:
    texts = ["done", "retry", "spent", "new"]
    paper_id, ids = _seed_paper(test_db_url, "alice@example.com", texts)
    _seed_row(test_db_url, ids[0], texts[0], "embedded")
    _seed_row(test_db_url, ids[1], texts[1], "failed")
    _seed_row(test_db_url, ids[2], texts[2], "failed", attempts=3)
    rows_before, chunks_before = _rows(test_db_url), _chunks(test_db_url)
    tried: list = []
    original_lock = EmbeddingService._paper_lock

    def spy(self, paper):
        tried.append(paper)
        return original_lock(self, paper)

    monkeypatch.setattr(EmbeddingService, "_paper_lock", spy)
    monkeypatch.setattr(service_module, "_TRY_LOCK_SQL", text("SELECT pg_try_advisory_lock_must_not_run()"))

    for _ in range(2):
        response = _get(api.client, alice, paper_id)
        assert response.status_code == 200
        assert (response.json()["would_process"], response.json()["exhausted"]) == (2, 1)

    assert tried == [] and _advisory_locks(test_db_url) == 0
    assert api.model.loads == 0 and api.model.holder.loaded is False
    assert _rows(test_db_url) == rows_before  # no row, attempts or updated_at changed
    assert _chunks(test_db_url) == chunks_before


@pytest.mark.parametrize("status", ["uploaded", "processing", "failed"])
def test_get_works_for_papers_that_are_not_processed(api: Api, alice: dict, test_db_url, status: str) -> None:
    paper_id, _ = _seed_paper(test_db_url, "alice@example.com", ["waiting"], status=status)
    state = _get(api.client, alice, paper_id).json()
    assert (state["paper_status"], state["not_attempted"], state["remaining_pending"]) == (status, 1, 1)
    assert state["would_process"] == 0


def test_status_paper_statuses_match_the_model() -> None:
    assert set(typing.get_args(PaperStatus)) == set(PAPER_STATUSES)


# --- C1: the authentication transaction is released (37-38) -------------------------------------------


def test_no_transaction_or_users_lock_is_held_during_inference(api: Api, alice: dict, test_db_url) -> None:
    paper_id, _ = _seed_paper(test_db_url, "alice@example.com", ["alpha", "beta", "gamma"])
    observed: list[tuple[list, int]] = []

    def inspect(texts):
        # Runs in the model's worker thread while the POST is in progress.
        states = [r[0] for r in _sql(
            test_db_url,
            "SELECT state FROM pg_stat_activity WHERE datname = current_database() AND pid <> pg_backend_pid()",
        )]
        users_locks = _sql(
            test_db_url,
            "SELECT count(*) FROM pg_locks l JOIN pg_class c ON c.oid = l.relation "
            "WHERE l.locktype = 'relation' AND c.relname IN ('users', 'pk_users', 'uq_users_email') "
            "AND l.pid <> pg_backend_pid()",
        )[0][0]
        observed.append((states, users_locks))
        return None

    api.model.install(FakeEmbeddingProvider(fail=inspect))
    response = _post(api.client, alice, paper_id)

    assert response.status_code == 200 and response.json()["run"]["embedded"] == 3  # the run still works
    assert len(observed) == 2  # two batches
    for states, users_locks in observed:
        assert states  # the app's connections exist (at least the run's lock connection)...
        assert "idle in transaction" not in states  # ...but none is inside a transaction
        assert users_locks == 0  # and none holds a lock on users


# --- response safety, OpenAPI and the real-model guard (39-46) -----------------------------------------


def test_paper_changed_is_200_with_a_safe_stop_detail(api: Api, alice: dict, test_db_url) -> None:
    paper_id, _ = _seed_paper(test_db_url, "alice@example.com", [f"chunk {i}" for i in range(4)])
    batches: list = []

    def reextract_during_second_batch(texts):
        batches.append(texts)
        if len(batches) == 2:  # an extraction claims the paper while the model runs
            _sql(test_db_url, "UPDATE papers SET status = 'processing' WHERE id = :id", id=paper_id)
        return None

    api.model.install(FakeEmbeddingProvider(fail=reextract_during_second_batch))
    response = _post(api.client, alice, paper_id)

    assert response.status_code == 200
    body = response.json()
    assert body["run"]["stopped_reason"] == "paper_changed"
    assert body["run"]["stop_detail"] == {
        "stage": "scope", "code": "paper_not_processed",
        "message": "the paper is no longer processed (a re-extraction is running)",
    }
    assert (body["run"]["embedded"], body["run"]["vanished"]) == (2, 2)
    assert body["paper"] == {"remaining_pending": 2, "exhausted": 0}


def _schema_properties(spec: dict, name: str, seen: set[str] | None = None) -> set[str]:
    """Every property name of a component schema and of the schemas it references."""
    seen = seen if seen is not None else set()
    if name in seen:
        return set()
    seen.add(name)
    schema = spec["components"]["schemas"][name]
    names = set(schema.get("properties", {}))

    def refs(node: Any) -> Iterator[str]:
        if isinstance(node, dict):
            if "$ref" in node:
                yield node["$ref"].rsplit("/", 1)[-1]
            for value in node.values():
                yield from refs(value)
        elif isinstance(node, list):
            for value in node:
                yield from refs(value)

    for ref in refs(schema):
        names |= _schema_properties(spec, ref, seen)
    return names


def test_openapi_documents_both_routes(api: Api) -> None:
    spec = api.client.get("/openapi.json").json()
    operations = spec["paths"]["/api/v1/papers/{paper_id}/embeddings"]
    post, get = operations["post"], operations["get"]
    assert post["tags"] == get["tags"] == ["embeddings"]
    assert {"200", "401", "404", "409", "422", "503"} <= set(post["responses"])
    assert {"200", "401", "404", "422"} <= set(get["responses"])
    assert post["responses"]["422"]["content"]["application/json"]["schema"]["$ref"].endswith("/ErrorResponse")
    (max_batches,) = [p for p in post["parameters"] if p["name"] == "max_batches"]
    assert max_batches["in"] == "query" and max_batches["required"] is False
    bounds = [s for s in max_batches["schema"]["anyOf"] if s.get("type") == "integer"][0]
    assert (bounds["minimum"], bounds["maximum"]) == (1, 1000)

    forbidden = {"text", "vector", "vectors", "embedding", "chunk_text", "path", "model_dir", "model_path"}
    for name in ("EmbeddingRunResponse", "EmbeddingStatusResponse"):
        properties = _schema_properties(spec, name)
        assert properties and not properties & forbidden


def test_no_chunk_text_or_vectors_leave_the_api_or_reach_the_logs(api: Api, alice: dict, caplog) -> None:
    caplog.set_level(logging.DEBUG, logger="app")
    paper_id, _ = _upload_and_extract(api.client, alice)
    responses = [
        _post(api.client, alice, paper_id, max_batches=1),
        _get(api.client, alice, paper_id),
        _post(api.client, alice, paper_id),
        _get(api.client, alice, paper_id),
    ]
    for response in responses:
        assert response.status_code == 200
        assert MARKER not in response.text
        leaves = list(_leaves(response.json()))
        assert not any(isinstance(leaf, float | list) for leaf in leaves)  # no vectors, no numeric lists
    assert any("Embedding batch committed" in r.getMessage() for r in caplog.records)  # logs were captured
    assert MARKER not in caplog.text


def test_api_tests_never_use_the_real_model(api: Api, alice: dict, test_db_url, real_model_loads: list) -> None:
    # The app's own holder (from the lifespan) points at an empty, missing folder...
    assert api.original_holder.model_dir == api.no_model_dir.resolve()
    assert not api.no_model_dir.exists() and api.original_holder.files_present() is False
    assert api.original_holder.loaded is False
    # ...and requests use the fake holder instead.
    assert api.client.app.state.embedding_holder is api.model.holder is not api.original_holder

    paper_id, _ = _seed_paper(test_db_url, "alice@example.com", ["alpha", "beta"])
    assert _post(api.client, alice, paper_id).json()["run"]["embedded"] == 2
    assert isinstance(api.model.holder.get(), FakeEmbeddingProvider) and api.model.loads == 1
    assert real_model_loads == []  # the real ONNX loader was never invoked
