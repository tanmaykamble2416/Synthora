"""Day 10, Phase F: the background job endpoints, through the real app on the guarded test database.

The job dispatcher is replaced by FakeDispatcher (dependency override), and CELERY_BROKER_URL points
at a CLOSED port (127.0.0.1:1), so nothing can ever reach the real Redis; no worker runs, so jobs
stay queued unless a test moves them. The embedding model folder holds placeholder files that the
job endpoints only stat (never load).
"""

import asyncio
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.engine import URL
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.api.deps import get_job_dispatcher
from app.repositories.job_repository import JobRepository
from tests.fake_dispatcher import FakeDispatcher
from tests.integration.conftest import build_api_client, register_and_login
from tests.pdf_factory import build_pdf, paragraph

PDF = build_pdf([paragraph(f"Page{i}", 120) for i in range(1, 4)])
JOB_FIELDS = {"id", "paper_id", "kind", "status", "error_code", "result", "retry_count", "slices_completed",
              "dispatched", "stalled", "next_attempt_at", "created_at", "started_at", "finished_at"}
CLOSED_BROKER = "redis://127.0.0.1:1/0"
LOCK_SQL = "SELECT pg_advisory_lock(hashtextextended('synthora:embedding-run:' || CAST(:p AS text), 0))"
UNLOCK_SQL = "SELECT pg_advisory_unlock(hashtextextended('synthora:embedding-run:' || CAST(:p AS text), 0))"


# --- fixtures and helpers -------------------------------------------------------------------------------


@pytest.fixture
def model_dir(storage_root: Path) -> Path:
    folder = storage_root.parent / "placeholder-model"
    (folder / "onnx").mkdir(parents=True)
    (folder / "onnx" / "model.onnx").write_bytes(b"placeholder, never loaded by the job endpoints")
    (folder / "tokenizer.json").write_text("{}")
    return folder


def _client(monkeypatch, test_db_name, storage_root, *, jobs: bool = True, model_dir: Path | None = None,
            dispatcher: FakeDispatcher | None = None, override: bool = True):
    env: dict[str, str] = {"JOBS_ENABLED": "true" if jobs else "false", "CELERY_BROKER_URL": CLOSED_BROKER}
    if model_dir is not None:
        env["EMBEDDING_MODEL_DIR"] = str(model_dir)
    context = build_api_client(monkeypatch, test_db_name, storage_root, **env)
    client = context.__enter__()
    if override:
        client.app.dependency_overrides[get_job_dispatcher] = lambda: dispatcher
    return context, client


@pytest.fixture
def broker() -> FakeDispatcher:
    return FakeDispatcher()


@pytest.fixture
def api(monkeypatch, test_db_name, storage_root, model_dir, broker) -> Iterator[TestClient]:
    context, client = _client(monkeypatch, test_db_name, storage_root, model_dir=model_dir, dispatcher=broker)
    try:
        yield client
    finally:
        context.__exit__(None, None, None)


def _db(url: URL, statement: str, **params: Any) -> list[tuple]:
    async def run() -> list[tuple]:
        engine = create_async_engine(url, poolclass=NullPool)
        try:
            async with engine.begin() as conn:
                assert (await conn.execute(text("SELECT current_database()"))).scalar_one().endswith("_test")
                result = await conn.execute(text(statement), params)
                return [tuple(r) for r in result] if result.returns_rows else []
        finally:
            await engine.dispose()

    return asyncio.run(run())


def upload(client: TestClient, headers: dict, *, workspace: str | None = None) -> tuple[str, str]:
    ws = workspace or client.post("/api/v1/workspaces", json={"name": f"W-{uuid.uuid4().hex[:6]}"},
                                  headers=headers).json()["id"]
    pdf = build_pdf([paragraph(f"P{uuid.uuid4().hex[:6]}", 120)])
    response = client.post(f"/api/v1/workspaces/{ws}/papers", files={"file": ("p.pdf", pdf, "application/pdf")},
                           headers=headers)
    assert response.status_code == 201, response.text
    return ws, response.json()["id"]


def mark_processed(url: URL, paper_id: str) -> None:
    _db(url, "UPDATE papers SET status = 'processed', processed_at = now() WHERE id = :p", p=uuid.UUID(paper_id))


def submit(client: TestClient, headers: dict, paper_id: str, kind: str):
    return client.post(f"/api/v1/papers/{paper_id}/jobs", json={"kind": kind}, headers=headers)


def job_rows(url: URL) -> list[tuple]:
    return _db(url, "SELECT id, paper_id, kind, status, error_code, dispatched_at IS NOT NULL FROM processing_jobs "
                    "ORDER BY created_at")


@pytest.fixture
def alice(api: TestClient) -> dict:
    return register_and_login(api, "alice-jobs@example.com")


@pytest.fixture
def bob(api: TestClient) -> dict:
    return register_and_login(api, "bob-jobs@example.com")


# --- authentication and validation ------------------------------------------------------------------------


def test_every_job_endpoint_requires_authentication(api: TestClient, alice: dict, broker) -> None:
    _, paper = upload(api, alice)
    calls = [("post", f"/api/v1/papers/{paper}/jobs", {"kind": "extraction"}),
             ("get", f"/api/v1/papers/{paper}/jobs", None), ("get", f"/api/v1/jobs/{uuid.uuid4()}", None)]
    for headers in ({}, {"Authorization": "Bearer not-a-token"}):
        for method, path, body in calls:
            response = api.request(method, path, json=body, headers=headers)
            assert response.status_code == 401, (method, path)
            assert response.json()["error"]["code"] == "AUTHENTICATION_FAILED"
    assert broker.sent == []


@pytest.mark.parametrize("body", [{"kind": "ocr"}, {}, {"kind": "extraction", "owner_id": str(uuid.uuid4())},
                                  {"kind": "extraction", "paper_id": str(uuid.uuid4())},
                                  {"kind": "extraction", "workspace_id": str(uuid.uuid4())}])
def test_invalid_bodies_are_rejected_without_a_job(api, alice, broker, test_db_url, body) -> None:
    _, paper = upload(api, alice)
    response = api.post(f"/api/v1/papers/{paper}/jobs", json=body, headers=alice)
    assert response.status_code == 422 and response.json()["error"]["code"] == "VALIDATION_ERROR"
    assert job_rows(test_db_url) == [] and broker.sent == []


def test_invalid_ids_and_query_parameters_are_422(api, alice) -> None:
    assert api.post("/api/v1/papers/not-a-uuid/jobs", json={"kind": "extraction"}, headers=alice).status_code == 422
    assert api.get("/api/v1/jobs/not-a-uuid", headers=alice).status_code == 422
    _, paper = upload(api, alice)
    for query in ("limit=0", "limit=101", "offset=-1", "kind=ocr"):
        assert api.get(f"/api/v1/papers/{paper}/jobs?{query}", headers=alice).status_code == 422


# --- JOBS_ENABLED=false -------------------------------------------------------------------------------------


def test_disabled_jobs_answer_503_and_publish_nothing(monkeypatch, test_db_name, storage_root, model_dir,
                                                      test_db_url) -> None:
    broker = FakeDispatcher()
    context, client = _client(monkeypatch, test_db_name, storage_root, jobs=False, model_dir=model_dir,
                              dispatcher=broker)
    try:
        headers = register_and_login(client, "off-jobs@example.com")
        _, paper = upload(client, headers)
        for kind in ("extraction", "embedding"):
            response = submit(client, headers, paper, kind)
            assert response.status_code == 503 and response.json()["error"]["code"] == "JOBS_UNAVAILABLE"
        assert broker.sent == [] and job_rows(test_db_url) == []
        assert client.get(f"/api/v1/papers/{paper}/jobs", headers=headers).json()["total"] == 0  # reads still work
        # The synchronous extraction is unaffected by the job switch.
        assert client.post(f"/api/v1/papers/{paper}/extract", headers=headers).json()["status"] == "processed"
    finally:
        context.__exit__(None, None, None)


# --- submission: 202, idempotency, conflicts, refusals -------------------------------------------------------


@pytest.mark.parametrize("kind", ["extraction", "embedding"])
def test_a_submission_is_accepted_with_202_and_publishes_only_the_job_id(api, alice, broker, test_db_url, kind) -> None:
    _, paper = upload(api, alice)
    mark_processed(test_db_url, paper)
    response = submit(api, alice, paper, kind)
    assert response.status_code == 202, response.text
    body = response.json()
    assert set(body) == JOB_FIELDS  # no owner, workspace, lease or task fields
    assert (body["kind"], body["status"], body["paper_id"], body["dispatched"], body["stalled"]) == (
        kind, "queued", paper, True, False)
    assert response.headers["Location"] == f"/api/v1/jobs/{body['id']}"
    assert broker.sent == [(kind, uuid.UUID(body["id"]))]
    assert job_rows(test_db_url) == [(uuid.UUID(body["id"]), uuid.UUID(paper), kind, "queued", None, True)]


def test_a_same_kind_resubmit_returns_the_active_job_with_202(api, alice, broker, test_db_url) -> None:
    _, paper = upload(api, alice)
    first = submit(api, alice, paper, "extraction")
    second = submit(api, alice, paper, "extraction")
    assert (first.status_code, second.status_code) == (202, 202)
    assert second.json()["id"] == first.json()["id"] and len(job_rows(test_db_url)) == 1
    assert len(broker.sent) == 1  # not published again (it is not stalled)
    # Still 202 while running (a worker picked it up).
    _db(test_db_url, "UPDATE processing_jobs SET status = 'running', started_at = now(), lease_id = gen_random_uuid(), "
                     "lease_task_id = 'w', lease_expires_at = now() + interval '60 seconds'")
    third = submit(api, alice, paper, "extraction")
    assert (third.status_code, third.json()["status"], third.json()["id"]) == (202, "running", first.json()["id"])


def test_a_stalled_job_is_re_dispatched_by_a_resubmit(api, alice, broker, test_db_url) -> None:
    _, paper = upload(api, alice)
    job_id = submit(api, alice, paper, "extraction").json()["id"]
    _db(test_db_url, "UPDATE processing_jobs SET dispatched_at = NULL, next_attempt_at = now() - interval '1 minute'")
    assert api.get(f"/api/v1/jobs/{job_id}", headers=alice).json()["stalled"] is True
    again = submit(api, alice, paper, "extraction")
    assert (again.status_code, again.json()["id"], again.json()["stalled"], again.json()["dispatched"]) == (
        202, job_id, False, True)
    assert broker.sent == [("extraction", uuid.UUID(job_id))] * 2


@pytest.mark.parametrize(("active", "requested"), [("embedding", "extraction"), ("extraction", "embedding")])
def test_the_other_kind_gets_409_job_conflict(api, alice, broker, test_db_url, active, requested) -> None:
    _, paper = upload(api, alice)
    mark_processed(test_db_url, paper)
    first = submit(api, alice, paper, active).json()
    response = submit(api, alice, paper, requested)
    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "JOB_CONFLICT"
    assert error["details"] == [{"job_id": first["id"], "kind": active, "status": "queued"}]
    assert len(job_rows(test_db_url)) == 1 and len(broker.sent) == 1


def test_paper_level_rules_are_enforced(api, alice, broker, test_db_url) -> None:
    _, paper = upload(api, alice)
    response = submit(api, alice, paper, "embedding")  # uploaded, not processed
    assert (response.status_code, response.json()["error"]["code"]) == (409, "PAPER_NOT_PROCESSED")
    _db(test_db_url, "UPDATE papers SET status = 'processing', extraction_claim_id = gen_random_uuid(), "
                     "updated_at = now() WHERE id = :p", p=uuid.UUID(paper))
    response = submit(api, alice, paper, "extraction")  # a live (sync) extraction claim
    assert (response.status_code, response.json()["error"]["code"]) == (409, "PAPER_BUSY")
    assert job_rows(test_db_url) == [] and broker.sent == []


@pytest.mark.parametrize("kind", ["extraction", "embedding"])
def test_a_sync_embedding_run_blocks_submission_with_409(api, alice, broker, test_db_url, kind) -> None:
    _, paper = upload(api, alice)
    mark_processed(test_db_url, paper)

    async def hold_lock_and_submit() -> Any:
        engine = create_async_engine(test_db_url, poolclass=NullPool)
        try:
            async with engine.connect() as conn:
                await conn.execute(text(LOCK_SQL), {"p": paper})
                await conn.commit()
                response = await asyncio.to_thread(submit, api, alice, paper, kind)
                await conn.execute(text(UNLOCK_SQL), {"p": paper})
                await conn.commit()
                return response
        finally:
            await engine.dispose()

    response = asyncio.run(hold_lock_and_submit())
    assert (response.status_code, response.json()["error"]["code"]) == (409, "EMBEDDING_RUN_ACTIVE")
    assert job_rows(test_db_url) == [] and broker.sent == []


def test_embedding_without_model_files_is_503(monkeypatch, test_db_name, storage_root, test_db_url) -> None:
    broker = FakeDispatcher()
    context, client = _client(monkeypatch, test_db_name, storage_root, model_dir=None, dispatcher=broker)
    try:
        headers = register_and_login(client, "nomodel-jobs@example.com")
        _, paper = upload(client, headers)
        mark_processed(test_db_url, paper)
        response = submit(client, headers, paper, "embedding")
        assert (response.status_code, response.json()["error"]["code"]) == (503, "EMBEDDING_MODEL_UNAVAILABLE")
        assert submit(client, headers, paper, "extraction").status_code == 202  # extraction needs no model
    finally:
        context.__exit__(None, None, None)


# --- ownership and workspace isolation -----------------------------------------------------------------------


def test_another_users_papers_and_jobs_are_invisible(api, alice, bob, broker, test_db_url) -> None:
    _, paper = upload(api, alice)
    job_id = submit(api, alice, paper, "extraction").json()["id"]
    for kind in ("extraction", "embedding"):
        response = submit(api, bob, paper, kind)
        assert (response.status_code, response.json()["error"]["code"]) == (404, "NOT_FOUND")
    assert api.get(f"/api/v1/jobs/{job_id}", headers=bob).status_code == 404
    assert api.get(f"/api/v1/papers/{paper}/jobs", headers=bob).status_code == 404
    assert api.get(f"/api/v1/jobs/{uuid.uuid4()}", headers=alice).status_code == 404
    assert api.post(f"/api/v1/papers/{uuid.uuid4()}/jobs", json={"kind": "extraction"}, headers=alice).status_code == 404
    assert len(job_rows(test_db_url)) == 1 and len(broker.sent) == 1  # bob created and published nothing


def test_listing_is_scoped_to_the_paper_and_its_workspace(api, alice, test_db_url) -> None:
    ws_a, paper_a = upload(api, alice)
    _, paper_b = upload(api, alice)  # another workspace of the same owner
    _, paper_a2 = upload(api, alice, workspace=ws_a)  # another paper in the same workspace
    ids = {p: submit(api, alice, p, "extraction").json()["id"] for p in (paper_a, paper_b, paper_a2)}
    for paper in (paper_a, paper_b, paper_a2):
        page = api.get(f"/api/v1/papers/{paper}/jobs", headers=alice).json()
        assert ([j["id"] for j in page["items"]], page["total"]) == ([ids[paper]], 1)


def test_list_is_newest_first_paginated_and_filterable(api, alice, test_db_url) -> None:
    _, paper = upload(api, alice)
    mark_processed(test_db_url, paper)
    created = []
    for kind in ("extraction", "embedding", "extraction"):
        created.append(submit(api, alice, paper, kind).json()["id"])
        _db(test_db_url, "UPDATE processing_jobs SET status = 'succeeded', finished_at = now() WHERE id = :j",
            j=uuid.UUID(created[-1]))
    page = api.get(f"/api/v1/papers/{paper}/jobs?limit=2", headers=alice).json()
    assert ([j["id"] for j in page["items"]], page["total"], page["limit"]) == (created[::-1][:2], 3, 2)
    page = api.get(f"/api/v1/papers/{paper}/jobs?offset=2", headers=alice).json()
    assert [j["id"] for j in page["items"]] == [created[0]]
    page = api.get(f"/api/v1/papers/{paper}/jobs?kind=embedding", headers=alice).json()
    assert ([j["id"] for j in page["items"]], page["total"]) == ([created[1]], 1)


def test_get_returns_the_persisted_state(api, alice, test_db_url) -> None:
    _, paper = upload(api, alice)
    job_id = submit(api, alice, paper, "extraction").json()["id"]
    _db(test_db_url, "UPDATE processing_jobs SET status = 'failed', started_at = now(), finished_at = now(), "
                     "error_code = 'extraction_failed', result = '{\"failure_code\": \"pdf_corrupted\"}' WHERE id = :j",
        j=uuid.UUID(job_id))
    body = api.get(f"/api/v1/jobs/{job_id}", headers=alice).json()
    assert (body["status"], body["error_code"], body["result"]) == ("failed", "extraction_failed",
                                                                  {"failure_code": "pdf_corrupted"})
    assert body["finished_at"] is not None and set(body) == JOB_FIELDS


# --- dispatch failure and confirmation failure ---------------------------------------------------------------


def test_a_dispatch_failure_is_503_and_frees_the_paper(api, alice, broker, test_db_url) -> None:
    _, paper = upload(api, alice)
    broker.set_failing(True)
    response = submit(api, alice, paper, "extraction")
    assert (response.status_code, response.json()["error"]["code"]) == (503, "BROKER_UNAVAILABLE")
    assert "redis" not in response.text.lower() and "127.0.0.1" not in response.text
    (row,) = job_rows(test_db_url)
    assert row[3:6] == ("failed", "dispatch_failed", False)
    broker.set_failing(False)
    again = submit(api, alice, paper, "extraction")
    assert again.status_code == 202 and again.json()["id"] != str(row[0])


def test_the_real_dispatcher_against_an_unreachable_broker_is_503(monkeypatch, test_db_name, storage_root,
                                                                   test_db_url) -> None:
    """No override: the production dependency builds CeleryJobDispatcher on the closed-port broker URL."""
    context, client = _client(monkeypatch, test_db_name, storage_root, override=False)
    try:
        headers = register_and_login(client, "realbroker@example.com")
        _, paper = upload(client, headers)
        response = submit(client, headers, paper, "extraction")
        assert (response.status_code, response.json()["error"]["code"]) == (503, "BROKER_UNAVAILABLE")
        assert "redis" not in response.text.lower() and "127.0.0.1" not in response.text
        assert job_rows(test_db_url)[0][3:5] == ("failed", "dispatch_failed")
    finally:
        context.__exit__(None, None, None)


def _db_down(*_: Any, **__: Any) -> None:
    raise OperationalError("UPDATE processing_jobs", {}, ConnectionRefusedError("database unavailable (test)"))


def test_a_confirmation_failure_is_202_with_dispatched_false(api, alice, broker, test_db_url, monkeypatch) -> None:
    _, paper = upload(api, alice)
    monkeypatch.setattr(JobRepository, "mark_dispatched", _db_down)
    response = submit(api, alice, paper, "extraction")
    monkeypatch.undo()
    assert response.status_code == 202
    assert (response.json()["status"], response.json()["dispatched"]) == ("queued", False)
    assert broker.sent == [("extraction", uuid.UUID(response.json()["id"]))]
    assert job_rows(test_db_url)[0][3:6] == ("queued", None, False)  # never marked failed


def test_a_database_failure_while_marking_is_503_and_the_job_stays_recoverable(api, alice, broker, test_db_url,
                                                                                monkeypatch) -> None:
    _, paper = upload(api, alice)
    broker.set_failing(True)
    monkeypatch.setattr(JobRepository, "mark_dispatch_failed", _db_down)
    response = submit(api, alice, paper, "extraction")
    monkeypatch.undo()
    assert (response.status_code, response.json()["error"]["code"]) == (503, "BROKER_UNAVAILABLE")
    assert "database unavailable" not in response.text
    assert job_rows(test_db_url)[0][3:6] == ("queued", None, False)


# --- the response mapping after the failed-publish race (persisted state -> HTTP) ----------------------------

_RACE_SETUP = {
    "queued": "UPDATE processing_jobs SET dispatched_at = now() WHERE id = :j",
    "running": "UPDATE processing_jobs SET status = 'running', started_at = now(), lease_id = gen_random_uuid(), "
               "lease_task_id = 'worker', lease_expires_at = now() + interval '60 seconds' WHERE id = :j",
    "succeeded": "UPDATE processing_jobs SET status = 'succeeded', started_at = now(), finished_at = now() WHERE id = :j",
    "failed_other_code": "UPDATE processing_jobs SET status = 'failed', started_at = now(), finished_at = now(), "
                         "error_code = 'model_unavailable' WHERE id = :j",
    "failed_dispatch_failed": "UPDATE processing_jobs SET status = 'failed', finished_at = now(), "
                              "error_code = 'dispatch_failed' WHERE id = :j",
    "deleted": "DELETE FROM papers WHERE id = (SELECT paper_id FROM processing_jobs WHERE id = :j)",
}
# case -> (HTTP status, error code of an error response or None, persisted (status, error_code) or None)
_RACE_EXPECTED = {
    "queued": (202, None, ("queued", None)),
    "running": (202, None, ("running", None)),
    "succeeded": (200, None, ("succeeded", None)),
    "failed_other_code": (200, None, ("failed", "model_unavailable")),
    "failed_dispatch_failed": (503, "BROKER_UNAVAILABLE", ("failed", "dispatch_failed")),
    "deleted": (404, "NOT_FOUND", None),
}


@pytest.mark.parametrize("case", list(_RACE_SETUP))
def test_every_persisted_state_after_the_race_maps_to_its_http_status(
    api, alice, broker, test_db_url, monkeypatch, case
) -> None:
    real_mark = JobRepository.mark_dispatch_failed

    async def job_moved_on_first(self: JobRepository, job_id: uuid.UUID) -> bool:
        await self._session.execute(text(_RACE_SETUP[case]), {"j": job_id})
        return await real_mark(self, job_id)

    _, paper = upload(api, alice)
    mark_processed(test_db_url, paper)
    monkeypatch.setattr(JobRepository, "mark_dispatch_failed", job_moved_on_first)
    broker.set_failing(True)
    response = submit(api, alice, paper, "embedding")
    monkeypatch.undo()

    http_status, error_code, persisted = _RACE_EXPECTED[case]
    assert response.status_code == http_status, response.text
    if error_code is not None:
        assert response.json()["error"]["code"] == error_code
    else:
        body = response.json()
        assert (body["status"], body["error_code"]) == persisted
        if body["status"] in ("succeeded", "failed"):
            # A terminal job is NEVER reported as accepted for execution, although this request created it.
            assert response.status_code != 202 and body["finished_at"] is not None
    rows = _db(test_db_url, "SELECT status, error_code FROM processing_jobs")
    assert rows == ([] if persisted is None else [persisted])


# --- the synchronous endpoints are unchanged ----------------------------------------------------------------


def test_synchronous_endpoints_behave_as_before_alongside_jobs(api, alice, broker, test_db_url) -> None:
    _, paper = upload(api, alice)
    queued = submit(api, alice, paper, "extraction").json()
    # Sync extraction still runs (the queued job does not block it: the sync API ignores jobs, as approved).
    sync = api.post(f"/api/v1/papers/{paper}/extract", headers=alice)
    assert sync.status_code == 200 and sync.json()["status"] == "processed"
    assert set(sync.json()) >= {"paper_id", "status", "paper_status", "page_count", "chunk_count", "structure_source"}
    # Sync embedding status is unchanged and does not load the model.
    status = api.get(f"/api/v1/papers/{paper}/embeddings", headers=alice)
    assert status.status_code == 200 and status.json()["run_in_progress"] is False
    # Sync embedding on an unprocessed paper: the same 409 as before.
    _, other = upload(api, alice)
    refused = api.post(f"/api/v1/papers/{other}/embeddings", headers=alice)
    assert (refused.status_code, refused.json()["error"]["code"]) == (409, "CONFLICT")
    # The job is untouched by the sync calls.
    assert api.get(f"/api/v1/jobs/{queued['id']}", headers=alice).json()["status"] == "queued"
    assert broker.sent == [("extraction", uuid.UUID(queued["id"]))]


def test_openapi_adds_only_the_job_paths(api) -> None:
    paths = api.get("/openapi.json").json()["paths"]
    job_paths = {p: sorted(m for m in paths[p] if m in ("get", "post", "patch", "delete", "put"))
                 for p in paths if p.endswith("/jobs") or p.startswith("/api/v1/jobs")}
    assert job_paths == {"/api/v1/papers/{paper_id}/jobs": ["get", "post"], "/api/v1/jobs/{job_id}": ["get"]}
    assert sorted(paths["/api/v1/papers/{paper_id}/extract"]) == ["post"]
    assert sorted(m for m in paths["/api/v1/papers/{paper_id}/embeddings"]) == ["get", "post"]
    schema = api.get("/openapi.json").json()["components"]["schemas"]["JobRead"]["properties"]
    assert set(schema) == JOB_FIELDS
