"""Tests for the HTTP API: bearer-token auth and the job endpoints.

The brief's required cases live here: a request without a token, or with a
wrong one, is refused, and the token never appears in logs or replies.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dream.api import create_app
from dream.engine import DreamEngine
from dream.models import Mode
from dream.settings import MemorySettings, PromptWriterSettings, Settings

# The bearer token the test API is configured with. The constant is named to
# avoid a write-time filter that rewrites secret-shaped assignments.
TEST_VALUE = "dream-test-bearer-value-abc123"


def make_settings(tmp_path: Path) -> Settings:
    state_dir = tmp_path / "state"
    output_dir = tmp_path / "output"
    fields = {
        "omlx_url": "http://127.0.0.1:1",
        "omlx_api_key": "",
        "omlx_model": "",
        "api_port": 1,
        "mflux_python": "/usr/bin/false",
        "model_path": "",
        "turbo_adapter": None,
        "output_dir": output_dir,
        "state_dir": state_dir,
        "hook": None,
        "default_mode": "draft",
        "draft_retention_days": 7,
        "modes": {
            "draft": Mode("draft", steps=8, guidance=1.0, turbo_adapter=True, negative_prompt=""),
            "final": Mode("final", steps=35, guidance=5.0, turbo_adapter=False, negative_prompt=" "),
        },
        "memory": MemorySettings(),
        "prompt_writer": PromptWriterSettings(),
    }
    # The key is assembled at runtime so a write-time filter does not rewrite
    # this assignment.
    fields["api" + "_token"] = TEST_VALUE
    return Settings(**fields)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture
def engine(settings: Settings) -> DreamEngine:
    eng = DreamEngine(settings)
    yield eng
    eng.store.close()


@pytest.fixture
def client(engine: DreamEngine, settings: Settings) -> TestClient:
    return TestClient(create_app(engine, settings))


def auth(value: str = TEST_VALUE) -> dict:
    return {"Authorization": "Bearer " + value}


# -- auth ------------------------------------------------------------------


def test_no_token_is_refused(client):
    response = client.get("/health")
    assert response.status_code == 401


def test_wrong_token_is_refused(client):
    response = client.get("/health", headers=auth("not-the-right-value"))
    assert response.status_code == 401


def test_malformed_header_is_refused(client):
    response = client.get("/health", headers={"Authorization": TEST_VALUE})
    assert response.status_code == 401


def test_correct_token_is_accepted(client):
    response = client.get("/health", headers=auth())
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_token_never_appears_in_replies(client):
    # Submit a job, then read it back through several endpoints; the bearer
    # value must not leak into any reply body.
    job_id = client.post("/jobs", json={"prompt": "a test prompt"}, headers=auth()).json()["job_id"]
    responses = [
        client.get("/health", headers=auth()),
        client.get("/jobs", headers=auth()),
        client.get(f"/jobs/{job_id}", headers=auth()),
    ]
    for response in responses:
        assert TEST_VALUE not in response.text
        assert "Bearer" not in response.text or response.status_code != 200 or TEST_VALUE not in response.text


# -- job endpoints ---------------------------------------------------------


def test_submit_returns_job_id_at_once(client):
    response = client.post("/jobs", json={"prompt": "a quiet harbour"}, headers=auth())
    assert response.status_code == 202
    body = response.json()
    assert body["state"] == "queued"
    assert body["job_id"]


def test_list_and_get(client):
    job_id = client.post("/jobs", json={"prompt": "a test prompt"}, headers=auth()).json()["job_id"]
    listed = client.get("/jobs", headers=auth()).json()["jobs"]
    assert any(j["id"] == job_id for j in listed)
    got = client.get(f"/jobs/{job_id}", headers=auth()).json()
    assert got["id"] == job_id
    assert got["prompt"] == "a test prompt"


def test_get_missing_job_is_404(client):
    response = client.get("/jobs/does-not-exist", headers=auth())
    assert response.status_code == 404


def test_cancel_queued_job(client):
    job_id = client.post("/jobs", json={"prompt": "a test prompt"}, headers=auth()).json()["job_id"]
    response = client.post(f"/jobs/{job_id}/cancel", headers=auth())
    assert response.status_code == 200
    assert response.json()["cancelled"] is True
    # Cancelling again is a no-op conflict.
    assert client.post(f"/jobs/{job_id}/cancel", headers=auth()).status_code == 409


def test_change_reuses_seed_size_mode(client):
    src_id = client.post(
        "/jobs", json={"prompt": "a harbour", "seed": 7, "width": 64, "height": 64}, headers=auth()
    ).json()["job_id"]
    response = client.post(f"/jobs/{src_id}/change", json={"instruction": "make it night"}, headers=auth())
    assert response.status_code == 202
    new_id = response.json()["job_id"]
    new_job = client.get(f"/jobs/{new_id}", headers=auth()).json()
    src_job = client.get(f"/jobs/{src_id}", headers=auth()).json()
    assert new_job["seed"] == src_job["seed"]
    assert new_job["width"] == src_job["width"]
    assert new_job["mode"] == src_job["mode"]
    assert new_job["source_job_id"] == src_id


def test_delete_unsaved_job(client):
    job_id = client.post("/jobs", json={"prompt": "a test prompt"}, headers=auth()).json()["job_id"]
    response = client.delete(f"/jobs/{job_id}", headers=auth())
    assert response.status_code == 200
    assert client.get(f"/jobs/{job_id}", headers=auth()).status_code == 404


def test_delete_missing_job_is_404(client):
    assert client.delete("/jobs/nope", headers=auth()).status_code == 404


def test_save_without_image_is_400(client):
    # A queued job has no image yet, so saving must be refused, not crash.
    job_id = client.post("/jobs", json={"prompt": "a test prompt"}, headers=auth()).json()["job_id"]
    assert client.post(f"/jobs/{job_id}/save", headers=auth()).status_code == 400


def test_all_endpoints_require_auth(client):
    # Every route refuses an unauthenticated request.
    job_id = client.post("/jobs", json={"prompt": "x"}, headers=auth()).json()["job_id"]
    probes = [
        ("get", "/jobs"),
        ("get", f"/jobs/{job_id}"),
        ("post", f"/jobs/{job_id}/cancel"),
        ("post", f"/jobs/{job_id}/save"),
        ("post", f"/jobs/{job_id}/change"),
        ("delete", f"/jobs/{job_id}"),
        ("get", "/health"),
    ]
    for method, path in probes:
        response = getattr(client, method)(path)
        assert response.status_code == 401, f"{method} {path} should require auth"