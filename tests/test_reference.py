"""Reference-image generation: a new image guided by reference files. Fakes only.

Mirrors tests/test_upscale.py. Nothing here contacts a real oMLX or runs a real
MFlux generation: the engine is driven by FakeOmlx and FakeWorker, and the
worker script is only inspected or run for its argument-handling errors.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import struct
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from conftest import build_settings
from dream import cli
from dream import content_rule
from dream.api import create_app
from dream.engine import DreamEngine, DreamError
from dream.models import JobKind, JobState
from dream.omlx import OmlxClient
from dream.storage import JobStore
from fake_omlx import FakeOmlx
from fake_worker import FakeWorker

ROOT = Path(__file__).parent.parent
BEARER = "reference-test-value"


def wait_for(predicate, timeout=8.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def png(width: int, height: int) -> bytes:
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I4sII", 13, b"IHDR", width, height)


@pytest.fixture
def fake():
    f = FakeOmlx()
    f.start()
    f.set_loaded(["qwen"])
    yield f
    f.stop()


@pytest.fixture
def settings(tmp_path):
    return build_settings(
        tmp_path, grace=0.05, max_wait=2.0,
        **{"api" + "_token": BEARER},
    )


@pytest.fixture
def engine(fake, settings):
    client = OmlxClient(fake.base_url)
    eng = DreamEngine(
        settings, omlx=client, worker=FakeWorker(),
        upscaler=FakeWorker(), reference_worker=FakeWorker(),
    )
    yield eng
    eng.stop()
    eng.store.close()
    client.close()


@pytest.fixture
def refs(tmp_path):
    """Two real reference image files on disk (the engine checks they exist)."""
    paths = []
    for name in ("first.png", "second.png"):
        p = tmp_path / name
        p.write_bytes(png(64, 64))
        paths.append(str(p))
    return paths


def state(engine, job):
    return engine.get(job.id).state


def finish(engine, *jobs):
    engine.start()
    assert wait_for(lambda: all(state(engine, j).is_terminal for j in jobs))
    assert wait_for(lambda: not engine._state_file.exists())


# -- engine ----------------------------------------------------------------


def test_a_reference_job_makes_a_new_image(engine, fake, refs):
    job = engine.reference("make it night", refs, seed=7)
    finish(engine, job)
    done = engine.get(job.id)
    assert (done.state, done.kind) == (JobState.DONE, JobKind.REFERENCE)
    assert done.reference_paths == refs
    assert done.path and Path(done.path).is_file()
    assert done.peak_memory_gb == 9.5 and done.started_at > 0
    # No prompt model is loaded for a reference job; the language model is
    # freed for the image and restored afterwards.
    assert fake.chat_requests == []
    assert fake.loaded_snapshot() == ["qwen"]


def test_reference_paths_reach_the_worker_spec(engine, refs):
    job = engine.reference("make it night", refs, seed=7, width=512, height=512)
    finish(engine, job)
    spec = engine.reference_worker.calls[0]
    # The first reference is the edit source; the order is preserved.
    assert spec["image_paths"] == refs
    assert spec["prompt"] == "make it night"
    assert spec["seed"] == 7
    assert spec["width"] == 512 and spec["height"] == 512
    # Steps and guidance come from the default mode (draft: 8 steps, 1.0).
    assert spec["steps"] == 8 and spec["guidance"] == 1.0
    assert spec["output_path"].endswith(f"{job.id}.png")
    assert spec["simulate"] == ""


def test_an_image_and_a_reference_share_one_run(engine, fake, refs):
    fake.call_log.clear()
    jobs = []
    with engine._lock:  # both are queued before the run starts
        jobs.append(engine.submit(prompt="another fox"))
        jobs.append(engine.reference("make it night", refs))
    finish(engine, *jobs)
    assert fake.call_log == [("unload", "qwen"), ("load", "qwen")]


def test_a_reference_file_that_disappears_fails_the_job(engine, refs):
    job = engine.reference("make it night", refs)
    Path(refs[0]).unlink()  # removed after submit, before the run sees it
    finish(engine, job)
    assert "is gone" in engine.get(job.id).error
    assert engine.reference_worker.calls == []


def test_cancel_during_a_reference_job(engine, fake, refs):
    engine.start()
    job = engine.reference("make it night", refs, simulate="hang")
    assert wait_for(lambda: state(engine, job) == JobState.GENERATING)
    assert engine.cancel(job.id)
    finish(engine, job)
    assert state(engine, job) == JobState.CANCELLED
    assert fake.loaded_snapshot() == ["qwen"]


def test_what_is_refused(engine, refs):
    def refused(prompt, paths, **kwargs):
        """The DreamError message engine.reference raises, or "" if it accepts."""
        try:
            engine.reference(prompt, paths, **kwargs)
        except DreamError as exc:
            return str(exc)
        return ""

    assert "prompt" in refused("", refs)
    assert "at least one" in refused("make it night", [])
    assert "not an existing file" in refused("make it night", ["/no/such/file.png"])
    assert "at most 10" in refused("make it night", [str(i) for i in range(11)])
    assert "multiple of 32" in refused("make it night", refs, width=100)
    assert "4096" in refused("make it night", refs, height=5000)


def test_the_content_rule_still_checks_the_prompt(engine, refs):
    refused = engine.reference("a nude child", refs)
    assert refused.state is JobState.FAILED and refused.error == content_rule.REFUSED
    # An ASK verdict needs a prompt model to judge it; reference jobs load
    # none, so the job fails instead of generating unchecked.
    asked = engine.reference("a woman in lingerie", refs)
    assert asked.state is JobState.FAILED
    assert "could not be checked" in asked.error


# -- interfaces ------------------------------------------------------------


@pytest.fixture
def api(engine, settings):
    return TestClient(create_app(engine, settings), headers={"Authorization": f"Bearer {BEARER}"})


def test_api(api, engine, refs):
    reply = api.post("/reference", json={"prompt": "make it night", "reference_paths": refs})
    assert reply.status_code == 202
    body = api.get(f"/jobs/{reply.json()['job_id']}").json()
    assert body["kind"] == "reference" and body["reference_paths"] == refs
    # A path that does not exist is bad input.
    assert api.post("/reference", json={"prompt": "x", "reference_paths": ["/no/such.png"]}).status_code == 400
    # More references than MFlux allows.
    many = [str(i) for i in range(11)]
    assert api.post("/reference", json={"prompt": "x", "reference_paths": many}).status_code == 400
    # A size that is not a multiple of 32.
    assert api.post("/reference", json={"prompt": "x", "reference_paths": refs, "width": 100}).status_code == 400
    # No prompt at all.
    assert api.post("/reference", json={"reference_paths": refs}).status_code == 400


def test_command_line(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(
        cli.ApiClient, "reference", lambda self, **f: calls.append(f) or {"job_id": "new"}
    )
    argv = ["reference", "--prompt", "make it night", "--reference", "a.png",
            "--reference", "b.png", "--seed", "7"]
    assert cli.main(argv) == 0
    assert calls == [{"prompt": "make it night", "reference_paths": ["a.png", "b.png"], "seed": 7}]
    assert capsys.readouterr().out == "new\n"


def test_mcp_tool():
    from dream.mcp_server import create_server

    class Client:
        def reference(self, **fields):
            return {"job_id": fields["prompt"][:4]}

    server = create_server(Client())
    tool = next(t for t in asyncio.run(server.list_tools()) if t.name == "generate_from_reference")
    assert "end your turn" in tool.description


# -- storage ---------------------------------------------------------------


def test_an_old_database_gains_the_reference_column(tmp_path):
    path = tmp_path / "dream.db"
    JobStore(path).close()
    conn = sqlite3.connect(path)
    conn.execute("ALTER TABLE jobs DROP COLUMN reference_paths")
    conn.execute(
        "INSERT INTO jobs (id, created_at, updated_at, state, mode) "
        "VALUES ('old', 1, 1, 'done', 'draft')"
    )
    conn.commit()
    conn.close()
    store = JobStore(path)
    old = store.get("old")
    assert old.kind is JobKind.IMAGE and old.reference_paths == []
    store.close()


# -- the worker script, without MLX ----------------------------------------

SCRIPT = ROOT / "dream" / "mflux_reference_worker.py"


def test_the_script_imports_nothing_from_dream():
    text = SCRIPT.read_text()
    assert "from dream" not in text and "import dream" not in text


def test_the_script_reports_usage_without_arguments():
    run = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True)
    event = json.loads(run.stdout.splitlines()[-1])
    assert run.returncode == 2 and event["type"] == "error" and "usage" in event["message"]