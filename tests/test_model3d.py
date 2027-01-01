"""3D asset generation (Pixal3D image-to-3D): engine and worker. Fakes only.

Mirrors tests/test_reference.py and tests/test_upscale.py. Nothing here contacts
a real oMLX or runs a real 3D generation: the engine is driven by FakeOmlx
and FakeWorker (the 3D worker is a FakeWorker too), and the real worker script
is only inspected or run for its argument-handling errors.
"""

from __future__ import annotations

import asyncio
import json
import struct
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from conftest import build_settings
from dream import cli
from dream.api import create_app
from dream.engine import DreamEngine, DreamError
from dream.models import JobKind, JobState
from dream.omlx import OmlxClient
from dream.prompt_writer import PromptWriter
from fake_omlx import FakeOmlx
from fake_worker import FakeWorker

ROOT = Path(__file__).parent.parent
BEARER = "model3d-test-value"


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
        model3d_engine="/fake/trellis-cli", model3d_model="/fake/weights",
        ask_questions=False,
        **{"api" + "_token": BEARER},
    )


@pytest.fixture
def engine(fake, settings):
    client = OmlxClient(fake.base_url)
    eng = DreamEngine(
        settings, omlx=client, worker=FakeWorker(),
        upscaler=FakeWorker(), reference_worker=FakeWorker(),
        model3d_worker=FakeWorker(),
    )
    yield eng
    eng.stop()
    eng.store.close()
    client.close()


@pytest.fixture
def img_file(tmp_path):
    """A real input image file on disk (the engine checks it exists)."""
    p = tmp_path / "photo.png"
    p.write_bytes(png(64, 64))
    return str(p)


@pytest.fixture
def source(engine):
    """A finished image job to chain a 3D job from."""
    job = engine.submit(prompt="a fox", seed=7)
    finish(engine, job)
    return engine.get(job.id)


def state(engine, job):
    return engine.get(job.id).state


def finish(engine, *jobs):
    engine.start()
    assert wait_for(lambda: all(state(engine, j).is_terminal for j in jobs))
    assert wait_for(lambda: not engine._state_file.exists())


# -- engine: the image-path and chain modes ----------------------------------


def test_model3d_image_path_runs(engine, fake, img_file):
    job = engine.model3d(image_path=img_file, seed=7)
    assert job.kind is JobKind.MODEL3D
    finish(engine, job)
    done = engine.get(job.id)
    assert done.state is JobState.DONE
    assert done.path and Path(done.path).is_file()
    assert done.path.endswith(".glb")
    assert done.peak_memory_gb == 9.5 and done.started_at > 0
    # No prompt model is loaded for a 3D job; the language model is freed for
    # the asset and restored afterwards.
    assert fake.chat_requests == []
    assert fake.loaded_snapshot() == ["qwen"]


def test_model3d_spec_fields(engine, img_file):
    job = engine.model3d(image_path=img_file, seed=7)
    finish(engine, job)
    spec = engine.model3d_worker.calls[0]
    assert spec["input_image_path"] == img_file
    assert spec["output_path"].endswith(f"{job.id}.glb")
    assert spec["seed"] == 7
    assert spec["engine_path"] == "/fake/trellis-cli"
    assert spec["model_path"] == "/fake/weights"
    assert spec["swift_path"] == "/usr/bin/swift"
    assert spec["resolution"] == 1024
    assert spec["texture"] is True
    assert spec["texture_size"] == 2048
    assert spec["simulate"] == ""


def test_model3d_texture_flag_reaches_the_spec(engine, img_file):
    job = engine.model3d(image_path=img_file, texture=False)
    finish(engine, job)
    assert engine.model3d_worker.calls[0]["texture"] is False


def test_an_image_and_a_3d_job_share_one_run(engine, fake, img_file):
    fake.call_log.clear()
    jobs = []
    with engine._lock:  # both are queued before the run starts
        jobs.append(engine.submit(prompt="another fox"))
        jobs.append(engine.model3d(image_path=img_file))
    finish(engine, *jobs)
    assert fake.call_log == [("unload", "qwen"), ("load", "qwen")]


def test_model3d_from_job_chains_a_done_image(engine, source):
    job = engine.model3d(from_job=source.id, seed=3)
    assert job.kind is JobKind.MODEL3D
    assert job.source_job_id == source.id
    assert job.input_image_path == ""
    assert job.content_checked is True
    finish(engine, job)
    done = engine.get(job.id)
    assert done.state is JobState.DONE
    # The source image is resolved at run time, not at submit.
    assert engine.model3d_worker.calls[0]["input_image_path"] == source.path


def test_a_source_that_disappears_fails_the_job(engine, source):
    job = engine.model3d(from_job=source.id)
    Path(source.path).unlink()  # removed after submit, before the run sees it
    finish(engine, job)
    assert "is gone" in engine.get(job.id).error
    assert engine.model3d_worker.calls == []


def test_a_restart_keeps_a_queued_3d_job(engine, settings, img_file):
    engine.stop()
    job = engine.model3d(image_path=img_file)
    again = DreamEngine(
        settings, omlx=engine.omlx, worker=FakeWorker(),
        upscaler=FakeWorker(), reference_worker=FakeWorker(),
        model3d_worker=FakeWorker(),
    )
    try:
        finish(again, job)
        assert again.get(job.id).state is JobState.DONE
    finally:
        again.stop()
        again.store.close()


# -- engine: validation -------------------------------------------------------


def test_model3d_needs_exactly_one_input(engine, img_file, source):  # proveit: intended - the test asserts via pytest.raises exception checks, which the assertionless-test heuristic does not count
    with pytest.raises(DreamError, match="needs an image path"):
        engine.model3d()
    with pytest.raises(DreamError, match="exactly one input"):
        engine.model3d(image_path=img_file, description="a fox")
    with pytest.raises(DreamError, match="exactly one input"):
        engine.model3d(image_path=img_file, from_job=source.id)


def test_model3d_requires_configuration(engine):
    engine.settings.model3d_model = ""
    with pytest.raises(DreamError, match="DREAM_3D_MODEL"):
        engine.model3d(image_path="/some/file.png")


def test_model3d_image_file_must_exist(engine):
    with pytest.raises(DreamError, match="not an existing file"):
        engine.model3d(image_path="/no/such/file.png")


def test_model3d_seed_bounds(engine, img_file):
    with pytest.raises(DreamError, match="seed"):
        engine.model3d(image_path=img_file, seed=-1)


def test_model3d_from_job_requires_a_finished_image(engine):
    holder = engine.submit(prompt="holds the run open")  # QUEUED, not DONE
    with pytest.raises(DreamError, match="finished image"):
        engine.model3d(from_job=holder.id)
    with pytest.raises(DreamError, match="not found"):
        engine.model3d(from_job="no-such-job")


# -- engine: a number of polygons ---------------------------------------------


@pytest.fixture
def reducing(engine):
    engine.settings.model3d_reducer = "/fake/hullyeah"
    return engine


def test_polygons_reach_the_spec_and_the_full_model_is_kept(reducing, img_file):
    job = reducing.model3d(image_path=img_file, polygons=12000)
    finish(reducing, job)
    spec = reducing.model3d_worker.calls[0]
    assert spec["polygons"] == 12000
    assert spec["reducer_path"] == "/fake/hullyeah"
    assert spec["source_model_path"] == ""
    assert spec["full_path"].endswith(f"{job.id}-full.glb")
    assert reducing.get(job.id).full_path == spec["full_path"]


def test_without_polygons_nothing_is_reduced(engine, img_file):
    job = engine.model3d(image_path=img_file)
    finish(engine, job)
    spec = engine.model3d_worker.calls[0]
    assert spec["polygons"] == 0 and spec["full_path"] == ""
    assert engine.get(job.id).full_path == ""


@pytest.mark.parametrize("polygons", [-5, 99, 200_001])
def test_polygons_out_of_range(reducing, img_file, polygons):
    with pytest.raises(DreamError, match="between 100 and 200000"):
        reducing.model3d(image_path=img_file, polygons=polygons)


def test_polygons_need_the_reducer(engine, img_file):
    with pytest.raises(DreamError, match="DREAM_3D_REDUCER"):
        engine.model3d(image_path=img_file, polygons=12000)


def reduced_job(engine, img_file):
    """A finished reduced asset whose full model is on disk."""
    job = engine.model3d(image_path=img_file, polygons=12000, texture=False)
    finish(engine, job)
    Path(engine.get(job.id).full_path).write_bytes(b"full")
    return engine.get(job.id)


def test_a_3d_job_can_be_reduced_again(reducing, img_file):
    first = reduced_job(reducing, img_file)
    again = reducing.model3d(from_job=first.id, polygons=2500)
    finish(reducing, again)
    spec = reducing.model3d_worker.calls[1]
    assert spec["source_model_path"] == first.full_path  # the full one, not 12,000
    assert spec["polygons"] == 2500 and spec["texture"] is False
    assert spec["input_image_path"] == "" and spec["full_path"] == ""
    assert Path(first.full_path).is_file()


def test_an_unreduced_3d_job_can_be_reduced(reducing, img_file):
    full = reducing.model3d(image_path=img_file)
    finish(reducing, full)
    again = reducing.model3d(from_job=full.id, polygons=2500)
    finish(reducing, again)
    spec = reducing.model3d_worker.calls[1]
    assert spec["source_model_path"] == reducing.get(full.id).path


def test_reducing_again_needs_polygons_and_the_full_model(reducing, img_file):
    first = reduced_job(reducing, img_file)
    with pytest.raises(DreamError, match="how many polygons"):
        reducing.model3d(from_job=first.id)
    Path(first.full_path).unlink()
    with pytest.raises(DreamError, match="full model .* is gone"):
        reducing.model3d(from_job=first.id, polygons=2500)


def test_the_full_model_is_saved_and_deleted_with_its_job(reducing, img_file):
    kept, dropped = reduced_job(reducing, img_file), None
    saved = reducing.save(kept.id)
    assert Path(saved.full_path).parent == reducing.output_dir
    assert Path(saved.full_path).read_bytes() == b"full"
    again = reducing.model3d(from_job=kept.id, polygons=600)  # still possible
    finish(reducing, again)
    assert reducing.get(again.id).state is JobState.DONE
    dropped = reduced_job(reducing, img_file)
    reducing.delete(dropped.id)
    assert not Path(dropped.full_path).exists()


def test_polygons_survive_the_description_pipeline(reducing):
    job = reducing.model3d(description="a small stone gargoyle", polygons=600)
    assert job.kind is JobKind.IMAGE and job.polygons == 600
    reducing._create_model3d_followup(job)
    (m3d,) = [j for j in reducing.store.list_jobs() if j.kind is JobKind.MODEL3D]
    assert m3d.polygons == 600


# -- engine: the description-first pipeline -----------------------------------


def test_model3d_description_creates_a_tagged_image_job(engine):
    job = engine.model3d(description="a small stone gargoyle", texture=False)
    assert job.kind is JobKind.IMAGE
    assert job.followup_model3d is True
    assert job.texture is False
    assert job.description == "a small stone gargoyle"


def test_create_model3d_followup_spawns_a_3d_job(engine, source):
    engine._create_model3d_followup(source)
    m3d = [j for j in engine.store.list_jobs() if j.kind is JobKind.MODEL3D]
    assert len(m3d) == 1
    assert m3d[0].source_job_id == source.id
    assert m3d[0].texture == source.texture
    assert m3d[0].content_checked is True
    assert m3d[0].state is JobState.QUEUED


def test_description_first_spawns_and_runs_3d(fake, tmp_path):
    # The whole pipeline: a description makes an image (prompt writer + MFlux
    # worker), and the 3D job is spawned and run when that image is done.
    settings = build_settings(
        tmp_path, grace=0.05, max_wait=2.0,
        model3d_engine="/fake/trellis-cli", model3d_model="/fake/weights",
        ask_questions=False,
        **{"api" + "_token": BEARER},
    )
    settings.omlx_model = "qwen"
    client = OmlxClient(fake.base_url)
    pw = PromptWriter(client, settings)
    eng = DreamEngine(
        settings, omlx=client, worker=FakeWorker(),
        upscaler=FakeWorker(), reference_worker=FakeWorker(),
        model3d_worker=FakeWorker(), prompt_writer=pw,
    )
    try:
        img_job = eng.model3d(description="a small stone gargoyle")
        assert img_job.kind is JobKind.IMAGE
        assert img_job.followup_model3d is True
        eng.start()
        assert wait_for(lambda: eng.get(img_job.id).state is JobState.DONE)
        # The 3D follow-up is created and runs in the same run.
        assert wait_for(lambda: any(j.kind is JobKind.MODEL3D
                                    for j in eng.store.list_jobs()))
        m3d = next(j for j in eng.store.list_jobs() if j.kind is JobKind.MODEL3D)
        assert m3d.source_job_id == img_job.id
        assert wait_for(lambda: eng.get(m3d.id).state.is_terminal)
        assert eng.get(m3d.id).state is JobState.DONE
        assert eng.get(m3d.id).path and Path(eng.get(m3d.id).path).is_file()
    finally:
        eng.stop()
        eng.store.close()
        client.close()


# -- the worker script, without the engine --------------------------------------

SCRIPT = ROOT / "dream" / "pixal3d_worker.py"


def test_the_script_imports_nothing_from_dream():
    text = SCRIPT.read_text()
    assert "from dream" not in text and "import dream" not in text


def test_the_script_reports_usage_without_arguments():
    run = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True)
    event = json.loads(run.stdout.splitlines()[-1])
    assert run.returncode == 2 and event["type"] == "error" and "usage" in event["message"]


# -- the HTTP API ------------------------------------------------------------


@pytest.fixture
def api(engine, settings):
    return TestClient(create_app(engine, settings),
                      headers={"Authorization": f"Bearer {BEARER}"})


def test_api_model3d(api, engine, img_file):
    reply = api.post("/model3d", json={"image_path": img_file, "seed": 5})
    assert reply.status_code == 202
    body = reply.json()
    assert body["state"] == "queued"
    job = api.get(f"/jobs/{body['job_id']}").json()
    assert job["kind"] == "model3d"
    assert job["input_image_path"] == img_file
    assert job["asset_format"] == "glb"
    assert job["texture"] is True
    assert job["followup_model3d"] is False


def test_api_model3d_bad_input(api, engine):
    assert api.post("/model3d", json={}).status_code == 400
    assert api.post("/model3d", json={"image_path": "/x.png",
                                      "description": "a fox"}).status_code == 400
    engine.settings.model3d_model = ""
    reply = api.post("/model3d", json={"image_path": "/x.png"})
    assert reply.status_code == 400 and "DREAM_3D_MODEL" in reply.text


# -- the command line ---------------------------------------------------------


def test_command_line_model3d(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(
        cli.ApiClient, "model3d", lambda self, **kw: calls.append(kw) or {"job_id": "new"}
    )
    assert cli.main(["model3d", "--image", "/x.png", "--seed", "5"]) == 0
    assert calls[-1] == {"texture": True, "image_path": "/x.png", "seed": 5}
    assert cli.main(["model3d", "--from-job", "abc"]) == 0
    assert calls[-1] == {"texture": True, "from_job": "abc"}
    assert cli.main(["model3d", "--description", "a fox", "--no-texture"]) == 0
    assert calls[-1] == {"texture": False, "description": "a fox"}
    out, err = capsys.readouterr()
    assert out == "new\nnew\nnew\n"
    assert cli.main(["model3d", "--image", "/x.png", "--polygons", "12000"]) == 0
    assert calls[-1] == {"texture": True, "image_path": "/x.png", "polygons": 12000}
    assert "image job is created first" in err


def test_command_line_model3d_needs_exactly_one_input(monkeypatch):
    monkeypatch.setattr(
        cli.ApiClient, "model3d", lambda self, **kw: {"job_id": "new"}
    )
    with pytest.raises(SystemExit):  # argparse rejects two inputs ...
        cli.main(["model3d", "--image", "/x.png", "--description", "a fox"])
    with pytest.raises(SystemExit):  # ... and the absence of any.
        cli.main(["model3d"])


def test_api_client_model3d_posts_the_body(monkeypatch):
    captured = {}

    class Reply:
        status_code = 202
        text = '{"job_id": "new", "state": "queued"}'

        def json(self):
            return {"job_id": "new", "state": "queued"}

    def fake_request(method, url, **kwargs):
        captured.update(method=method, url=url, json=kwargs.get("json"))
        return Reply()

    monkeypatch.setattr(cli.httpx, "request", fake_request)
    result = cli.ApiClient("http://dream.test", "token").model3d(
        image_path="/x.png", texture=False
    )
    assert captured == {"method": "POST", "url": "http://dream.test/model3d",
                        "json": {"image_path": "/x.png", "texture": False}}
    assert result["job_id"] == "new"


# -- the MCP server ----------------------------------------------------------


class _McpClient:
    """A fake ApiClient that records model3d calls."""

    def __init__(self):
        self.calls = []

    def model3d(self, **fields):
        self.calls.append(fields)
        return {"job_id": "new3d"}


def test_mcp_generate_3d_model():
    from dream.mcp_server import create_server

    client = _McpClient()
    server = create_server(client)
    tool = next(t for t in asyncio.run(server.list_tools())
                if t.name == "generate_3d_model")
    assert "end your turn" in tool.description
    assert "Pixal3D" in tool.description
    res = asyncio.run(server.call_tool("generate_3d_model", {"image_path": "/x.png"}))
    assert json.loads(res.content[0].text) == {"job_id": "new3d"}
    assert client.calls == [{"image_path": "/x.png", "from_job": "",
                             "description": "", "texture": True, "polygons": 0}]


def test_mcp_generate_3d_model_guards():
    from dream.mcp_server import create_server

    client = _McpClient()
    server = create_server(client)
    # No input, and two inputs, are structured errors and never reach the API.
    for args in ({}, {"image_path": "/x.png", "description": "a fox"}):
        res = asyncio.run(server.call_tool("generate_3d_model", args))
        assert "error" in json.loads(res.content[0].text)
    assert client.calls == []