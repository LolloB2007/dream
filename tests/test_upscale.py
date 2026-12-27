"""Issue #3: larger versions of images that Dream made. Fakes only."""

from __future__ import annotations

import asyncio
import importlib.util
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
from dream.api import create_app
from dream.engine import DreamEngine, DreamError, JobNotFound
from dream.models import JobKind, JobState
from dream.omlx import OmlxClient
from dream.settings import load_settings
from dream.storage import JobStore
from dream.worker import WorkerLauncher
from fake_omlx import FakeOmlx
from fake_worker import FakeWorker

ROOT = Path(__file__).parent.parent
BEARER = "upscale-test-value"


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
        tmp_path, grace=0.05, max_wait=2.0, upscale_model="/models/seedvr2",
        **{"api" + "_token": BEARER},
    )


@pytest.fixture
def engine(fake, settings):
    client = OmlxClient(fake.base_url)
    eng = DreamEngine(settings, omlx=client, worker=FakeWorker(), upscaler=FakeWorker())
    yield eng
    eng.stop()
    eng.store.close()
    client.close()


def state(engine, job):
    return engine.get(job.id).state


def finish(engine, *jobs):
    engine.start()
    assert wait_for(lambda: all(state(engine, j).is_terminal for j in jobs))
    assert wait_for(lambda: not engine._state_file.exists())


@pytest.fixture
def source(engine):
    job = engine.submit(prompt="a fox", seed=7)
    finish(engine, job)
    return engine.get(job.id)


# -- engine ----------------------------------------------------------------


def test_upscale_makes_a_new_job_and_keeps_the_original(engine, fake, source):
    before = Path(source.path).read_bytes()
    job = engine.upscale(source.id)
    finish(engine, job)
    done = engine.get(job.id)
    assert (done.state, done.kind, done.factor) == (JobState.DONE, JobKind.UPSCALE, 2)
    assert (done.source_job_id, done.width, done.height) == (source.id, 2048, 2048)
    assert done.path != source.path and Path(source.path).read_bytes() == before
    assert engine.upscaler.calls == [{
        "source_path": source.path, "factor": 2, "seed": 7, "model_path": "/models/seedvr2",
        "output_path": done.path, "simulate": "",
    }]
    assert done.peak_memory_gb == 9.5 and done.started_at > 0
    assert fake.loaded_snapshot() == ["qwen"] and fake.chat_requests == []


def test_an_image_and_an_upscale_share_one_run(engine, fake, source):
    fake.call_log.clear()
    jobs = []
    with engine._lock:  # both are queued before the run starts
        jobs.append(engine.submit(prompt="another fox"))
        jobs.append(engine.upscale(source.id))
    finish(engine, *jobs)
    assert fake.call_log == [("unload", "qwen"), ("load", "qwen")]


def test_a_saved_image_can_be_upscaled_even_if_saved_while_queued(engine, source):
    holder = engine.submit(prompt="holds the run open", simulate="hang")
    assert wait_for(lambda: state(engine, holder) == JobState.GENERATING)
    job = engine.upscale(source.id)
    saved = engine.save(source.id)
    engine.cancel(holder.id)
    finish(engine, job)
    assert engine.upscaler.calls[0]["source_path"] == saved.path
    assert state(engine, job) == JobState.DONE


def test_a_source_that_disappears_fails_the_job(engine, source):
    holder = engine.submit(prompt="holds the run open", simulate="hang")
    assert wait_for(lambda: state(engine, holder) == JobState.GENERATING)
    job = engine.upscale(source.id)
    engine.delete(source.id)
    engine.cancel(holder.id)
    finish(engine, job)
    assert "is gone" in engine.get(job.id).error and engine.upscaler.calls == []


def test_what_cannot_be_upscaled(engine, source):
    with pytest.raises(JobNotFound):
        engine.upscale("nope")
    for factor in (0, 1, 5, -2):
        with pytest.raises(DreamError, match="factor"):
            engine.upscale(source.id, factor)
    Path(source.path).write_bytes(png(1360, 768))
    assert engine.upscale(source.id, 3).width == 4080
    with pytest.raises(DreamError, match="4096"):
        engine.upscale(source.id, 4)
    Path(source.path).unlink()
    with pytest.raises(DreamError, match="gone"):
        engine.upscale(source.id)
    engine.settings.upscale_model = ""
    with pytest.raises(DreamError, match="DREAM_UPSCALE_MODEL"):
        engine.upscale(source.id)


def test_an_unfinished_job_and_a_change_are_refused(engine, source):
    holder = engine.submit(prompt="holds the run open", simulate="hang")
    with pytest.raises(DreamError, match="only a finished image"):
        engine.upscale(holder.id)
    job = engine.upscale(source.id)
    with pytest.raises(DreamError, match=source.id):
        engine.change(job.id, "make it night")


def test_cancel_during_an_upscale(engine, fake, source):
    job = engine.upscale(source.id, simulate="hang")
    assert wait_for(lambda: state(engine, job) == JobState.GENERATING)
    assert engine.cancel(job.id)
    finish(engine, job)
    assert state(engine, job) == JobState.CANCELLED and fake.loaded_snapshot() == ["qwen"]


def test_a_restart_keeps_a_queued_upscale(engine, settings, source):
    engine.stop()
    job = engine.upscale(source.id, 3)
    again = DreamEngine(settings, omlx=engine.omlx, worker=FakeWorker(), upscaler=FakeWorker())
    try:
        finish(again, job)
        assert again.get(job.id).factor == 3 and state(again, job) == JobState.DONE
    finally:
        again.stop()
        again.store.close()


@pytest.mark.parametrize("name", ["mflux_worker.py", "mflux_upscale_worker.py"])
def test_crash_recovery_kills_either_worker(tmp_path, settings, name):
    script = tmp_path / name
    script.write_text("import time; time.sleep(60)")
    orphan = subprocess.Popen([sys.executable, str(script)])
    settings.state_dir.mkdir(parents=True)
    (settings.state_dir / "state.json").write_text(json.dumps(
        {"run_active": True, "recorded_models": [], "worker_pid": orphan.pid}
    ))
    DreamEngine(settings).store.close()
    assert orphan.wait(timeout=5) != 0


def test_a_database_of_the_first_release(tmp_path):
    path = tmp_path / "dream.db"
    JobStore(path).close()
    conn = sqlite3.connect(path)
    for column in ("content_checked", "kind", "factor", "started_at", "peak_memory_gb"):
        conn.execute(f"ALTER TABLE jobs DROP COLUMN {column}")
    conn.execute(
        "INSERT INTO jobs (id, created_at, updated_at, state, mode) VALUES ('old', 1, 1, 'done', 'draft')"
    )
    conn.commit()
    conn.close()
    store = JobStore(path)
    old = store.get("old")
    assert old.kind is JobKind.IMAGE and old.factor == 0
    store.close()


# -- the launcher ----------------------------------------------------------


def launch(tmp_path, body, **options):
    script = tmp_path / "worker.py"
    script.write_text(body)
    return WorkerLauncher(sys.executable, worker_script=script, **options)


def test_a_worker_that_ignores_sigterm_is_killed(tmp_path):
    launcher = launch(
        tmp_path,
        "import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "print('{\"type\": \"progress\", \"step\": 1}', flush=True)\ntime.sleep(60)\n",
        kill_after=0.3,
    )
    started = time.time()
    result = launcher.run({}, on_progress=lambda _event: launcher.request_cancel())
    assert result.cancelled and time.time() - started < 10


def test_a_cancel_just_before_the_process_starts_is_not_lost(tmp_path):
    launcher = launch(tmp_path, "import time\ntime.sleep(60)\n")
    launcher.request_cancel()
    started = time.time()
    assert launcher.run({}).cancelled and time.time() - started < 10


# -- interfaces ------------------------------------------------------------


@pytest.fixture
def api(engine, settings):
    return TestClient(create_app(engine, settings), headers={"Authorization": f"Bearer {BEARER}"})


def test_api(api, engine, source):
    reply = api.post(f"/jobs/{source.id}/upscale", json={"factor": 3})
    assert reply.status_code == 202
    body = api.get(f"/jobs/{reply.json()['job_id']}").json()
    assert (body["kind"], body["factor"], body["source_job_id"]) == ("upscale", 3, source.id)
    assert api.post(f"/jobs/{source.id}/upscale").status_code == 202
    assert api.post("/jobs/nope/upscale").status_code == 404
    assert api.post(f"/jobs/{source.id}/upscale", json={"factor": 9}).status_code == 400
    engine.settings.upscale_model = ""
    reply = api.post(f"/jobs/{source.id}/upscale")
    assert reply.status_code == 400 and "DREAM_UPSCALE_MODEL" in reply.text


def test_command_line(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(
        cli.ApiClient, "upscale", lambda self, *a: calls.append(a) or {"job_id": "new"}
    )
    assert cli.main(["upscale", "abc", "--factor", "3"]) == 0
    assert calls == [("abc", 3)] and capsys.readouterr().out == "new\n"


def test_progress_without_steps_shows_the_running_time():
    job = {"state": "generating", "total_steps": 0, "started_at": time.time() - 42}
    assert cli._progress(job) in ("running for 42s", "running for 43s")
    assert cli._progress({"state": "queued", "total_steps": 0, "started_at": 0.0}) == ""
    assert cli._progress(
        {"state": "generating", "step": 2, "total_steps": 8, "eta_seconds": 30.0}
    ) == "step 2/8  ~30s left"


def test_mcp_tool():
    from dream.mcp_server import create_server

    class Client:
        def upscale(self, job_id, factor):
            return {"job_id": f"{job_id}-{factor}"}

    server = create_server(Client())
    tool = next(t for t in asyncio.run(server.list_tools()) if t.name == "upscale_image")
    assert "end your turn" in tool.description


def test_setting(tmp_path, monkeypatch):
    for key in ("DREAM_UPSCALE_MODEL", "DREAM_CONFIG"):
        monkeypatch.delenv(key, raising=False)
    env = tmp_path / ".env"
    base = "\n".join(
        f"{k}=x" for k in ("DREAM_OMLX_URL", "DREAM_API_TOKEN", "DREAM_MFLUX_PYTHON",
                           "DREAM_MODEL_PATH", "DREAM_OUTPUT_DIR")
    )
    env.write_text(base)
    assert load_settings(env, ROOT / "config.toml").upscale_model == ""
    env.write_text(base + "\nDREAM_UPSCALE_MODEL=/models/seedvr2\n")
    assert load_settings(env, ROOT / "config.toml").upscale_model == "/models/seedvr2"
    assert "DREAM_UPSCALE_MODEL" in (ROOT / ".env.example").read_text()
    assert "DREAM_UPSCALE_MODEL" in (ROOT / "README.md").read_text()


# -- the worker script, without MLX ----------------------------------------

SCRIPT = ROOT / "dream" / "mflux_upscale_worker.py"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("upscale_worker", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_script_imports_nothing_from_dream():
    text = SCRIPT.read_text()
    assert "from dream" not in text and "import dream" not in text


def test_weights_must_match_exactly(script):
    model = {"a": (2, 3), "b": (4,)}
    assert script.check_weights("vae", {"a": [2, 3], "b": [4]}, model) == 2
    for shapes, word in (
        ({"a": (2, 3)}, "missing"),
        ({"a": (2, 3), "b": (4,), "c": (1,)}, "unknown"),
        ({"a": (3, 2), "b": (4,)}, "another shape"),
    ):
        with pytest.raises(RuntimeError, match=word):
            script.check_weights("vae", shapes, model)


def test_target_size_and_version(script):
    assert script.target_size(1360, 768, 2) == (2720, 1536)
    with pytest.raises(RuntimeError, match="odd"):
        script.target_size(1023, 768, 3)
    script.check_mflux_version("0.25.0")
    script.check_mflux_version("1.0")
    with pytest.raises(RuntimeError, match="too old"):
        script.check_mflux_version("0.24.9")


def test_a_result_must_look_like_its_source(script):
    source = [(200, 180, 160)] * 256
    script.check_result(source, [(190, 185, 150)] * 256)
    with pytest.raises(RuntimeError, match="does not look like"):
        script.check_result(source, [(0, 0, 0)] * 256)
    with pytest.raises(RuntimeError, match="does not look like"):  # one black tile
        script.check_result(source, [(0, 0, 0)] + source[1:])


def test_a_wrong_folder_is_a_clear_error(tmp_path):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({
        "source_path": "x", "factor": 2, "model_path": str(tmp_path), "output_path": "y"
    }))
    run = subprocess.run([sys.executable, str(SCRIPT), str(spec)], capture_output=True, text=True)
    event = json.loads(run.stdout.splitlines()[-1])
    assert run.returncode == 1 and event["type"] == "error" and "config.json" in event["message"]
