"""Clean-shutdown-during-an-image tests — issue #1, item 2.

Two layers are covered:

* the ASGI lifespan wiring, in-process, with ``FakeOmlx`` and ``FakeWorker``
  (exiting a ``TestClient`` context runs the lifespan shutdown);
* the real thing: ``python -m dream serve`` as a subprocess pointed at
  ``FakeOmlx`` and a fake worker script, terminated with SIGTERM mid-image.

Nothing ever contacts a real oMLX server and no real image is generated.
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dream.api import create_app
from dream.cli import ApiClient
from dream.engine import DreamEngine
from dream.models import JobState
from dream.omlx import OmlxClient
from dream.settings import Settings
from conftest import build_settings
from fake_omlx import FakeOmlx
from fake_worker import FakeWorker


# -- helpers ---------------------------------------------------------------


class _NoJob:
    state = JobState.QUEUED


def wait_for(predicate, timeout: float = 10.0) -> bool:
    """Poll ``predicate`` until it is true or the timeout expires."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _api_up(client: ApiClient) -> bool:
    try:
        return client.health().get("status") == "ok"
    except Exception:
        return False


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


@pytest.fixture
def fake():
    f = FakeOmlx()
    f.start()
    yield f
    f.stop()


# -- lifespan shutdown (in-process) ----------------------------------------


def test_lifespan_shutdown_stops_worker_and_restores_models(fake, tmp_path):
    # Exiting the TestClient context runs the ASGI lifespan shutdown, which
    # must call engine.stop(): the worker is cancelled, the job ends
    # cancelled, the recorded models are loaded again and state.json cleared.
    # Before the fix nothing called engine.stop(), so the worker kept hanging
    # and the models were never restored.
    client = OmlxClient(fake.base_url)
    fake.set_loaded(["chat-model"])
    settings: Settings = build_settings(tmp_path, grace=0.05, max_wait=0.5)
    settings.omlx_model = "chat-model"
    worker = FakeWorker(hang_timeout=10.0)
    engine = DreamEngine(settings, omlx=client, worker=worker)
    try:
        engine.start()
        job = engine.submit(prompt="a prompt that hangs during shutdown", simulate="hang")
        assert wait_for(lambda: (engine.get(job.id) or _NoJob()).state == JobState.GENERATING)

        app = create_app(engine, settings)
        with TestClient(app):
            pass  # leaving the context runs the lifespan shutdown

        got = engine.get(job.id)
        assert got is not None and got.state == JobState.CANCELLED
        assert fake.loaded_snapshot() == ["chat-model"]
        assert not engine._state_file.exists()
    finally:
        engine.stop()
        engine.store.close()
        client.close()


# -- real signal handling (subprocess) ------------------------------------


# A fake worker that records its pid (so the test can prove it is gone) and
# then hangs until it is terminated. It must not import anything from dream.
WORKER_SCRIPT = """
import os, time
pidfile = os.environ.get("DREAM_TEST_WORKER_PIDFILE", "")
if pidfile:
    with open(pidfile, "w") as f:
        f.write(str(os.getpid()))
time.sleep(60)
"""

CONFIG_TOML = """
[modes.draft]
steps = 8
guidance = 1.0
turbo_adapter = true
negative_prompt = ""
"""


def test_real_sigterm_stops_worker_and_restores_models(fake, tmp_path):
    # Start `python -m dream serve` pointed at FakeOmlx and a fake worker
    # script, submit a job, send SIGTERM while the image runs, and assert the
    # worker process is gone, the recorded model is loaded again, and the serve
    # process has exited.
    port = _free_port()
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    config_path = tmp_path / "config.toml"
    config_path.write_text(CONFIG_TOML)
    worker_script = tmp_path / "fake_worker.py"
    worker_script.write_text(WORKER_SCRIPT)
    pid_file = tmp_path / "worker_pid.txt"

    fake.set_loaded(["chat-model"])
    env = os.environ.copy()
    env.update(
        {
            "DREAM_OMLX_URL": fake.base_url,
            "DREAM_API_TOKEN": "test-token",
            "DREAM_MFLUX_PYTHON": sys.executable,
            "DREAM_MODEL_PATH": str(tmp_path / "model"),
            "DREAM_OUTPUT_DIR": str(output_dir),
            "DREAM_STATE_DIR": str(state_dir),
            "DREAM_API_PORT": str(port),
            "DREAM_WORKER_SCRIPT": str(worker_script),
            "DREAM_TEST_WORKER_PIDFILE": str(pid_file),
            "DREAM_CONFIG": str(config_path),
            "DREAM_ENV_FILE": str(tmp_path / "nonexistent.env"),
        }
    )
    out_log = tmp_path / "serve_out.log"
    err_log = tmp_path / "serve_err.log"
    with out_log.open("w") as out_f, err_log.open("w") as err_f:
        proc = subprocess.Popen(
            [sys.executable, "-m", "dream", "serve"],
            stdout=out_f,
            stderr=err_f,
            stdin=subprocess.DEVNULL,
            env=env,
        )
        try:
            client = ApiClient(f"http://127.0.0.1:{port}", "test-token")
            assert wait_for(lambda: _api_up(client), timeout=25.0), (
                "serve did not come up:\n" + err_log.read_text()
            )
            job_id = client.submit(prompt="a prompt that hangs during shutdown")["job_id"]
            assert wait_for(lambda: client.get(job_id)["state"] == "generating", timeout=25.0)
            # The worker subprocess is up (it wrote its pid).
            assert wait_for(lambda: pid_file.exists(), timeout=25.0)
            worker_pid = int(pid_file.read_text().strip())

            # SIGTERM while the image runs.
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=60.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                pytest.fail("serve did not exit after SIGTERM:\n" + err_log.read_text())

            # The worker process is gone.
            assert wait_for(lambda: not _pid_alive(worker_pid), timeout=15.0), (
                "the image worker was left running"
            )
            # The recorded model is loaded again.
            assert fake.loaded_snapshot() == ["chat-model"]
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)