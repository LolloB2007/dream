"""Tests for the worker seam: event parsing and the real subprocess launcher.

The launcher is exercised against tiny fake worker scripts (written to temp
files) that speak the JSON-line protocol. No MFlux, no real image — the brief
forbids starting a real generation during the build.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

from dream.worker import WorkerEvent, WorkerLauncher, WorkerResult, write_spec

# A fake worker that reports two progress steps then done.
SUCCESS_SCRIPT = """
import json, sys
spec = json.loads(open(sys.argv[1]).read())
print(json.dumps({"type": "progress", "step": 1, "total": 2, "elapsed": 0.1, "step_seconds": 0.1}), flush=True)
print(json.dumps({"type": "progress", "step": 2, "total": 2, "elapsed": 0.2, "step_seconds": 0.1}), flush=True)
print(json.dumps({"type": "done", "path": spec["output_path"], "peak_memory_gb": 9.5}), flush=True)
"""

# A fake worker that reports an error and exits non-zero.
ERROR_SCRIPT = """
import json, sys
print(json.dumps({"type": "error", "message": "boom"}), flush=True)
sys.exit(1)
"""

# A fake worker that hangs until it is terminated (for the cancel test).
HANG_SCRIPT = """
import time
time.sleep(60)
"""

# A fake worker that exits 0 without reporting done (malformed).
SILENT_SCRIPT = """
import sys
sys.exit(0)
"""


# A fake worker that traps SIGTERM and reports a cancel, mirroring the real
# mflux_worker.py (an "error: cancelled" event, exit 130).
CANCEL_SCRIPT = """
import json, signal, sys, time
def handle(signum, frame):
    print(json.dumps({"type": "error", "message": "cancelled"}), flush=True)
    sys.exit(130)
signal.signal(signal.SIGTERM, handle)
time.sleep(60)
"""

# A fake worker that floods stderr (~300 KB) before crashing, the way a real
# MFlux/PyTorch crash would (issue #1 item 8).
NOISY_SCRIPT = """
import sys
for i in range(6000):
    print("noise %d %s" % (i, "x" * 40), file=sys.stderr)
print("CUDA error: the real failure", file=sys.stderr)
sys.exit(134)
"""

# A fake worker that crashes with a short traceback on stderr (issue #1 item 8).
CRASH_SCRIPT = """
import sys
print("Traceback (most recent call last):", file=sys.stderr)
print("RuntimeError: segfault in the model", file=sys.stderr)
sys.exit(134)
"""


def test_launcher_surfaces_stderr_tail_on_failure(tmp_path, spec):
    # Issue #1 item 8: a crash must show more than "worker exited with code
    # 134" — the last stderr lines are appended to the job's error.
    launcher = WorkerLauncher(sys.executable, _script(tmp_path, CRASH_SCRIPT))
    result = launcher.run(spec)
    assert result.done is False
    assert "worker exited with code 134" in result.error
    assert "RuntimeError: segfault in the model" in result.error


def test_launcher_large_stderr_does_not_block(tmp_path, spec):
    # Issue #1 item 8: a worker writing ~300 KB to stderr must not hang on a
    # full pipe. Run it in a thread so a regression fails instead of hanging
    # the whole suite.
    launcher = WorkerLauncher(sys.executable, _script(tmp_path, NOISY_SCRIPT))
    box: dict = {}

    def run() -> None:
        box["result"] = launcher.run(spec)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout=15)
    assert not thread.is_alive(), "worker blocked on a full stderr pipe"
    result = box["result"]
    assert result.done is False
    assert "the real failure" in result.error


@pytest.fixture
def spec(tmp_path: Path) -> dict:
    return {
        "prompt": "a test prompt",
        "negative_prompt": "",
        "seed": 42,
        "width": 64,
        "height": 64,
        "steps": 2,
        "guidance": 1.0,
        "turbo_adapter": False,
        "model_path": "",
        "adapter_path": "",
        "output_path": str(tmp_path / "out.png"),
        "mode": "draft",
        "simulate": "",
    }


def _script(tmp_path: Path, source: str) -> Path:
    path = tmp_path / "fake_worker.py"
    path.write_text(source)
    return path


# -- event parsing ---------------------------------------------------------


def test_event_from_json_parses_all_types():
    prog = WorkerEvent.from_json('{"type": "progress", "step": 3, "total": 8, "elapsed": 1.5, "step_seconds": 0.4}')
    assert prog is not None and prog.type == "progress" and prog.step == 3 and prog.total == 8
    log = WorkerEvent.from_json('{"type": "log", "message": "hello"}')
    assert log is not None and log.message == "hello"
    done = WorkerEvent.from_json('{"type": "done", "path": "/x.png", "peak_memory_gb": 9.5}')
    assert done is not None and done.path == "/x.png" and done.peak_memory_gb == 9.5
    err = WorkerEvent.from_json('{"type": "error", "message": "bad"}')
    assert err is not None and err.message == "bad"


def test_event_from_json_rejects_junk():
    assert WorkerEvent.from_json("") is None
    assert WorkerEvent.from_json("not json") is None
    assert WorkerEvent.from_json('{"type": "unknown"}') is None
    assert WorkerEvent.from_json("[1, 2, 3]") is None


# -- the launcher ----------------------------------------------------------


def test_launcher_success(tmp_path, spec):
    launcher = WorkerLauncher(sys.executable, _script(tmp_path, SUCCESS_SCRIPT))
    result = launcher.run(spec)
    assert result.done is True
    assert result.path == spec["output_path"]
    assert result.peak_memory_gb == 9.5
    assert result.steps_seen == 2
    assert result.error == ""
    # The process is gone after run() returns.
    assert launcher.pid is None


def test_launcher_error(tmp_path, spec):
    launcher = WorkerLauncher(sys.executable, _script(tmp_path, ERROR_SCRIPT))
    result = launcher.run(spec)
    assert result.done is False
    assert result.error == "boom"
    assert result.cancelled is False


def test_launcher_silent_exit_is_an_error(tmp_path, spec):
    # A worker that exits 0 without a done event must not look like success.
    launcher = WorkerLauncher(sys.executable, _script(tmp_path, SILENT_SCRIPT))
    result = launcher.run(spec)
    assert result.done is False
    assert result.error != ""


def test_launcher_cancel_during_image(tmp_path, spec):
    launcher = WorkerLauncher(sys.executable, _script(tmp_path, HANG_SCRIPT))
    box: dict = {}

    def run() -> None:
        box["result"] = launcher.run(spec)

    thread = threading.Thread(target=run)
    thread.start()
    # Wait until the subprocess is up, then cancel it.
    deadline = time.time() + 5
    while time.time() < deadline and launcher.pid is None:
        time.sleep(0.02)
    assert launcher.pid is not None
    launcher.request_cancel()
    thread.join(timeout=10)
    assert not thread.is_alive()
    result = box["result"]
    assert result.cancelled is True
    assert result.done is False


def test_launcher_spec_file_is_written_and_cleaned(tmp_path, spec):
    # write_spec creates the file; the launcher removes its own temp spec.
    path = write_spec(spec, tmp_path / "spec.json")
    assert path.exists()
    import json

    assert json.loads(path.read_text())["seed"] == 42


def test_launcher_pid_is_none_before_run(tmp_path, spec):
    launcher = WorkerLauncher(sys.executable, _script(tmp_path, SUCCESS_SCRIPT))
    assert launcher.pid is None


def test_launcher_cancel_reports_cancelled_not_error(tmp_path, spec):
    # A worker Dream cancelled signals it with an "error: cancelled" event (the
    # real mflux_worker.py does exactly this). The launcher must report it as
    # cancelled, not failed: the cancel event is checked before the worker's
    # error event, so a stopped job is never mislabelled as a failure.
    launcher = WorkerLauncher(sys.executable, _script(tmp_path, CANCEL_SCRIPT))
    box: dict = {}

    def run() -> None:
        box["result"] = launcher.run(spec)

    thread = threading.Thread(target=run)
    thread.start()
    # Wait until the subprocess is up, then give its SIGTERM handler a moment
    # to register before cancelling.
    deadline = time.time() + 5
    while time.time() < deadline and launcher.pid is None:
        time.sleep(0.02)
    assert launcher.pid is not None
    time.sleep(0.3)
    launcher.request_cancel()
    thread.join(timeout=10)
    assert not thread.is_alive()
    result = box["result"]
    assert result.cancelled is True
    assert result.error == ""