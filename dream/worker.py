"""Worker interface — the small seam between the engine and the image engine.

The engine never imports MFlux or knows how an image is made. It hands a job
spec to a worker and reads back JSON lines. This keeps the queue decoupled from
the engine, so another model or engine can be added without touching the queue
(brief: "Keep the engine behind a small interface").

Implementations:

- :class:`~dream.worker.WorkerLauncher` (Step 5) — the real one. Writes a spec
  JSON file, spawns ``<mflux_python> <mflux_worker.py> <spec>``, reads the
  worker's JSON-line progress from stdout, and confirms the process is gone.
- the same launcher with ``mflux_upscale_worker.py`` for upscales. Its spec has
  ``source_path``, ``factor``, ``seed``, ``model_path`` and ``output_path``.
- ``tests/fake_worker.py`` — the test double used by the memory-handling tests.

The worker protocol (docs/PLAN.md §7):

Spec file fields: ``prompt``, ``negative_prompt``, ``seed``, ``width``,
``height``, ``steps``, ``guidance``, ``turbo_adapter``, ``model_path``,
``adapter_path``, ``output_path``, ``mode``, ``simulate`` (test-only).

Worker stdout lines (JSON, one per line, flushed):

- ``{"type": "progress", "step": N, "total": T, "elapsed": E, "step_seconds": S}``
- ``{"type": "log", "message": "..."}``
- ``{"type": "done", "path": "...", "peak_memory_gb": X}``
- ``{"type": "error", "message": "..."}``

Exit code 0 on success, non-zero on failure.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

# How many of the worker's last stderr lines are kept to surface on failure
# (issue #1 item 8).
STDERR_TAIL_LINES = 20


@dataclass
class WorkerEvent:
    """One parsed line from the worker's stdout."""

    type: str  # "progress" | "log" | "done" | "error"
    step: int = 0
    total: int = 0
    elapsed: float = 0.0
    step_seconds: float = 0.0
    message: str = ""
    path: str = ""
    peak_memory_gb: float = 0.0
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_json(cls, line: str) -> "WorkerEvent | None":
        """Parse one stdout line. Returns None for blank or unparseable lines."""
        line = line.strip()
        if not line:
            return None
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict):
            return None
        etype = data.get("type", "")
        if etype not in ("progress", "log", "done", "error"):
            return None
        return cls(
            type=etype,
            step=int(data.get("step", 0) or 0),
            total=int(data.get("total", 0) or 0),
            elapsed=float(data.get("elapsed", 0) or 0),
            step_seconds=float(data.get("step_seconds", 0) or 0),
            message=str(data.get("message", "")),
            path=str(data.get("path", "")),
            peak_memory_gb=float(data.get("peak_memory_gb", 0) or 0),
        )


class WorkerResult:
    """Outcome of one worker run, as seen by the engine."""

    def __init__(
        self,
        *,
        done: bool = False,
        path: str = "",
        error: str = "",
        cancelled: bool = False,
        peak_memory_gb: float = 0.0,
        steps_seen: int = 0,
    ):
        self.done = done
        self.path = path
        self.error = error
        self.cancelled = cancelled
        self.peak_memory_gb = peak_memory_gb
        self.steps_seen = steps_seen


class ImageWorker:
    """Base class for image workers.

    Subclasses implement :meth:`run`. The base provides the cancel event and a
    helper to confirm a spawned process is gone (brief step 5: "Confirm that it
    is gone, including after a cancel or a crash").
    """

    def __init__(self):
        self._cancel = threading.Event()

    def request_cancel(self) -> None:
        """Signal the running worker to stop (cancel during the image)."""
        self._cancel.set()

    def reset_cancel(self) -> None:
        """Clear the cancel event before starting a new job."""
        self._cancel.clear()

    def force_stop(self, timeout: float) -> None:
        """Give a running worker a bounded time to stop, then force-kill it.

        In-process workers (the test fake) stop via the cancel event; there is
        no process to kill, so this is a no-op. The real launcher overrides it
        to SIGKILL a subprocess that ignores the cancel signal.
        """
        return

    @property
    def pid(self) -> int | None:
        """PID of the running worker process, if any.

        None for in-process workers (the test fake). The real launcher returns
        the subprocess PID so a restarted Dream can kill an orphaned worker.
        """
        return None

    @property
    def cancel_event(self) -> threading.Event:
        return self._cancel

    def run(
        self,
        spec: dict,
        on_start=None,
        on_progress=None,
    ) -> WorkerResult:  # pragma: no cover - interface
        raise NotImplementedError

    @staticmethod
    def confirm_gone(proc, timeout: float = 10.0) -> bool:
        """Wait for a subprocess to exit; return True if it is gone.

        Polls ``proc.poll()`` until it returns a non-None exit code or the
        timeout expires. Used after completion, cancel and crash so the engine
        never starts the next image while a previous worker still holds memory.
        """
        import time

        deadline = time.time() + timeout
        while time.time() < deadline:
            if proc.poll() is not None:
                return True
            time.sleep(0.05)
        # Last resort: terminate, then kill.
        try:
            proc.terminate()
            proc.wait(timeout=2)
            return True
        except Exception:
            pass
        try:
            proc.kill()
            proc.wait(timeout=2)
            return True
        except Exception:
            return proc.poll() is not None


def write_spec(spec: dict, path: Path) -> Path:
    """Write a worker spec to a JSON file and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec, indent=2))
    return path


class WorkerLauncher(ImageWorker):
    """The real worker: spawns the MFlux worker in its own process.

    Each image runs in a separate subprocess (the MFlux Python from ``.env``),
    which exits when the image is done — that is how its memory is freed
    (brief step 5). The launcher writes the spec to a temp JSON file, spawns
    ``<python> <mflux_worker.py> <spec>``, reads the worker's JSON-line
    progress from stdout, and confirms the process is gone before returning.
    """

    def __init__(
        self,
        python_path: str,
        worker_script: Path | None = None,
        kill_after: float | None = None,
    ):
        super().__init__()
        # Seconds between a cancel and SIGKILL. None: the worker is trusted to
        # stop at its next step.
        self.kill_after = kill_after
        self.python_path = python_path
        self.worker_script = Path(worker_script) if worker_script else (
            Path(__file__).parent / "mflux_worker.py"
        )
        self._proc: subprocess.Popen | None = None

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    def request_cancel(self) -> None:
        # Signal the subprocess too, so a mid-image cancel actually stops it.
        super().request_cancel()
        proc = self._proc
        if proc is None:
            return
        try:
            proc.terminate()
        except Exception:
            pass
        if self.kill_after is not None:
            threading.Thread(target=self._kill_later, args=(proc,), daemon=True).start()

    def _kill_later(self, proc: subprocess.Popen) -> None:
        try:
            proc.wait(timeout=self.kill_after)
        except subprocess.TimeoutExpired:
            proc.kill()

    def force_stop(self, timeout: float) -> None:
        """Wait for the worker subprocess to exit; SIGKILL it if it does not.

        Called by the engine on shutdown so a worker that ignores the cancel
        signal cannot keep running (and holding memory) after Dream exits.
        """
        proc = self._proc
        if proc is None:
            return
        deadline = time.time() + timeout
        while time.time() < deadline:
            if proc.poll() is not None:
                return
            time.sleep(0.05)
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass

    def run(self, spec: dict, on_start=None, on_progress=None) -> WorkerResult:
        fd, spec_path = tempfile.mkstemp(suffix=".json", prefix="dream-spec-")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(spec, f)
            self._proc = subprocess.Popen(
                [self.python_path, str(self.worker_script), spec_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            if self._cancel.is_set():
                # The cancel came just before the process existed.
                self.request_cancel()
            # Issue #1 item 8: drain stderr concurrently. An unread stderr pipe
            # fills up and blocks a worker that writes a lot to it, and the
            # crash output is lost. Keep the last lines to surface on failure.
            stderr_tail: deque[str] = deque(maxlen=STDERR_TAIL_LINES)

            def _drain_stderr(proc: subprocess.Popen) -> None:
                stderr = proc.stderr
                if stderr is None:
                    return
                try:
                    for line in stderr:
                        stderr_tail.append(line.rstrip("\n"))
                except (ValueError, OSError):
                    pass

            drain_thread = threading.Thread(
                target=_drain_stderr, args=(self._proc,), daemon=True
            )
            drain_thread.start()
            # C1: hand the live pid to the engine so it can record it in
            # state.json for crash recovery (the engine's on_start callback).
            if on_start is not None:
                on_start(self._proc.pid)
            result = WorkerResult()
            steps_seen = 0
            # Read the worker's JSON-line events until it closes stdout (exit).
            for line in self._proc.stdout:  # type: ignore[union-attr]
                event = WorkerEvent.from_json(line)
                if event is None:
                    continue
                if event.type == "progress":
                    steps_seen = event.step
                    # M1: hand the progress event to the engine so it can
                    # persist step/total/eta on the job.
                    if on_progress is not None:
                        on_progress(event)
                elif event.type == "done":
                    result.done = True
                    result.path = event.path
                    result.peak_memory_gb = event.peak_memory_gb
                elif event.type == "error":
                    result.error = event.message
            exit_code = self._proc.wait()
            # The process has exited, so stderr is at EOF and the drain thread
            # finishes; give it a moment to collect the last lines.
            drain_thread.join(timeout=5.0)
            # Confirm the process is gone before the engine starts the next one.
            self.confirm_gone(self._proc)
            # A worker Dream cancelled signals it with an "error: cancelled"
            # event, so the cancel event must be checked BEFORE the error
            # event; otherwise a stopped job would be reported as failed.
            if result.done:
                pass
            elif self._cancel.is_set():
                result.cancelled = True
                result.error = ""
            elif result.error:
                pass
            elif exit_code != 0:
                result.error = f"worker exited with code {exit_code}"
            elif exit_code == 0:
                # Exited cleanly but never reported a done event: not success.
                result.error = "worker exited without reporting done"
            # Issue #1 item 8: surface the worker's stderr when it failed, so
            # a crash shows more than "worker exited with code 134". The last
            # lines are appended to the job's error.
            if not result.done and not result.cancelled and result.error:
                tail = [ln for ln in stderr_tail if ln.strip()]
                if tail:
                    result.error += (
                        "\nworker stderr (last lines):\n" + "\n".join(tail)
                    )
            result.steps_seen = steps_seen
            return result
        finally:
            try:
                os.unlink(spec_path)
            except OSError:
                pass
            self._proc = None