"""FakeWorker — the test double for the image worker.

Runs in-process (no real image, no MFlux) and decides its behaviour from the
``simulate`` field of the spec, which the engine copies from the job. This is
what lets the memory-handling tests drive success, failure, cancel-during-image
and progress without ever generating a real image (brief: never start a real
image generation during the build).

Behaviours (``spec["simulate"]``):

- ``""`` / ``"success"`` — write a tiny placeholder file, return ``done``.
- ``"fail"`` — return an error result (worker failure).
- ``"hang"`` — block until the cancel event is set, then return ``cancelled``.
  Used by the cancel-during-image test.
- ``"progress"`` — emit a few progress events, then succeed. Used to check the
  engine updates step/total/eta.

The fake also records every spec it was given, so tests can assert on the spec
the engine built (seed, size, mode, output path).
"""

from __future__ import annotations

import time
from pathlib import Path

from dream.worker import ImageWorker, WorkerEvent, WorkerResult


class FakeWorker(ImageWorker):
    """In-process stand-in for the MFlux worker subprocess."""

    def __init__(self, hang_timeout: float = 30.0):
        super().__init__()
        self.hang_timeout = hang_timeout
        self.calls: list[dict] = []
        # Set by tests to make run() block until released (for race control).
        self._gate = None

    def run(self, spec: dict, on_start=None, on_progress=None) -> WorkerResult:
        self.calls.append(spec)
        simulate = spec.get("simulate", "")
        output_path = spec.get("output_path", "")

        if simulate == "fail":
            return WorkerResult(error="simulated worker failure")

        if simulate == "crash":
            # Issue #1 item 6: simulate an unexpected error inside run() (e.g.
            # the configured python is missing, so Popen would raise). The
            # engine must fail that job and keep its processing thread alive.
            raise RuntimeError("simulated worker crash")

        if simulate == "hang":
            # Block until cancelled (or the hang timeout, as a safety net).
            self.cancel_event.wait(timeout=self.hang_timeout)
            if self.cancel_event.is_set():
                return WorkerResult(cancelled=True)
            return WorkerResult(error="hang timed out without cancel")

        if simulate == "progress":
            total = 3
            for step in range(1, total + 1):
                if self.cancel_event.is_set():
                    return WorkerResult(cancelled=True)
                # M1: emit a progress event so the engine persists step/total/eta.
                if on_progress is not None:
                    on_progress(WorkerEvent(
                        type="progress",
                        step=step,
                        total=total,
                        elapsed=step * 0.01,
                        step_seconds=0.01,
                    ))
                time.sleep(0.01)
            # fall through to success

        # success: write a placeholder file so save() has something to move.
        if output_path:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fake image bytes")
        return WorkerResult(done=True, path=output_path, peak_memory_gb=9.5)