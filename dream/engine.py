"""DreamEngine — the one class that owns the queue, results and state.

This is the modern replacement for the old TUI's ``App``: queue, job history
and state live in a single object, and the HTTP API, CLI and MCP server are all
thin clients of it.

This module delivers the queue lifecycle (submit, cancel, list, get, save,
delete, change, health) plus the memory-handling orchestration that is the
heart of the project (brief "Memory handling", steps 1-9, mapped in
docs/PLAN.md §5):

- One image at a time; everything else queues.
- Before the first image of a run, record which models oMLX has loaded and
  write that list to ``state.json`` *before* unloading, so a killed Dream
  restores them at the next start.
- Wait for a quiescence window (no active oMLX request for the grace period)
  before unloading, so an in-flight chat reply is never cut off. Fail the job
  after the maximum wait.
- Unload the recorded models and confirm through the status endpoint that they
  are gone before starting the image worker.
- Run each image through a worker (its own process in production; the test fake
  runs in-process). Confirm the worker is gone after completion, cancel, crash.
- When the queue is empty, load again exactly the recorded models, and nothing
  else. Between queued images, do not reload.
- Restore after success, failure, cancel and timeout — exactly once per run.
- If someone reloads the LLM during an image, let it; do not unload it a second
  time, and do not load it twice at restore.
- ``memory.enabled = false`` turns all of this off.

The background processing thread is started with :meth:`DreamEngine.start` and
stopped with :meth:`DreamEngine.stop`; the queue-lifecycle methods are safe to
call from the API's event loop because they only enqueue, set a flag or read
SQLite.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import signal
import subprocess
import threading
import time
import uuid
from collections import deque
from pathlib import Path

from dream import content_rule
from dream.content_rule import ContentRefused, ContentUnchecked, Verdict
from dream.models import Job, JobKind, JobState
from dream.omlx import OmlxError, OmlxUnreachable, OmlxUnsupported
from dream.settings import Settings
from dream.storage import JobStore
from dream.worker import WorkerResult

# Fallback image size when a job does not specify one. Made configurable later
# if a use case demands it; the API/CLI always pass explicit sizes.
DEFAULT_WIDTH = 1024
DEFAULT_HEIGHT = 1024

# Issue #1 item 10: sensible bounds for image dimensions. Below 64 a picture
# is not really an image; above 4096 the memory cost is not worth the risk.
MIN_SIZE = 64
MAX_SIZE = 4096

# How much larger an upscale may be.
MIN_FACTOR = 2
MAX_FACTOR = 4

# How many polygons (triangles) a reduced 3D asset may have.
MIN_POLYGONS = 100
MAX_POLYGONS = 200_000

# How many reference images MFlux's edit pipeline accepts (its MAX_REFERENCES).
MAX_REFERENCES = 10

# Runs dream/cutout.swift; part of the Xcode Command Line Tools.
SWIFT = "/usr/bin/swift"

# How a worker is recognised by its command line after a crash.
WORKER_SCRIPTS = (
    "mflux_worker", "mflux_upscale_worker", "mflux_reference_worker", "pixal3d_worker"
)

# How often the processing thread polls oMLX and the worker. Kept small so the
# memory tests run fast; the real service could raise it via settings later.
POLL_INTERVAL = 0.05

# How long to wait for an unload to take effect before giving up.
UNLOAD_CONFIRM_TIMEOUT = 30.0

# How long to wait for a worker process to exit after cancel/crash.
WORKER_GONE_TIMEOUT = 10.0

# How long to wait for a cancelled worker to exit on shutdown before
# force-killing it. A final-mode step runs ~20s on the target hardware and the
# worker only notices a cancel between steps, so this must exceed one step.
WORKER_STOP_TIMEOUT = 30.0

# How long a stopping Dream waits for a quiet moment to unload the prompt model.
RELEASE_TIMEOUT = 10.0


class DreamError(Exception):
    """Base class for engine errors surfaced to the interfaces."""


class JobNotFound(DreamError):
    """No job with the given id exists."""


class JobSavedError(DreamError):
    """Attempted to delete a saved job; saved images are never deleted."""


class JobActiveError(DreamError):
    """Attempted to delete a job the engine is actively working on.

    Issue #1 item 9: deleting a generating job removed the row but left the
    worker running, making an image nobody asked for any more. Delete now
    refuses while the engine is working on the job (writing its prompt,
    unloading for it, or generating its image); cancel it first -- cancel
    signals the worker and marks the job terminal, after which delete works.
    """


# Issue #1 item 9: job states in which the engine is actively working on the
# job. Deleting in these states is refused (JobActiveError); queued and
# terminal states stay deletable.
_ACTIVE_JOB_STATES = (
    JobState.WRITING_PROMPT,
    JobState.UNLOADING,
    JobState.GENERATING,
)


class DreamEngine:
    """Owns the job queue, the SQLite history and the draft/output folders."""

    def __init__(
        self,
        settings: Settings,
        store: JobStore | None = None,
        omlx=None,
        worker=None,
        prompt_writer=None,
        upscaler=None,
        reference_worker=None,
        model3d_worker=None,
    ):
        self.settings = settings
        self.store = store or JobStore(settings.state_dir / "dream.db")
        self.drafts_dir = settings.state_dir / "drafts"
        self.drafts_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir = settings.output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.omlx = omlx
        self.worker = worker
        self.upscaler = upscaler
        self.reference_worker = reference_worker
        self.model3d_worker = model3d_worker
        self.prompt_writer = prompt_writer
        self._queue: deque[str] = deque()
        # A Condition (not a plain Lock) so the processing thread can wait for
        # queued work and be notified on submit. ``with self._lock`` still works.
        self._lock = threading.Condition()
        # Job ids the processing loop should abort (set by cancel during a run).
        self._cancel_flags: set[str] = set()
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        # The job/worker currently being generated, so cancel can signal it.
        self._current_job_id = ""
        self._current_worker = None
        self._state_file = settings.state_dir / "state.json"
        # Recorded models for the run in flight, so the worker-start callback
        # can rewrite state.json with the live worker pid (C1).
        self._run_recorded: list[str] = []
        # The separate prompt model this run may have loaded ("" for none). It is
        # in state.json too, so a crash cannot leave it in memory.
        self._run_prompt_model = ""
        # Timeouts as instance attributes so tests can shorten them.
        self.unload_confirm_timeout = UNLOAD_CONFIRM_TIMEOUT
        self.worker_gone_timeout = WORKER_GONE_TIMEOUT

        self.worker_stop_timeout = WORKER_STOP_TIMEOUT
        # Crash recovery: if a previous Dream died mid-run, restore its models
        # and kill any orphaned worker before anything else.
        self._recover_from_crash()
        # Re-queue jobs interrupted by a restart (issue #1 item 3). Runs
        # regardless of memory.enabled (the queue is independent of memory
        # handling) and before the processing thread starts.
        self._recover_jobs()

    # --- service lifecycle ---

    def start(self) -> None:
        """Start the background processing thread (idempotent)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._process_loop, name="dream-engine", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 60.0) -> bool:
        """Stop the processing thread; cancel and force-kill any worker.

        Signals the running worker to cancel, gives it a bounded time to stop
        and then force-kills it (SIGKILL) if it is still running, so the engine
        thread can finish the run and restore the recorded models before the
        process exits. Returns True if the engine thread finished (models
        restored), False if the wait ran out.
        """
        self._stop_event.set()
        with self._lock:
            worker = self._current_worker
        if worker is not None:
            worker.request_cancel()
            # Bounded wait, then force-kill so a worker that ignores the
            # cancel signal cannot keep running after Dream exits.
            worker.force_stop(timeout=self.worker_stop_timeout)
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            finished = not self._thread.is_alive()
            self._thread = None
            return finished
        return True

    # --- queue lifecycle ---

    def submit(
        self,
        *,
        prompt: str = "",
        description: str = "",
        mode: str | None = None,
        seed: int | None = None,
        width: int | None = None,
        height: int | None = None,
        negative_prompt: str | None = None,
        simulate: str = "",
    ) -> Job:
        """Enqueue a new job. Returns immediately with the stored job.

        Provide a finished ``prompt`` (skips the LLM) or a plain-language
        ``description`` (the LLM writes the prompt later).
        """
        return self._create_job(
            prompt=prompt,
            description=description,
            mode=mode,
            seed=seed,
            width=width,
            height=height,
            negative_prompt=negative_prompt,
            simulate=simulate,
        )

    def change(self, source_job_id: str, instruction: str) -> Job:
        """Enqueue an edit of an earlier job, reusing its seed, size and mode.

        Experimental: nobody has verified that the same seed keeps the picture
        similar with this model.
        """
        src = self.store.get(source_job_id)
        if src is None:
            raise JobNotFound(source_job_id)
        if src.kind is JobKind.UPSCALE:
            raise DreamError(
                f"an upscaled image has no prompt to change; change the original, {src.source_job_id}"
            )
        return self._create_job(
            mode=src.mode,
            seed=src.seed,
            width=src.width,
            height=src.height,
            edit_base_prompt=src.prompt,
            edit_instruction=instruction,
            source_job_id=source_job_id,
        )

    def upscale(self, source_job_id: str, factor: int = MIN_FACTOR, simulate: str = "") -> Job:
        """Enqueue a larger version of a finished image. The original stays."""
        if not self.settings.upscale_model:
            raise DreamError("upscaling is not set up: set DREAM_UPSCALE_MODEL in .env")
        src = self._require(source_job_id)
        if not MIN_FACTOR <= factor <= MAX_FACTOR:
            raise DreamError(f"factor must be between {MIN_FACTOR} and {MAX_FACTOR}, got {factor}")
        if src.state is not JobState.DONE:
            raise DreamError(f"job {source_job_id} is {src.state.value}; only a finished image can be upscaled")
        if not src.path or not Path(src.path).is_file():
            raise DreamError(f"the image of job {source_job_id} is gone")
        width, height = _png_size(Path(src.path)) or (src.width, src.height)
        width, height = width * factor, height * factor
        if max(width, height) > MAX_SIZE:
            raise DreamError(
                f"the result would be {width}x{height}; the limit is {MAX_SIZE} pixels on the long side"
            )
        now = time.time()
        return self._enqueue(Job(
            id=uuid.uuid4().hex,
            created_at=now,
            updated_at=now,
            state=JobState.QUEUED,
            mode="upscale",
            kind=JobKind.UPSCALE,
            factor=factor,
            seed=src.seed,
            width=width,
            height=height,
            source_job_id=source_job_id,
            content_checked=True,  # its source passed the rule
            simulate=simulate,
        ))

    def reference(
        self,
        prompt: str,
        reference_paths: list[str],
        *,
        seed: int | None = None,
        width: int | None = None,
        height: int | None = None,
        simulate: str = "",
    ) -> Job:
        """Enqueue a new image guided by reference images (the edit pipeline).

        The first reference image is the edit source; up to MAX_REFERENCES are
        allowed. The prompt is the user's own instruction: reference jobs load
        no prompt model, so the content rule is checked here and an ``ASK``
        verdict (which a prompt model would otherwise judge) fails the job.
        """
        if not prompt.strip():
            raise DreamError("a reference job needs a prompt")
        if not reference_paths:
            raise DreamError("a reference job needs at least one reference image")
        if len(reference_paths) > MAX_REFERENCES:
            raise DreamError(
                f"at most {MAX_REFERENCES} reference images are allowed, "
                f"got {len(reference_paths)}"
            )
        for path in reference_paths:
            if not Path(path).is_file():
                raise DreamError(f"the reference image {path} is not an existing file")
        if seed is not None and not 0 <= seed < 2**63:
            raise DreamError(
                f"seed must be a non-negative integer below 2**63, got {seed}"
            )
        for name, value in (("width", width), ("height", height)):
            if value is not None:
                if not MIN_SIZE <= value <= MAX_SIZE:
                    raise DreamError(
                        f"{name} must be between {MIN_SIZE} and {MAX_SIZE}, got {value}"
                    )
                if value % 32:
                    raise DreamError(f"{name} must be a multiple of 32, got {value}")
        if seed is None:
            seed = _random_seed()
        m = self.settings.mode(None)
        now = time.time()
        job = Job(
            id=uuid.uuid4().hex,
            created_at=now,
            updated_at=now,
            state=JobState.QUEUED,
            mode="reference",
            kind=JobKind.REFERENCE,
            prompt=prompt,
            negative_prompt=m.negative_prompt,
            seed=seed,
            width=width or DEFAULT_WIDTH,
            height=height or DEFAULT_HEIGHT,
            reference_paths=[str(p) for p in reference_paths],
            simulate=simulate,
        )
        verdict = content_rule.check(self._rule_texts(job), job.negative_prompt)
        if verdict is Verdict.REFUSE:
            # Clear without a model, so nothing is unloaded for it.
            job.state = JobState.FAILED
            job.error = content_rule.REFUSED
            self.store.insert(job)
            self._run_hook(job)
            return job
        if verdict is Verdict.ASK:
            # A prompt model would judge an ASK verdict, but reference jobs
            # never load one; the content rule fails a job that gets no answer.
            job.state = JobState.FAILED
            job.error = (
                f"{content_rule.UNCHECKED}: reference jobs load no prompt model "
                "to judge"
            )
            self.store.insert(job)
            self._run_hook(job)
            return job
        return self._enqueue(job)

    def model3d(
        self,
        *,
        image_path: str = "",
        from_job: str = "",
        description: str = "",
        texture: bool = True,
        seed: int | None = None,
        polygons: int = 0,
        simulate: str = "",
    ) -> Job:
        """Enqueue a 3D asset job (Pixal3D image-to-3D).

        Exactly one input: an image file path, a finished Dream image job to
        chain from, or a description. A description starts the description-first
        pipeline: a normal image job is created (prompt writer, question round,
        content rule, MFlux worker) tagged to spawn this 3D job when the image
        is done. The input image is not judged by the content rule (no vision
        model is loaded); a description's text is judged through the image job.

        ``polygons`` reduces the asset to that many triangles and keeps the full
        model. ``from_job`` may then also be a 3D job: its full model is reduced
        again, without generating anything.
        """
        given = [bool(image_path), bool(from_job), bool(description)]
        if not any(given):
            raise DreamError(
                "a 3D job needs an image path, a source job, or a description"
            )
        if sum(given) > 1:
            raise DreamError(
                "a 3D job takes exactly one input: an image path, a source "
                "job, or a description"
            )
        if not (self.settings.model3d_engine and self.settings.model3d_model):
            raise DreamError(
                "3D generation is not configured; set DREAM_3D_ENGINE and "
                "DREAM_3D_MODEL in .env"
            )
        if polygons:
            if not MIN_POLYGONS <= polygons <= MAX_POLYGONS:
                raise DreamError(
                    f"polygons must be between {MIN_POLYGONS} and "
                    f"{MAX_POLYGONS}, got {polygons}"
                )
            if not self.settings.model3d_reducer:
                raise DreamError(
                    "reducing polygons is not configured; set DREAM_3D_REDUCER "
                    "in .env"
                )
        if seed is not None and not 0 <= seed < 2**63:
            raise DreamError(
                f"seed must be a non-negative integer below 2**63, got {seed}"
            )
        if seed is None:
            seed = _random_seed()

        # Description-first: a normal image job that spawns the 3D job when the
        # image is DONE. The whole description path runs for it.
        if description:
            return self._create_job(
                description=description,
                seed=seed,
                followup_model3d=True,
                texture=texture,
                polygons=polygons,
                simulate=simulate,
            )

        now = time.time()
        if image_path:
            if not Path(image_path).is_file():
                raise DreamError(f"the image {image_path} is not an existing file")
            input_image_path, source_job_id = str(image_path), ""
        else:  # from_job: chain from a finished image job.
            src = self.store.get(from_job)
            if src is None:
                raise DreamError(f"job {from_job} not found")
            if src.kind is JobKind.MODEL3D:
                if not polygons:
                    raise DreamError(
                        f"job {from_job} is a 3D asset already; say how many "
                        "polygons it should be reduced to"
                    )
                if self._full_model(src) is None:
                    raise DreamError(f"the full model of job {from_job} is gone")
                texture = src.texture
            elif (src.state is not JobState.DONE or not src.path
                    or not Path(src.path).is_file()):
                raise DreamError(
                    f"job {from_job} is not a finished image with a file"
                )
            input_image_path, source_job_id = "", from_job

        job = Job(
            id=uuid.uuid4().hex,
            created_at=now,
            updated_at=now,
            state=JobState.QUEUED,
            mode="model3d",
            kind=JobKind.MODEL3D,
            seed=seed,
            texture=texture,
            polygons=polygons,
            asset_format="glb",
            input_image_path=input_image_path,
            source_job_id=source_job_id,
            content_checked=True,  # no text to judge; a chained source passed
            simulate=simulate,
        )
        return self._enqueue(job)

    def cancel(self, job_id: str) -> bool:
        """Cancel a job. Returns True if it was cancelled, False otherwise.

        A queued job is removed from the queue and marked cancelled. A job that
        is already generating gets a cancel flag *and* its worker is signalled
        to stop; it is still marked cancelled here. Terminal jobs are untouched.

        The state transition is a conditional UPDATE (m7): if the processing
        thread finished the job between the read and the write, the cancel does
        not apply and returns False instead of clobbering DONE.
        """
        job = self.store.get(job_id)
        if job is None or job.state.is_terminal:
            return False
        with self._lock:
            if job_id in self._queue:
                self._queue.remove(job_id)
            self._cancel_flags.add(job_id)
            # If this job is generating right now, tell its worker to stop.
            if job_id == self._current_job_id and self._current_worker is not None:
                self._current_worker.request_cancel()
        job.state = JobState.CANCELLED
        job.updated_at = time.time()
        if not self.store.update_if_active(job):
            # The job reached a terminal state in the meantime; we did not
            # cancel it.
            return False
        self._run_hook(job)
        return True

    def answer(self, job_id: str, answers: list[str]) -> Job:
        """Answer the preference questions a parked job asked (§6.5).

        The job must be in ``waiting_input``. An empty ``answers`` list is
        the skip path: the job proceeds and the prompt is written from the
        description alone. The job is re-queued and the processing thread is
        woken; if a run is active it is handled mid-run, otherwise a fresh
        run writes the prompt with the answers. Thread-safe: callable from
        the API event loop (it only enqueues, sets a flag or reads SQLite).
        """
        job = self._require(job_id)
        if job.state is not JobState.WAITING_INPUT:
            raise DreamError(
                f"job {job_id} is not waiting for answers (state: {job.state.value})"
            )
        job.answers = [a for a in answers]  # may be empty: the user skipped
        job.state = JobState.QUEUED
        job.updated_at = time.time()
        if not self.store.update_if_active(job):
            # The job reached a terminal state between the read and the write
            # (e.g. it was cancelled while parked); the cancel sticks.
            raise DreamError(f"job {job_id} became terminal before it was answered")
        with self._lock:
            self._queue.append(job.id)
            self._lock.notify()
        return job

    def list(self, limit: int = 100) -> list[Job]:
        return self.store.list_jobs(limit)

    def get(self, job_id: str) -> Job | None:
        return self.store.get(job_id)

    def health(self) -> dict:
        with self._lock:
            queued = len(self._queue)
        return {"status": "ok", "queued": queued}

    # --- result management ---

    def save(self, job_id: str) -> Job:
        """Move a finished draft to the output directory and mark it saved."""
        job = self._require(job_id)
        if job.saved:
            return job
        if not job.path:
            raise DreamError(f"job {job_id} has no image to save")
        src = Path(job.path)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        dst = self.output_dir / src.name
        try:
            shutil.move(str(src), str(dst))
        except FileNotFoundError:
            # The draft was pruned (cleanup_drafts) or removed between the read
            # and the move (m6): a 400, not an unhandled 500.
            raise DreamError(
                f"job {job_id} has no image to save (the draft file is gone)"
            )
        if job.full_path:
            full = self.output_dir / Path(job.full_path).name
            try:
                shutil.move(job.full_path, str(full))
                job.full_path = str(full)
            except FileNotFoundError:
                job.full_path = ""
        job.path = str(dst)
        job.saved = True
        job.updated_at = time.time()
        if not self.store.update_if_unsaved(job):
            # Another save won the race (m7); return the stored version.
            current = self.store.get(job_id)
            return current if current is not None else job
        return job

    def delete(self, job_id: str) -> None:
        """Delete a job. Saved jobs are refused; saved images are never deleted.

        Unsaved drafts have their file removed; failed/cancelled/queued jobs
        just lose their record.

        Issue #1 item 9: a job the engine is actively working on (writing its
        prompt, unloading for it, or generating its image) is refused with
        ``JobActiveError`` -- deleting it would not stop the worker. Cancel
        it first; a cancelled job is terminal and can be deleted.
        """
        job = self._require(job_id)
        if job.saved:
            raise JobSavedError(f"job {job_id} is saved and cannot be deleted")
        if job.state in _ACTIVE_JOB_STATES:
            raise JobActiveError(
                f"job {job_id} is {job.state.value}; cancel it before deleting"
            )
        for name in filter(None, (job.path, job.full_path)):
            try:
                Path(name).unlink()
            except FileNotFoundError:
                pass
        with self._lock:
            if job_id in self._queue:
                self._queue.remove(job_id)
            self._cancel_flags.discard(job_id)
        if not self.store.delete_if_unsaved(job_id):
            # The job became saved (or was already deleted) between the read
            # and the delete (m7). Refuse only if it is now saved.
            current = self.store.get(job_id)
            if current is not None and current.saved:
                raise JobSavedError(f"job {job_id} is saved and cannot be deleted")

    # --- processing thread ---

    def _process_loop(self) -> None:
        while not self._stop_event.is_set():
            job_id = self._wait_for_job()
            if job_id is None:
                continue
            try:
                self._run_once(job_id)
            except Exception:  # noqa: BLE001 - item 6: never end the thread
                # Last-resort guard: _run_once fails jobs and restores models
                # in its own handlers; if something still slips through, keep
                # the processing thread alive rather than ending it.
                pass

    def _wait_for_job(self) -> str | None:
        """Block until a non-cancelled job is queued or the engine stops."""
        with self._lock:
            while not self._queue and not self._stop_event.is_set():
                self._lock.wait(timeout=0.2)
            if self._stop_event.is_set():
                return None
            while self._queue:
                jid = self._queue.popleft()
                if jid in self._cancel_flags:
                    self._cancel_flags.discard(jid)
                    continue
                return jid
            return None

    def _next_job(self) -> str | None:
        """Pop the next non-cancelled job id, or None if the queue is empty."""
        with self._lock:
            while self._queue:
                jid = self._queue.popleft()
                if jid in self._cancel_flags:
                    self._cancel_flags.discard(jid)
                    continue
                return jid
            return None

    def _run_once(self, first_job_id: str) -> None:
        """Process one run: memory setup, all queued jobs, memory restore.

        A run starts when the queue goes empty -> non-empty and ends when the
        queue is empty again. Models are unloaded once at the start and restored
        once at the end, no matter how many jobs the run processes or how each
        one ends (success, failure, cancel, timeout).

        Issue #1 item 6: an unexpected error while processing a job (e.g. the
        configured python is missing, so the worker subprocess cannot start)
        fails that one job with the reason and lets the next job run. The
        recorded models are restored in a ``finally`` so they come back even
        when a job blows up, and the processing thread is never ended by a
        job's error.
        """
        recorded: list[str] = []
        fail_reason = ""
        memory_on = self.settings.memory.enabled and self.omlx is not None
        try:
            if memory_on:
                recorded, fail_reason = self._begin_run(first_job_id)
                # Issue #4 item 1: a stop during run setup (prompt writing or
                # the quiet wait) is not a failure. Leave every unfinished job
                # queued so the next start re-queues it. _begin_run moved the
                # first job to UNLOADING; put it back to QUEUED. The finally
                # still restores the recorded models.
                if self._stop_event.is_set():
                    self._set_state_if_active(first_job_id, JobState.QUEUED)
                    return
            # Remember the recorded list so the worker-start callback can rewrite
            # state.json with the live pid (C1).
            self._run_recorded = recorded
            if fail_reason:
                # Memory setup failed (quiescence timeout, or unload did not take).
                # Fail the queued jobs; the finally still runs the restore.
                # A job that parked with questions is not failed: it waits for
                # the user, and a fresh run processes it after the answer.
                first = self.store.get(first_job_id)
                if first is None or first.state is not JobState.WAITING_INPUT:
                    self._fail_job(first_job_id, fail_reason)
                self._fail_queued(fail_reason)
                return
            current = first_job_id
            while current is not None:
                job = self.store.get(current)
                if (
                    job is not None
                    and not job.state.is_terminal
                    and current not in self._cancel_flags
                ):
                    try:
                        self._process_job(job)
                    except Exception as exc:  # noqa: BLE001 - item 6
                        # One bad job must not end the run or the thread: fail
                        # this job with the reason and let the next one run.
                        self._fail_job(job.id, f"unexpected error: {exc}")
                self._cancel_flags.discard(current)
                if self._stop_event.is_set():
                    # A stop was requested between jobs: leave the remaining jobs
                    # queued (do NOT fail them) so the next start re-queues them
                    # (item 3); the finally restores the recorded models.
                    break
                current = self._next_job()
        except Exception as exc:  # noqa: BLE001 - item 6: keep the thread alive
            # An unexpected error in the run setup (or elsewhere) must not end
            # the processing thread. Fail the job(s) and restore in the finally.
            self._fail_job(first_job_id, f"unexpected error: {exc}")
            self._fail_queued(f"unexpected error: {exc}")
        finally:
            if memory_on:
                self._end_run(recorded)

    # --- memory orchestration ---

    def _begin_run(self, first_job_id: str) -> tuple[list[str], str]:
        """Record loaded models, write state, wait for quiescence, unload.

        Returns ``(recorded_models, fail_reason)``. ``fail_reason`` is empty on
        success. ``recorded_models`` is the list to restore at the end (possibly
        empty if nothing was loaded, or if the run could not proceed).
        """
        # Issue #1 item 7: a previous run (or a crash recovery that could not
        # reach oMLX) may still owe a restore. Read the pending models FIRST,
        # so they are merged into this run's recorded list and cannot be
        # overwritten and forgotten by the state.json write below.
        pending, leftover = self._pending_restore()
        omlx_listening = True
        try:
            recorded = self.omlx.loaded_model_ids()
        except OmlxUnreachable:
            # Issue #1 item 11: nothing is listening at the oMLX address, so
            # nothing is loaded and there is nothing to unload. The memory
            # orchestration below is vacuous; skip it and make the images.
            # (A server that answers with an error is different: a model may
            # still be loaded, and that keeps failing the run.)
            recorded = []
            omlx_listening = False
        except OmlxError as exc:
            # Unknown is not the same as unloaded. Hand the pending models
            # back as the recorded list so the restore is retried at the end
            # of the run instead of being lost.
            return pending, f"could not read loaded models: {exc}"
        if leftover and leftover not in pending and leftover in recorded:
            # A run that ended badly left its prompt model loaded. It was not
            # there before that run, so it is not a model to restore.
            recorded.remove(leftover)
        for model_id in pending:
            if model_id not in recorded:
                recorded.append(model_id)
        # Write the recorded list to disk BEFORE unloading, so a killed Dream
        # restores them at the next start (brief step 7). The worker pid is
        # filled in by _on_worker_start once the subprocess is up (C1).
        self._write_state(recorded, run_active=True)
        if omlx_listening and self._separate_prompt_model() and self._jobs_needing_model(first_job_id):
            # Issue #2: the prompt model takes the chat model's place, writes
            # the prompts, and is unloaded below with everything else.
            self._set_state_if_active(first_job_id, JobState.UNLOADING)
            reason = self._free_models()
            if reason or self._stop_event.is_set():
                return recorded, reason
            self._run_prompt_model = self.settings.prompt_model
            self._write_state(recorded, run_active=True)
            try:
                self._load_prompt_model()
            except OmlxError as exc:
                for job_id in self._jobs_needing_model(first_job_id):
                    self._fail_job(job_id, f"could not load the prompt model: {exc}")
        # Write prompts for queued jobs while the LLM is still loaded (brief
        # step 6: "write it before unloading where possible"). A job whose
        # prompt cannot be written is failed individually; the run continues.
        self._write_prompts(first_job_id)
        # The first job of the run is now in the unload phase (m2).
        self._set_state_if_active(first_job_id, JobState.UNLOADING)

        if not omlx_listening:
            # Issue #1 item 11: nothing is loaded (oMLX is not listening), so
            # there is nothing to wait for and nothing to unload. The run
            # proceeds to the images; _end_run still retries the pending
            # models and keeps state.json if oMLX is still down.
            return recorded, ""
        return recorded, self._free_models()

    def _free_models(self) -> str:
        """Wait for a quiet moment, unload every loaded model, confirm.

        Returns the reason it failed, or "" when no model is loaded any more.
        """
        if not self._wait_for_quiescence():
            return "no idle window: oMLX never went quiet in time"
        # Re-read the loaded set: the chat request in _write_prompts may have
        # made oMLX auto-load a model that was not in `recorded` (the real
        # server loads the chat model on the first request, and its default
        # when no model is named). Unload every loaded model — not just the
        # recorded ones — so no model Dream caused to load is in memory during
        # the image. A server without unload endpoints degrades to a no-op.
        try:
            loaded_now = self.omlx.loaded_model_ids()
        except OmlxError as exc:
            # Unknown is not the same as unloaded: fail the run.
            return f"could not read loaded models: {exc}"
        for model_id in loaded_now:
            try:
                self.omlx.unload(model_id)
            except OmlxUnsupported:
                continue
            except OmlxError as exc:
                return f"unload failed for {model_id}: {exc}"
        # Confirm they are gone before starting the image (brief step 4).
        if not self._confirm_unloaded(loaded_now):
            return "model did not unload"
        return ""

    def _separate_prompt_model(self) -> bool:
        """True when a model other than the chat model writes the prompts."""
        model = self.settings.prompt_model
        return bool(model) and model != self.settings.omlx_model and self.prompt_writer is not None

    def _load_prompt_model(self) -> None:
        try:
            self.omlx.load(self.settings.prompt_model)
        except OmlxUnsupported:
            pass  # no load endpoint: the first chat request loads the model

    @staticmethod
    def _rule_texts(job: Job) -> list[str]:
        return [job.description, job.edit_base_prompt, job.edit_instruction, job.prompt]

    def _needs_model(self, job: Job) -> bool:
        """True when a language model must write or judge this job's prompt."""
        if job.kind is JobKind.UPSCALE:
            return False
        if job.kind is JobKind.REFERENCE:
            # The prompt is the user's own instruction and the content rule
            # checked it at submit; reference jobs load no prompt model.
            return False
        if job.kind is JobKind.MODEL3D:
            # A 3D job is image-to-3D; it loads no prompt model.
            return False
        if not job.prompt:
            return True
        return not job.content_checked and (
            content_rule.check(self._rule_texts(job), job.negative_prompt) is Verdict.ASK
        )

    def _needs_ask(self, job: Job) -> bool:
        """True when a description job must run the question round first.

        The one-round preference questions (questions-feature-plan.md §6.1):
        forced by default, description jobs only. An edit/change job, an
        upscale job, a job with a finished prompt, and a job that already
        asked never ask again -- ``questions_asked`` is the strict gate.
        """
        return (
            self.settings.prompt_writer.ask_questions
            and self.prompt_writer is not None
            and job.kind is JobKind.IMAGE
            and not job.edit_base_prompt      # edit/change jobs never ask
            and not job.prompt                # a finished prompt skips the LLM
            and bool(job.description)
            and not job.questions_asked       # one round, strictly
        )

    def _jobs_needing_model(self, first_job_id: str) -> list[str]:
        with self._lock:
            job_ids = [first_job_id] + list(self._queue)
        jobs = [self.store.get(job_id) for job_id in job_ids]
        return [
            j.id for j in jobs
            if j is not None and not j.state.is_terminal and self._needs_model(j)
        ]

    def _write_and_check(self, job: Job) -> str:
        """The job's prompt, written if needed, after it passed the content rule."""
        prompt = job.prompt
        if not prompt:
            if self.prompt_writer is None:
                raise RuntimeError("prompt writing is not available (no prompt writer)")
            try:
                if job.edit_base_prompt:
                    prompt = self.prompt_writer.edit(job.edit_base_prompt, job.edit_instruction)
                else:
                    # The user's answers to the question round (if any) are
                    # woven into the prompt as their preferences (§6.6).
                    prompt = self.prompt_writer.write(
                        job.description, questions=job.questions, answers=job.answers
                    )
            except Exception as exc:  # noqa: BLE001 - the reason goes on the job
                raise RuntimeError(f"prompt writing failed: {exc}") from exc
        texts = [job.description, job.edit_base_prompt, job.edit_instruction, prompt]
        verdict = content_rule.check(texts, job.negative_prompt)
        if verdict is Verdict.REFUSE:
            raise ContentRefused()
        if verdict is Verdict.ASK:
            if self.prompt_writer is None:
                raise ContentUnchecked()
            if job.negative_prompt.strip():
                texts.append(f"Must not appear: {job.negative_prompt}")
            if not self.prompt_writer.judge("\n\n".join(t for t in texts if t)):
                raise ContentRefused()
        return prompt

    def _write_prompts(self, first_job_id: str) -> None:
        """Write prompts for queued jobs that need them, before unloading.

        A description job gets its prompt written by the LLM; a change job
        edits its source prompt. Jobs that already carry a finished prompt are
        left alone. A job whose prompt cannot be written is failed
        individually; the run continues with the rest.
        """
        if self.prompt_writer is None:
            return
        with self._lock:
            # The first job was popped from the queue by _wait_for_job, so it
            # is no longer in self._queue; include it explicitly.
            job_ids = [first_job_id] + list(self._queue)
        for job_id in job_ids:
            # Issue #4 item 1: a stop must not write further prompts. The job
            # being written when the stop lands still finishes (the write is a
            # blocking call), but the loop stops before starting the next one.
            if self._stop_event.is_set():
                break
            job = self.store.get(job_id)
            if job is None or job.state.is_terminal or not self._needs_model(job):
                continue
            # m2: mark the job as writing its prompt while the LLM works.
            # Conditional write (issue #1 item 4): a cancel that lands during
            # the blocking write below must not be overwritten back.
            job.state = JobState.WRITING_PROMPT
            job.updated_at = time.time()
            if not self.store.update_if_active(job):
                # The job became terminal (e.g. cancelled) before we wrote.
                continue
            # The question round (§6.2): a description job asks the user 3-5
            # preference questions before its prompt is written, then parks in
            # waiting_input. A broken round fails open ([]): the job proceeds
            # from the description alone.
            if self._needs_ask(job):
                questions = self.prompt_writer.ask(job.description)
                job.questions = questions
                job.questions_asked = True
                job.updated_at = time.time()
                if questions:
                    job.state = JobState.WAITING_INPUT
                # Persist the one-round gate (and the park, if it asked).
                if not self.store.update_if_active(job):
                    # The job became terminal during the ask (e.g. cancelled);
                    # the cancel sticks and no prompt is written.
                    continue
                if questions:
                    # The parked job leaves the queue so the run loop never
                    # picks it up (the run's first job is already out of it,
                    # so the removal is a no-op there).
                    with self._lock:
                        if job_id in self._queue:
                            self._queue.remove(job_id)
                    continue
                # Fail-open ([]): fall through to the normal prompt write.
            try:
                prompt = self._write_and_check(job)
                # Re-read (issue #1 item 4): a cancel during the blocking write
                # may have made the job terminal. If so, do not write the prompt
                # back — the cancel sticks.
                fresh = self.store.get(job_id)
                if fresh is None or fresh.state.is_terminal:
                    continue
                fresh.prompt = prompt
                fresh.content_checked = True
                fresh.state = JobState.QUEUED
                fresh.updated_at = time.time()
                self.store.update_if_active(fresh)
            except Exception as exc:  # noqa: BLE001 - fail the job, keep the run
                self._fail_job(job_id, str(exc))

    def _write_prompt_midrun(self, job: Job) -> bool:
        """Write the prompt for a job that arrived mid-run (M3).

        The run already unloaded the LLM. Reload it (targeted load), write or
        edit the prompt, then unload it again (quiescence + confirm) so memory
        is still freed for the image. Returns True on success; False if the
        job was failed or a stop put it back to QUEUED.
        """
        if self.prompt_writer is None or self.omlx is None:
            self._fail_job(
                job.id,
                content_rule.UNCHECKED if job.prompt
                else "prompt writing is not available (no prompt writer)",
            )
            return False
        separate = self._separate_prompt_model()
        model_id = self.settings.prompt_model if separate else self.settings.omlx_model
        memory_on = self.settings.memory.enabled
        if separate and memory_on:
            # Someone may have loaded a model while the last image was made.
            # The prompt model must not join it in memory.
            if not self._unload_before_image(job):
                return False
            self._run_prompt_model = model_id
            self._write_state(self._run_recorded, run_active=True)
        # m2: WRITING_PROMPT while the LLM works.
        job.state = JobState.WRITING_PROMPT
        job.updated_at = time.time()
        if not self.store.update_if_active(job):
            return False  # already terminal
        reloaded = False
        write_error = ""
        became_terminal = False
        parked = False
        try:
            # With memory handling off, Dream loads and unloads nothing itself.
            if memory_on and model_id and not self.omlx.is_loaded(model_id):
                reloaded = True  # before the call: a failed load may still finish
                try:
                    self.omlx.load(model_id)
                except OmlxUnsupported:
                    pass
            if self._needs_ask(job):
                # The question round mid-run (§6.4): ask, then park (with the
                # questions) or fail open ([] -> write from the description).
                questions = self.prompt_writer.ask(job.description)
                job.questions = questions
                job.questions_asked = True
                job.updated_at = time.time()
                if questions:
                    job.state = JobState.WAITING_INPUT
                # Persist the one-round gate (and the park, if it asked).
                became_terminal = not self.store.update_if_active(job)
                parked = bool(questions) and not became_terminal
            if not parked and not became_terminal:
                job.prompt = self._write_and_check(job)
                job.content_checked = True
                job.updated_at = time.time()
                became_terminal = not self.store.update_if_active(job)
        except Exception as exc:  # noqa: BLE001 - fail the job, keep the run
            write_error = str(exc)

        if not reloaded:
            # No model was reloaded, so there is nothing to clean up; report
            # the write outcome directly.
            if parked:
                return False  # parked, waiting for the user's answers
            if write_error:
                self._fail_job(job.id, write_error)
                return False
            return not became_terminal

        # A model was reloaded: it must be cleaned up (wait for a quiet window,
        # unload, confirm) before any image, on EVERY path once reloaded is
        # True. On a quiescence timeout, fail the job rather than unload — a
        # request may still be active and would be cut off. On a stop, the job
        # is not failed (issue #4 item 1): it goes back to QUEUED with its
        # written prompt so the next start re-queues it.
        # A parked job is never marked UNLOADING (_set_state_if_active skips
        # it), so it keeps waiting for the user's answers through the cleanup.
        # A cleanup failure does not fail a parked job either: the questions
        # are persisted, and the pre-image check frees any model left in memory
        # before the next image, so the issue #4 invariant holds.
        self._set_state_if_active(job.id, JobState.UNLOADING)
        if not self._wait_for_quiescence():
            if self._stop_event.is_set():
                # Issue #4 item 1: a stop is not a failure. A parked job goes
                # back to QUEUED (its questions are kept; the next start
                # re-queues it and writes from the description, never asking
                # twice), an unfinished write goes back with its prompt.
                self._set_state_if_active(job.id, JobState.QUEUED)
                return False
            if not parked:
                self._fail_job(
                    job.id, write_error or "no idle window: oMLX never went quiet in time"
                )
            return False
        try:
            self.omlx.unload(model_id)
        except OmlxUnsupported:
            pass
        except OmlxError as exc:
            if not parked:
                self._fail_job(job.id, write_error or f"unload failed for {model_id}: {exc}")
            return False
        if not self._confirm_unloaded([model_id]):
            if not parked:
                self._fail_job(job.id, write_error or "model did not unload")
            return False
        if parked:
            # The reloaded model is gone and the job is parked with its
            # questions; it is not generated this run.
            return False
        # The reloaded model is gone; now report the write outcome.
        if write_error:
            self._fail_job(job.id, write_error)
            return False
        return not became_terminal

    def _end_run(self, recorded: list[str]) -> None:
        """Restore exactly the recorded models (once) and clear state.json.

        Skips any recorded model that is already loaded, so a model someone
        reloaded during the image is never loaded twice (brief step 8).

        If a restore fails, state.json is kept (m9) so the next start retries
        the restore through crash recovery; nothing is silently discarded and
        nothing pretends to be logged (there is no logging infrastructure).
        """
        if not self._release_prompt_model(recorded):
            # Loading the recorded models next to it could exhaust the memory.
            # state.json stays, so the next run or start finishes the job.
            return
        restore_failed = False
        for model_id in recorded:
            try:
                if not self.omlx.is_loaded(model_id):
                    self.omlx.load(model_id)
            except OmlxUnsupported:
                continue
            except OmlxError:
                restore_failed = True
        if not restore_failed:
            self._clear_state()

    def _release_prompt_model(self, recorded: list[str]) -> bool:
        """Make sure the prompt model this run loaded is gone. True when it is.

        Normally it was unloaded right after writing. A failure, a cancel or a
        stop in between can leave it loaded.
        """
        model_id, self._run_prompt_model = self._run_prompt_model, ""
        if not model_id or model_id in recorded:
            return True
        return self._unload_when_quiet(model_id)

    def _unload_when_quiet(self, model_id: str) -> bool:
        """Unload one model at the next quiet moment, also while stopping."""
        try:
            if not self.omlx.is_loaded(model_id):
                return True
            if not self._wait_for_quiescence(ignore_stop=True):
                return False
            self.omlx.unload(model_id)
        except (OmlxUnreachable, OmlxUnsupported):
            return True
        except OmlxError:
            return False
        return self._confirm_unloaded([model_id])

    def _wait_for_quiescence(self, ignore_stop: bool = False) -> bool:
        """Wait until oMLX has had no active request for the grace period.

        Returns True if a quiet window was found, False on timeout or stop.
        Never returns while a request is active (oMLX would abort it). If the
        status endpoint errors, the active count is unknown and is treated as
        *not* quiet (m8): Dream keeps waiting rather than risking an unload
        mid-request.
        """
        max_wait = self.settings.memory.max_wait_seconds
        grace = self.settings.memory.grace_period_seconds
        if ignore_stop:
            # Used while stopping or starting, where nobody can wait for long.
            max_wait, grace = min(max_wait, RELEASE_TIMEOUT), min(grace, 1.0)
        deadline = time.time() + max_wait
        quiet_since: float | None = None
        while True:
            if self._stop_event.is_set() and not ignore_stop:
                return False
            if time.time() >= deadline:
                return False
            try:
                active = self.omlx.active_requests()
            except OmlxError:
                active = None  # cannot tell; do NOT assume quiet
            now = time.time()
            if active == 0:
                if quiet_since is None:
                    quiet_since = now
                elif now - quiet_since >= grace:
                    return True
            else:
                # Active request, or unknown: reset the quiet timer.
                quiet_since = None
            time.sleep(POLL_INTERVAL)

    def _confirm_unloaded(self, model_ids: list[str]) -> bool:
        """Poll the status endpoint until every recorded model is gone."""
        if not model_ids:
            return True
        deadline = time.time() + self.unload_confirm_timeout
        while time.time() < deadline:
            try:
                loaded = set(self.omlx.loaded_model_ids())
            except OmlxError:
                return False
            if not any(m in loaded for m in model_ids):
                return True
            time.sleep(POLL_INTERVAL)
        return False

    def _unload_before_image(self, job: Job) -> bool:
        """Issue #4 items 2 and 3: free any loaded model before an image.

        A mid-run prompt write reloads the chat model, and oMLX may load its
        default model when none is named; a quiescence timeout in either path
        leaves the model in memory. Before every image, ask oMLX what is
        actually loaded (not what Dream loaded) and free it: wait for a quiet
        window, unload, confirm. On a quiescence timeout, fail the job rather
        than unload -- a request may still be active and would be cut off.
        On a stop, the job goes back to QUEUED instead (issue #4 item 1).
        Returns True if the image may start, False if the job was failed or
        the engine is stopping.
        """
        if not (self.settings.memory.enabled and self.omlx is not None):
            return True
        try:
            loaded = self.omlx.loaded_model_ids()
        except OmlxUnreachable:
            # Nothing is listening, so nothing is loaded; make the image.
            return True
        except OmlxError as exc:
            self._fail_job(job.id, f"could not read loaded models: {exc}")
            return False
        if not loaded:
            return True
        if not self._wait_for_quiescence():
            if self._stop_event.is_set():
                # Issue #4 item 1: a stop is not a failure. The job goes back
                # to QUEUED with its prompt so the next start re-queues it.
                self._set_state_if_active(job.id, JobState.QUEUED)
                return False
            self._fail_job(job.id, "no idle window: oMLX never went quiet in time")
            return False
        for model_id in loaded:
            try:
                self.omlx.unload(model_id)
            except OmlxUnsupported:
                continue
            except OmlxError as exc:
                self._fail_job(job.id, f"unload failed for {model_id}: {exc}")
                return False
        if not self._confirm_unloaded(loaded):
            self._fail_job(job.id, "model did not unload")
            return False
        return True

    def _write_state(
        self,
        recorded: list[str],
        run_active: bool,
        worker_pid: int = 0,
        worker_started_at: float = 0.0,
    ) -> None:
        state = {
            "run_active": run_active,
            "recorded_models": recorded,
            "worker_pid": worker_pid,
            "worker_started_at": worker_started_at,
            "prompt_model": self._run_prompt_model,
        }
        try:
            self._state_file.parent.mkdir(parents=True, exist_ok=True)
            self._state_file.write_text(json.dumps(state))
        except OSError:
            pass  # never let state persistence crash the run

    def _on_worker_start(self, pid: int | None) -> None:
        """Rewrite state.json with the live worker pid once the subprocess is up.

        This is the C1 fix: _begin_run writes state before the worker exists
        (pid 0), so without this callback a crash mid-image would leave no pid
        to kill. Called by the worker via the ``on_start`` hook right after
        Popen. Only written when memory handling is on (m10): with memory off
        there is no state.json to recover from.
        """
        if not (self.settings.memory.enabled and self.omlx is not None):
            return
        self._write_state(
            self._run_recorded,
            run_active=True,
            worker_pid=pid or 0,
            worker_started_at=time.time() if pid else 0.0,
        )

    def _clear_state(self) -> None:
        try:
            if self._state_file.exists():
                self._state_file.unlink()
        except OSError:
            pass

    def _pending_restore(self) -> tuple[list[str], str]:
        """Models a previous run/recovery still owes a restore (issue #1 item 7).

        Reads state.json: while a run is active its recorded_models are the
        models that must be loaded again. An empty list means nothing is owed.
        The second value is the prompt model that run had loaded, if any.
        """
        try:
            state = json.loads(self._state_file.read_text())
        except (json.JSONDecodeError, OSError):
            return [], ""
        if not isinstance(state, dict) or not state.get("run_active"):
            return [], ""
        models = state.get("recorded_models", []) or []
        return [m for m in models if isinstance(m, str)], str(state.get("prompt_model") or "")

    def _recover_from_crash(self) -> None:
        """On startup, restore models and kill an orphaned worker from state.json.

        If a previous Dream was killed mid-image, state.json holds the recorded
        models and the worker's PID. Restore the models and make sure no worker
        is left running (brief: "Dream is killed during an image and started
        again: models are restored, and no worker is left running").

        Model restore is skipped when ``memory.enabled`` is false (m10): with
        memory off there is nothing to hand back. The orphaned worker is still
        killed, because a stray image process holds memory regardless.
        """
        if not self._state_file.exists():
            return
        try:
            state = json.loads(self._state_file.read_text())
        except (json.JSONDecodeError, OSError):
            self._clear_state()
            return
        if not isinstance(state, dict) or not state.get("run_active"):
            self._clear_state()
            return
        recorded = state.get("recorded_models", []) or []
        worker_pid = int(state.get("worker_pid", 0) or 0)
        if worker_pid:
            self._kill_worker(worker_pid)
        memory_on = self.settings.memory.enabled and self.omlx is not None
        restore_ok = True
        prompt_model = str(state.get("prompt_model") or "")
        if memory_on and prompt_model and prompt_model not in recorded:
            # Dream died while its prompt model was loaded: that one goes first.
            restore_ok = self._unload_when_quiet(prompt_model)
        if memory_on and recorded and restore_ok:
            for model_id in recorded:
                try:
                    if not self.omlx.is_loaded(model_id):
                        self.omlx.load(model_id)
                except OmlxUnsupported:
                    continue  # server lacks the endpoint: nothing to restore
                except OmlxError:
                    restore_ok = False
        # Issue #1 item 7: keep state.json when the restore could not complete
        # (oMLX unreachable or a load failed) so the next start retries it.
        # Clearing it here would forget the models forever.
        if restore_ok:
            self._clear_state()

    def _recover_jobs(self) -> None:
        """Re-queue jobs interrupted by a restart (issue #1 item 3).

        Queued jobs go back into the queue in their original order; jobs that
        were in progress (writing_prompt / unloading / generating) are failed
        with a clear "interrupted by restart" message. Uses update_if_active so
        a terminal state is never clobbered.
        """
        for job in self.store.recoverable_jobs():
            if job.state == JobState.QUEUED:
                with self._lock:
                    self._queue.append(job.id)
            else:
                # writing_prompt / unloading / generating: interrupted by the
                # restart. Fail it so the row does not linger non-terminal.
                job.state = JobState.FAILED
                job.error = "interrupted by restart"
                job.updated_at = time.time()
                self.store.update_if_active(job)

    @staticmethod
    def _is_dream_worker(pid: int) -> bool:
        """True if the process with this pid looks like a Dream image worker.

        Guards against killing an unrelated process whose pid was recycled by
        the OS (m11): the command line must mention the worker script.
        """
        try:
            out = subprocess.run(
                ["ps", "-p", str(pid), "-o", "command="],
                capture_output=True,
                text=True,
                timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            return False
        if out.returncode != 0:
            return False
        return any(f"{name}.py" in out.stdout for name in WORKER_SCRIPTS)

    @staticmethod
    def _kill_worker(pid: int) -> None:
        """Terminate then kill an orphaned worker process; ignore if already gone.

        Only kills the pid if it still looks like a Dream worker (m11).
        """
        if not DreamEngine._is_dream_worker(pid):
            return
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            return  # already dead
        for _ in range(50):
            try:
                os.kill(pid, 0)  # probe: alive?
            except OSError:
                return  # dead
            time.sleep(0.05)
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass

    # --- job processing ---

    def _process_job(self, job: Job) -> None:
        """Ensure the prompt, run the worker, and record the outcome."""
        if job.state is JobState.WAITING_INPUT:
            # Parked, waiting for the user's answers (questions-feature-plan
            # §6.3). Parked jobs are out of the queue; the run loop moves on
            # to the next job.
            return
        if self._needs_model(job):
            # A job that arrived mid-run (after the LLM was unloaded) gets its
            # prompt written here (M3); run-start jobs were written by
            # _write_prompts before the unload.
            if not self._write_prompt_midrun(job):
                return
            fresh = self.store.get(job.id)
            if fresh is None or fresh.state.is_terminal:
                return
            job = fresh
        # Issue #4 items 2 and 3: before every image, make sure no model is
        # loaded. A mid-run prompt write can reload the chat model (or oMLX
        # can load its default model), and a quiescence timeout there leaves
        # it in memory. Free it now so an image never starts with a language
        # model resident; if it cannot be freed, fail the job, do not generate.
        if not self._unload_before_image(job):
            return
        if job.kind is JobKind.UPSCALE:
            worker = self.upscaler
            spec, problem = self._build_upscale_spec(job)
            if problem:
                self._fail_job(job.id, problem)
                return
        elif job.kind is JobKind.REFERENCE:
            worker = self.reference_worker
            spec, problem = self._build_reference_spec(job)
            if problem:
                self._fail_job(job.id, problem)
                return
        elif job.kind is JobKind.MODEL3D:
            worker = self.model3d_worker
            spec, problem = self._build_model3d_spec(job)
            if problem:
                self._fail_job(job.id, problem)
                return
        else:
            worker, spec = self.worker, self._build_spec(job)
        job.state = JobState.GENERATING
        job.started_at = job.updated_at = time.time()
        # Conditional write (issue #1 item 4): a cancel that landed while the
        # prompt was being written (or between the read and here) must not be
        # overwritten. If the job became terminal, do not run it.
        if not self.store.update_if_active(job):
            return
        with self._lock:
            self._current_job_id = job.id
            self._current_worker = worker
        # Recent per-step durations, for the ETA (M1).
        recent_steps: deque[float] = deque(maxlen=5)

        def on_progress(event) -> None:
            current = self.store.get(job.id)
            if current is None or current.state.is_terminal:
                return
            if event.step_seconds > 0:
                recent_steps.append(event.step_seconds)
            current.step = event.step
            current.total_steps = event.total
            if recent_steps and event.total > event.step:
                avg = sum(recent_steps) / len(recent_steps)
                current.eta_seconds = (event.total - event.step) * avg
            current.updated_at = time.time()
            # Conditional write (m7): never clobber a terminal state.
            self.store.update_if_active(current)

        if worker is None:
            result = WorkerResult(error="no image worker configured")
        else:
            worker.reset_cancel()

            # Re-check the cancel flag (issue #1 item 4): a cancel that landed
            # after the worker was made current but before/during reset_cancel()
            # would otherwise be wiped by reset_cancel() (which only clears the
            # worker's event). The flag survives reset_cancel(), so this guard
            # makes it impossible for a cancelled job to reach worker.run.
            with self._lock:
                if job.id in self._cancel_flags:
                    self._current_job_id = ""
                    self._current_worker = None
                    return
            result = worker.run(
                spec,
                on_start=self._on_worker_start,
                on_progress=on_progress,
            )
        with self._lock:
            self._current_job_id = ""
            self._current_worker = None
        # Re-read: cancel() may already have marked the job terminal.
        current = self.store.get(job.id)
        if current is None or current.state.is_terminal:
            return
        if result.cancelled:
            current.state = JobState.CANCELLED
        elif result.done:
            current.state = JobState.DONE
            current.path = result.path
            current.peak_memory_gb = result.peak_memory_gb
        else:
            current.state = JobState.FAILED
            current.error = result.error
        current.updated_at = time.time()
        if self.store.update_if_active(current):
            self._run_hook(current)
            if (current.state is JobState.DONE and current.followup_model3d
                    and current.kind is JobKind.IMAGE):
                self._create_model3d_followup(current)

    def _build_spec(self, job: Job) -> dict:
        m = self.settings.mode(job.mode)
        return {
            "prompt": job.prompt,
            "negative_prompt": job.negative_prompt,
            "seed": job.seed,
            "width": job.width,
            "height": job.height,
            "steps": m.steps,
            "guidance": m.guidance,
            "turbo_adapter": m.turbo_adapter,
            "model_path": self.settings.model_path,
            "adapter_path": self.settings.turbo_adapter or "",
            "output_path": str(self.drafts_dir / f"{job.id}.png"),
            "mode": job.mode,
            "simulate": job.simulate,
        }

    def _build_upscale_spec(self, job: Job) -> tuple[dict, str]:
        """The upscale worker's spec, or the reason there is none.

        The source is looked up now, not at submit: saving it moves the file.
        """
        src = self.store.get(job.source_job_id)
        if src is None or not src.path or not Path(src.path).is_file():
            return {}, f"the image of job {job.source_job_id} is gone"
        return {
            "source_path": src.path,
            "factor": job.factor,
            "seed": job.seed,
            "model_path": self.settings.upscale_model,
            "output_path": str(self.drafts_dir / f"{job.id}.png"),
            "simulate": job.simulate,
        }, ""

    def _build_reference_spec(self, job: Job) -> tuple[dict, str]:
        """The reference worker's spec, or the reason there is none.

        The reference images are looked up now, not at submit: a file removed
        between the two fails the job instead of the worker crashing on it.
        Steps and guidance come from the default mode, as a reference job has
        no mode of its own to carry them.
        """
        missing = [p for p in job.reference_paths if not Path(p).is_file()]
        if missing:
            return {}, f"the reference image {missing[0]} is gone"
        m = self.settings.mode(None)
        return {
            "prompt": job.prompt,
            "negative_prompt": job.negative_prompt,
            "seed": job.seed,
            "width": job.width,
            "height": job.height,
            "steps": m.steps,
            "guidance": m.guidance,
            "model_path": self.settings.model_path,
            "image_paths": list(job.reference_paths),
            "output_path": str(self.drafts_dir / f"{job.id}.png"),
            "simulate": job.simulate,
        }, ""

    def _build_model3d_spec(self, job: Job) -> tuple[dict, str]:
        """The 3D worker's spec, or the reason there is none.

        The source image is looked up now, not at submit: saving the source
        moves its file. Resolution and texture size are constants: 1024 is
        the only resolution of the single-view model.
        """
        src = full = ""
        if job.input_image_path:
            src = job.input_image_path
            if not Path(src).is_file():
                return {}, f"the image {src} is gone"
        else:
            src_job = self.store.get(job.source_job_id)
            if src_job is not None and src_job.kind is JobKind.MODEL3D:
                full = self._full_model(src_job)
                if full is None:
                    return {}, f"the full model of job {job.source_job_id} is gone"
            elif (src_job is None or not src_job.path
                    or not Path(src_job.path).is_file()):
                return {}, f"the image of job {job.source_job_id} is gone"
            else:
                src = src_job.path
        if job.polygons and not full:
            job.full_path = str(self.drafts_dir / f"{job.id}-full.glb")
        return {
            "engine_path": self.settings.model3d_engine,
            "model_path": self.settings.model3d_model,
            "swift_path": SWIFT,
            "reducer_path": self.settings.model3d_reducer,
            "input_image_path": src,
            "source_model_path": full,
            "polygons": job.polygons,
            "full_path": job.full_path,
            "output_path": str(self.drafts_dir / f"{job.id}.glb"),
            "seed": job.seed,
            "resolution": 1024,
            "texture": job.texture,
            "texture_size": 2048,
            "simulate": job.simulate,
        }, ""

    @staticmethod
    def _full_model(job: Job) -> str | None:
        """The unreduced model of a 3D job, or None when there is no such file."""
        path = job.full_path or ("" if job.polygons else job.path)
        return path if path and Path(path).is_file() else None

    def _create_model3d_followup(self, image_job: Job) -> None:
        """Spawn the 3D job a description-first image job was tagged for.

        Called when the image job reaches DONE, so the 3D job's source is
        already finished and it is immediately eligible for the run loop.
        """
        now = time.time()
        job3d = Job(
            id=uuid.uuid4().hex,
            created_at=now,
            updated_at=now,
            state=JobState.QUEUED,
            mode="model3d",
            kind=JobKind.MODEL3D,
            seed=_random_seed(),
            texture=image_job.texture,
            polygons=image_job.polygons,
            asset_format="glb",
            source_job_id=image_job.id,
            content_checked=True,  # the source image passed the rule
        )
        self.store.insert(job3d)
        with self._lock:
            self._queue.append(job3d.id)
            self._lock.notify()

    def _fail_job(self, job_id: str, reason: str) -> None:
        job = self.store.get(job_id)
        if job is None or job.state.is_terminal:
            return
        job.state = JobState.FAILED
        job.error = reason
        job.updated_at = time.time()
        if self.store.update_if_active(job):
            self._run_hook(job)

    def _fail_queued(self, reason: str) -> None:
        with self._lock:
            ids = list(self._queue)
            self._queue.clear()
        for job_id in ids:
            self._fail_job(job_id, reason)

    def _run_hook(self, job: Job) -> None:
        """Run the configured DREAM_HOOK command when a job ends (M2).

        Fire-and-forget: the hook must never block or crash the engine. The
        job id, status, path and error are passed as environment variables.
        """
        hook = self.settings.hook
        if not hook:
            return
        env = os.environ.copy()
        env["DREAM_JOB_ID"] = job.id
        env["DREAM_JOB_STATUS"] = job.state.value
        env["DREAM_JOB_PATH"] = job.path or ""
        env["DREAM_JOB_ERROR"] = job.error or ""
        try:
            subprocess.Popen(
                hook,
                shell=True,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
            )
        except OSError:
            pass  # a broken hook must never break the engine

    def _set_state_if_active(self, job_id: str, state: JobState) -> None:
        """Set a job's state only while it is not terminal (m2 helper).

        A parked job (waiting_input) is never marked UNLOADING: the engine is
        not working on it, and marking it would un-park it. The run machinery
        must not disturb a job that is waiting for the user's answers; only
        ``answer`` and ``cancel`` move it out of waiting_input. A stop still
        puts it back to QUEUED (issue #4 item 1).
        """
        job = self.store.get(job_id)
        if job is None or job.state.is_terminal:
            return
        if job.state is JobState.WAITING_INPUT and state is JobState.UNLOADING:
            return
        job.state = state
        job.updated_at = time.time()
        self.store.update_if_active(job)

    # --- internals ---

    def _require(self, job_id: str) -> Job:
        job = self.store.get(job_id)
        if job is None:
            raise JobNotFound(job_id)
        return job

    def _create_job(
        self,
        *,
        prompt: str = "",
        description: str = "",
        mode: str | None = None,
        seed: int | None = None,
        width: int | None = None,
        height: int | None = None,
        negative_prompt: str | None = None,
        edit_base_prompt: str = "",
        edit_instruction: str = "",
        source_job_id: str = "",
        followup_model3d: bool = False,
        texture: bool = True,
        polygons: int = 0,
        simulate: str = "",
    ) -> Job:
        m = self.settings.mode(mode)
        if not prompt and not description and not edit_base_prompt:
            raise DreamError(
                "a job needs a finished prompt, a description, or an edit base"
            )
        # Issue #1 item 10: bound the numeric inputs at the source so every
        # interface gets a clean DreamError (the API maps it to 400) instead
        # of a 500 or a silently nonsense image. A seed outside [0, 2**63)
        # overflowed SQLite at insert time; negative or absurd sizes were
        # accepted without complaint.
        if seed is not None and not 0 <= seed < 2**63:
            raise DreamError(
                f"seed must be a non-negative integer below 2**63, got {seed}"
            )
        for name, value in (("width", width), ("height", height)):
            if value is not None and not MIN_SIZE <= value <= MAX_SIZE:
                raise DreamError(
                    f"{name} must be between {MIN_SIZE} and {MAX_SIZE}, got {value}"
                )
        if seed is None:
            seed = _random_seed()
        job = Job(
            id=uuid.uuid4().hex,
            created_at=time.time(),
            updated_at=time.time(),
            state=JobState.QUEUED,
            mode=m.name,
            prompt=prompt,
            description=description,
            edit_base_prompt=edit_base_prompt,
            edit_instruction=edit_instruction,
            negative_prompt=(
                negative_prompt if negative_prompt is not None else m.negative_prompt
            ),
            seed=seed,
            width=width or DEFAULT_WIDTH,
            height=height or DEFAULT_HEIGHT,
            saved=False,
            path="",
            error="",
            source_job_id=source_job_id,
            followup_model3d=followup_model3d,
            texture=texture,
            polygons=polygons,
            simulate=simulate,
        )
        if content_rule.check(self._rule_texts(job), job.negative_prompt) is Verdict.REFUSE:
            # Clear without a model, so nothing is unloaded for it.
            job.state = JobState.FAILED
            job.error = content_rule.REFUSED
            self.store.insert(job)
            self._run_hook(job)
            return job
        return self._enqueue(job)

    def _enqueue(self, job: Job) -> Job:
        self.store.insert(job)
        with self._lock:
            self._queue.append(job.id)
            self._lock.notify()  # wake the processing thread
        return job


def _png_size(path: Path) -> tuple[int, int] | None:
    """Width and height from a PNG header, or None if it is not a PNG."""
    try:
        with path.open("rb") as fh:
            head = fh.read(24)
    except OSError:
        return None
    if len(head) < 24 or not head.startswith(b"\x89PNG\r\n\x1a\n"):
        return None
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")


def _random_seed() -> int:
    """A non-negative seed in the range diffusion models expect."""
    return random.getrandbits(63)
