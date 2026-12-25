"""DreamEngine — the one class that owns the queue, results and state.

This is the modern replacement for the old TUI's ``App``: queue, job history
and state live in a single object, and the HTTP API, CLI and MCP server are all
thin clients of it.

This step delivers the queue lifecycle: submit, cancel, list, get, save,
delete, change and health, all persisted through :class:`~dream.storage.JobStore`.
The background processing thread and the memory unload/restore orchestration
arrive with the memory-handling step; until then jobs are enqueued but not yet
run.
"""

from __future__ import annotations

import random
import shutil
import threading
import time
import uuid
from collections import deque
from pathlib import Path

from dream.models import Job, JobState
from dream.settings import Settings
from dream.storage import JobStore

# Fallback image size when a job does not specify one. Made configurable later
# if a use case demands it; the API/CLI always pass explicit sizes.
DEFAULT_WIDTH = 1024
DEFAULT_HEIGHT = 1024


class DreamError(Exception):
    """Base class for engine errors surfaced to the interfaces."""


class JobNotFound(DreamError):
    """No job with the given id exists."""


class JobSavedError(DreamError):
    """Attempted to delete a saved job; saved images are never deleted."""


class DreamEngine:
    """Owns the job queue, the SQLite history and the draft/output folders."""

    def __init__(self, settings: Settings, store: JobStore | None = None):
        self.settings = settings
        self.store = store or JobStore(settings.state_dir / "dream.db")
        self.drafts_dir = settings.state_dir / "drafts"
        self.drafts_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir = settings.output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._queue: deque[str] = deque()
        self._lock = threading.Lock()
        # Job ids the processing loop should abort (set by cancel during a run).
        self._cancel_flags: set[str] = set()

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
        return self._create_job(
            mode=src.mode,
            seed=src.seed,
            width=src.width,
            height=src.height,
            edit_base_prompt=src.prompt,
            edit_instruction=instruction,
            source_job_id=source_job_id,
        )

    def cancel(self, job_id: str) -> bool:
        """Cancel a job. Returns True if it was cancelled, False otherwise.

        A queued job is removed from the queue and marked cancelled. A job that
        is already generating gets a cancel flag the processing loop checks; it
        is still marked cancelled here. Terminal jobs are left untouched.
        """
        job = self.store.get(job_id)
        if job is None or job.state.is_terminal:
            return False
        with self._lock:
            if job_id in self._queue:
                self._queue.remove(job_id)
            self._cancel_flags.add(job_id)
        job.state = JobState.CANCELLED
        job.updated_at = time.time()
        self.store.update(job)
        return True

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
        shutil.move(str(src), str(dst))
        job.path = str(dst)
        job.saved = True
        job.updated_at = time.time()
        self.store.update(job)
        return job

    def delete(self, job_id: str) -> None:
        """Delete a job. Saved jobs are refused; saved images are never deleted.

        Unsaved drafts have their file removed; failed/cancelled/queued jobs
        just lose their record.
        """
        job = self._require(job_id)
        if job.saved:
            raise JobSavedError(f"job {job_id} is saved and cannot be deleted")
        if job.path:
            try:
                Path(job.path).unlink()
            except FileNotFoundError:
                pass
        with self._lock:
            if job_id in self._queue:
                self._queue.remove(job_id)
            self._cancel_flags.discard(job_id)
        self.store.delete(job_id)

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
        simulate: str = "",
    ) -> Job:
        m = self.settings.mode(mode)
        if not prompt and not description and not edit_base_prompt:
            raise DreamError(
                "a job needs a finished prompt, a description, or an edit base"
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
            simulate=simulate,
        )
        self.store.insert(job)
        with self._lock:
            self._queue.append(job.id)
        return job


def _random_seed() -> int:
    """A non-negative seed in the range diffusion models expect."""
    return random.getrandbits(63)