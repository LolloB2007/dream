"""Core data structures: job states, jobs, and generation modes."""

from __future__ import annotations

import enum
from dataclasses import dataclass


class JobState(str, enum.Enum):
    """Lifecycle of an image job.

    ``queued`` -> (``writing_prompt`` | straight to) ``unloading`` ->
    ``generating`` -> ``done`` | ``failed`` | ``cancelled``.
    """

    QUEUED = "queued"
    WRITING_PROMPT = "writing_prompt"
    UNLOADING = "unloading"
    GENERATING = "generating"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def is_terminal(self) -> bool:
        """True once a job can no longer change state."""
        return self in (JobState.DONE, JobState.FAILED, JobState.CANCELLED)


class JobKind(str, enum.Enum):
    """What a job makes: a new image, or a larger version of one."""

    IMAGE = "image"
    UPSCALE = "upscale"


@dataclass
class Mode:
    """One generation mode (draft, final, or a user-added one).

    Defined in ``config.toml`` so new modes can be added without code changes.
    """

    name: str
    steps: int
    guidance: float
    turbo_adapter: bool
    negative_prompt: str


@dataclass
class Job:
    """A single image job. Mirrors the ``jobs`` table in SQLite.

    ``saved`` is orthogonal to ``state``: a ``done`` job is a draft until it is
    saved, at which point ``saved`` becomes True and the file moves to the
    output directory.
    """

    id: str
    created_at: float
    updated_at: float
    state: JobState
    mode: str
    prompt: str = ""
    description: str = ""
    edit_base_prompt: str = ""
    edit_instruction: str = ""
    negative_prompt: str = ""
    seed: int = 0
    width: int = 0
    height: int = 0
    saved: bool = False
    path: str = ""
    error: str = ""
    source_job_id: str = ""
    step: int = 0
    total_steps: int = 0
    eta_seconds: float = 0.0
    kind: JobKind = JobKind.IMAGE
    # How many times larger an upscale is; 0 for images.
    factor: int = 0
    # When the worker started. An upscale has no steps, so this is its progress.
    started_at: float = 0.0
    peak_memory_gb: float = 0.0
    # True once the content rule has passed for the texts of this job.
    content_checked: bool = False
    # Test-only hint describing how the fake worker should behave. Empty in
    # production. Never sent to the real worker.
    simulate: str = ""