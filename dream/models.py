"""Core data structures: job states, jobs, and generation modes."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field


class JobState(str, enum.Enum):
    """Lifecycle of an image job.

    ``queued`` -> (``writing_prompt`` | straight to) ``unloading`` ->
    ``generating`` -> ``done`` | ``failed`` | ``cancelled``.

    A description job with the question round on branches out of
    ``writing_prompt`` into ``waiting_input`` (it asked the user preference
    questions and is parked), and returns to ``queued`` once answered.
    """

    QUEUED = "queued"
    WRITING_PROMPT = "writing_prompt"
    WAITING_INPUT = "waiting_input"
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
    """What a job makes: a new image, a larger version of one, a new image
    guided by reference images, or a 3D asset."""

    IMAGE = "image"
    UPSCALE = "upscale"
    REFERENCE = "reference"
    MODEL3D = "model3d"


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
    # One-round preference questions (questions-feature-plan.md). The ask round
    # fills ``questions`` and sets ``questions_asked``; ``answer`` fills
    # ``answers``. ``questions_asked`` is the strict one-round gate: it is set
    # on every ask attempt, whether or not it produced questions.
    questions: list[str] = field(default_factory=list)
    answers: list[str] = field(default_factory=list)
    questions_asked: bool = False
    # Reference image file paths for a reference job (first is the edit
    # source). Empty for other kinds.
    reference_paths: list[str] = field(default_factory=list)
    # --- 3D asset jobs (JobKind.MODEL3D) ---
    # A direct input image file (image-path mode). Empty for chaining and
    # description-first jobs, which resolve the source image from
    # source_job_id at run time.
    input_image_path: str = ""
    # Output format; v1 is glb only.
    asset_format: str = "glb"
    # Full PBR texture bake, on by default; --no-texture clears it.
    texture: bool = True
    # Triangles the finished asset must have; 0 keeps the full model.
    polygons: int = 0
    # The full model, kept beside a reduced one so that another number of
    # polygons takes seconds. Empty when nothing was reduced.
    full_path: str = ""
    # On an IMAGE job: spawn a MODEL3D job when this image reaches DONE
    # (the description-first pipeline). False for every other job.
    followup_model3d: bool = False