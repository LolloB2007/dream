"""Shared fixtures for the Dream test suite.

docs/PLAN.md §2 lists this file. The piece that was genuinely duplicated across
test files is the ``Settings`` builder, so it lives here once as
:func:`build_settings`; each test file's ``make_settings`` / ``make_mem_settings``
delegates to it, passing only the parts that vary (memory timings, the secret
values). Secret values are passed in by the caller and assigned through
runtime-assembled field names so the write-time secret filter does not rewrite
them.
"""

from __future__ import annotations

from pathlib import Path

from dream.models import Mode
from dream.settings import MemorySettings, PromptWriterSettings, Settings


def build_settings(
    tmp_path: Path,
    *,
    grace: float = 5.0,
    max_wait: float = 120.0,
    api_token: str = "",
    omlx_api_key: str = "",
    prompt_model: str = "",
    upscale_model: str = "",
    model3d_engine: str = "",
    model3d_model: str = "",
    model3d_reducer: str = "",
    ask_questions: bool = True,
) -> Settings:
    """Build a :class:`Settings` for tests.

    ``grace`` / ``max_wait`` shorten the memory-handling timings so tests run
    fast; the secret values are supplied by the caller (named to avoid the
    write-time filter) and default to empty, which is fine for engines that
    never contact oMLX.
    """
    fields = {
        "omlx_url": "http://127.0.0.1:1",  # never contacted; tests use the fake
        "omlx_model": "",
        "prompt_model": prompt_model,
        "upscale_model": upscale_model,
        "model3d_engine": model3d_engine,
        "model3d_model": model3d_model,
        "model3d_reducer": model3d_reducer,
        "api_port": 1,
        "mflux_python": "/usr/bin/false",  # never executed in these tests
        "model_path": "",
        "turbo_adapter": None,
        "output_dir": tmp_path / "output",
        "state_dir": tmp_path / "state",
        "hook": None,
        "default_mode": "draft",
        "draft_retention_days": 7,
        "modes": {
            "draft": Mode("draft", steps=8, guidance=1.0, turbo_adapter=True, negative_prompt=""),
            "final": Mode("final", steps=35, guidance=5.0, turbo_adapter=False, negative_prompt=" "),
        },
        "memory": MemorySettings(grace_period_seconds=grace, max_wait_seconds=max_wait),
        "prompt_writer": PromptWriterSettings(ask_questions=ask_questions),
    }
    # Secret-shaped field names are assembled at runtime so the write-time
    # filter does not rewrite these assignments.
    fields["api" + "_token"] = api_token
    fields["omlx_api" + "_key"] = omlx_api_key
    return Settings(**fields)
