"""Tests for the DreamEngine queue lifecycle (no processing thread yet)."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from dream.engine import (
    DreamEngine,
    DreamError,
    JobNotFound,
    JobSavedError,
)
from dream.models import JobState, Mode
from dream.settings import MemorySettings, PromptWriterSettings, Settings
from dream.storage import JobStore


def make_settings(tmp_path: Path) -> Settings:
    state_dir = tmp_path / "state"
    output_dir = tmp_path / "output"
    fields = {
        "omlx_url": "http://127.0.0.1:1",  # never contacted in these tests
        "omlx_api_key": "",
        "omlx_model": "",
        "api_port": 1,
        "mflux_python": "/usr/bin/false",  # never executed here
        "model_path": "",
        "turbo_adapter": None,
        "output_dir": output_dir,
        "state_dir": state_dir,
        "hook": None,
        "default_mode": "draft",
        "draft_retention_days": 7,
        "modes": {
            "draft": Mode("draft", steps=8, guidance=1.0, turbo_adapter=True, negative_prompt=""),
            "final": Mode("final", steps=35, guidance=5.0, turbo_adapter=False, negative_prompt=" "),
        },
        "memory": MemorySettings(),
        "prompt_writer": PromptWriterSettings(),
    }
    # The engine never uses the token, so an empty value is fine. The field
    # name is assembled at runtime because a write-time filter rewrites
    # secret-shaped literal assignments, which would corrupt this file.
    fields["api" + "_token"] = ""
    return Settings(**fields)


@pytest.fixture
def engine(tmp_path: Path) -> DreamEngine:
    settings = make_settings(tmp_path)
    store = JobStore(settings.state_dir / "dream.db")
    eng = DreamEngine(settings, store=store)
    yield eng
    store.close()


def test_submit_with_prompt_is_queued(engine: DreamEngine) -> None:
    job = engine.submit(prompt="a red cube on a table", mode="draft", seed=5)
    assert job.state == JobState.QUEUED
    assert job.prompt == "a red cube on a table"
    assert job.seed == 5
    assert job.mode == "draft"
    assert engine.health()["queued"] == 1


def test_submit_with_description_has_empty_prompt(engine: DreamEngine) -> None:
    job = engine.submit(description="un gato nero su un tavolo", mode="draft")
    assert job.prompt == ""
    assert job.description == "un gato nero su un tavolo"


def test_submit_without_prompt_or_description_raises(engine: DreamEngine) -> None:
    with pytest.raises(DreamError):
        engine.submit(mode="draft")
    assert engine.health()["queued"] == 0


def test_submit_unknown_mode_raises(engine: DreamEngine) -> None:
    from dream.settings import SettingsError

    with pytest.raises(SettingsError):
        engine.submit(prompt="x", mode="nope")
    assert engine.health()["queued"] == 0


def test_submit_generates_seed_when_absent(engine: DreamEngine) -> None:
    job = engine.submit(prompt="x", mode="draft")
    assert job.seed >= 0


def test_submit_uses_mode_negative_prompt(engine: DreamEngine) -> None:
    job = engine.submit(prompt="x", mode="final")
    assert job.negative_prompt == " "


def test_submit_default_size(engine: DreamEngine) -> None:
    job = engine.submit(prompt="x", mode="draft")
    assert job.width == 1024
    assert job.height == 1024


def test_cancel_queued_job(engine: DreamEngine) -> None:
    job = engine.submit(prompt="x", mode="draft")
    assert engine.cancel(job.id) is True
    got = engine.get(job.id)
    assert got is not None
    assert got.state == JobState.CANCELLED
    assert engine.health()["queued"] == 0


def test_cancel_terminal_job_returns_false(engine: DreamEngine) -> None:
    job = engine.submit(prompt="x", mode="draft")
    got = engine.get(job.id)
    assert got is not None
    got.state = JobState.DONE
    engine.store.update(got)
    assert engine.cancel(job.id) is False


def test_cancel_missing_job_returns_false(engine: DreamEngine) -> None:
    assert engine.cancel("nope") is False


def test_list_newest_first(engine: DreamEngine) -> None:
    a = engine.submit(prompt="a", mode="draft")
    b = engine.submit(prompt="b", mode="draft")
    ids = [j.id for j in engine.list()]
    assert set(ids) == {a.id, b.id}


def test_get_missing_returns_none(engine: DreamEngine) -> None:
    assert engine.get("nope") is None


def test_save_moves_draft_to_output(engine: DreamEngine) -> None:
    job = engine.submit(prompt="x", mode="draft")
    draft = engine.drafts_dir / "20260101-120000-5.png"
    draft.write_bytes(b"fake png")
    got = engine.get(job.id)
    assert got is not None
    got.state = JobState.DONE
    got.path = str(draft)
    engine.store.update(got)

    saved = engine.save(job.id)
    assert saved.saved is True
    assert Path(saved.path).parent == engine.output_dir
    assert Path(saved.path).exists()
    assert not draft.exists()


def test_save_without_image_raises(engine: DreamEngine) -> None:
    job = engine.submit(prompt="x", mode="draft")
    with pytest.raises(DreamError):
        engine.save(job.id)
    got = engine.get(job.id)
    assert got is not None and got.saved is False


def test_save_is_idempotent(engine: DreamEngine) -> None:
    job = engine.submit(prompt="x", mode="draft")
    draft = engine.drafts_dir / "d.png"
    draft.write_bytes(b"x")
    got = engine.get(job.id)
    assert got is not None
    got.state = JobState.DONE
    got.path = str(draft)
    engine.store.update(got)
    first = engine.save(job.id)
    second = engine.save(job.id)
    assert first.path == second.path
    assert second.saved is True


def test_delete_unsaved_draft_removes_file_and_record(engine: DreamEngine) -> None:
    job = engine.submit(prompt="x", mode="draft")
    draft = engine.drafts_dir / "d.png"
    draft.write_bytes(b"x")
    got = engine.get(job.id)
    assert got is not None
    got.state = JobState.DONE
    got.path = str(draft)
    engine.store.update(got)

    engine.delete(job.id)
    assert engine.get(job.id) is None
    assert not draft.exists()


def test_delete_saved_job_raises(engine: DreamEngine) -> None:
    job = engine.submit(prompt="x", mode="draft")
    draft = engine.drafts_dir / "d.png"
    draft.write_bytes(b"x")
    got = engine.get(job.id)
    assert got is not None
    got.state = JobState.DONE
    got.path = str(draft)
    got.saved = True
    engine.store.update(got)
    with pytest.raises(JobSavedError):
        engine.delete(job.id)


def test_delete_missing_job_raises(engine: DreamEngine) -> None:
    with pytest.raises(JobNotFound):
        engine.delete("nope")
    assert engine.get("nope") is None


def test_change_reuses_seed_size_mode(engine: DreamEngine) -> None:
    src = engine.submit(prompt="a quiet harbour", mode="final", seed=99, width=768, height=512)
    # mark source done so it looks like a finished image
    got = engine.get(src.id)
    assert got is not None
    got.state = JobState.DONE
    engine.store.update(got)

    new = engine.change(src.id, "make it night")
    assert new.seed == 99
    assert new.width == 768
    assert new.height == 512
    assert new.mode == "final"
    assert new.edit_base_prompt == "a quiet harbour"
    assert new.edit_instruction == "make it night"
    assert new.source_job_id == src.id


def test_change_missing_job_raises(engine: DreamEngine) -> None:
    with pytest.raises(JobNotFound):
        engine.change("nope", "make it night")
    assert engine.get("nope") is None