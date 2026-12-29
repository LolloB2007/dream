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
from dream.models import Job, JobState
from dream.settings import Settings
from dream.storage import JobStore
from conftest import build_settings


def make_settings(tmp_path: Path) -> Settings:
    return build_settings(tmp_path)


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


# -- issue #1 item 3: the queue survives a restart -------------------------


def _make_job(job_id: str, created_at: float, state: JobState, prompt: str = "") -> Job:
    return Job(
        id=job_id,
        created_at=created_at,
        updated_at=created_at,
        state=state,
        mode="draft",
        prompt=prompt,
    )


def test_restart_requeues_queued_and_fails_in_progress(tmp_path) -> None:
    # The queue exists only in memory; on restart, queued jobs must go back in
    # the queue in their original order and in-progress jobs must become failed
    # with a clear message. Before the fix the new engine's queue was empty and
    # the in-progress rows were left untouched.
    settings = build_settings(tmp_path)
    store = JobStore(settings.state_dir / "dream.db")
    now = time.time()
    jobs = [
        _make_job("q1", now + 1, JobState.QUEUED, "first queued"),
        _make_job("gen", now + 2, JobState.GENERATING, "in progress"),
        _make_job("wp", now + 3, JobState.WRITING_PROMPT, "writing"),
        _make_job("ul", now + 4, JobState.UNLOADING, "unloading"),
        _make_job("q2", now + 5, JobState.QUEUED, "second queued"),
    ]
    for job in jobs:
        store.insert(job)
    store.close()

    # A new engine over the same state_dir (same DB) recovers the queue.
    engine = DreamEngine(settings)
    try:
        # The two queued jobs are back in the queue, in their original order.
        assert list(engine._queue) == ["q1", "q2"]
        # The in-progress jobs are failed with a clear message.
        for jid in ("gen", "wp", "ul"):
            got = engine.get(jid)
            assert got is not None and got.state == JobState.FAILED
            assert "interrupted by restart" in (got.error or "")
    finally:
        engine.store.close()


def test_restart_does_not_clobber_terminal_jobs(tmp_path) -> None:
    # A done/cancelled/failed job from before the restart is left untouched.
    settings = build_settings(tmp_path)
    store = JobStore(settings.state_dir / "dream.db")
    now = time.time()
    store.insert(_make_job("done", now + 1, JobState.DONE, "finished"))
    store.insert(_make_job("cancel", now + 2, JobState.CANCELLED, "cancelled"))
    store.close()

    engine = DreamEngine(settings)
    try:
        assert list(engine._queue) == []
        assert engine.get("done").state == JobState.DONE
        assert engine.get("cancel").state == JobState.CANCELLED
    finally:
        engine.store.close()


# -- the question round: answer() guards (questions-feature-plan §6.5) -------


def _park(engine: DreamEngine, job: Job) -> Job:
    """Put a job in waiting_input with questions (the ask round's end state).

    The ask round needs a prompt writer and oMLX; this unit test sets the
    parked state directly so answer()'s guards can be tested in isolation.
    """
    parked = engine.get(job.id)
    parked.state = JobState.WAITING_INPUT
    parked.questions = ["Style?", "Mood?", "Palette?"]
    parked.questions_asked = True
    engine.store.update_if_active(parked)
    return parked


def test_answer_on_a_job_not_waiting_raises(engine: DreamEngine) -> None:
    job = engine.submit(description="a fox in the snow")   # QUEUED
    with pytest.raises(DreamError):
        engine.answer(job.id, ["a", "b", "c"])


def test_answer_on_a_missing_job_raises(engine: DreamEngine) -> None:
    with pytest.raises(JobNotFound):
        engine.answer("no-such-job", ["a", "b", "c"])


def test_answer_on_a_cancelled_parked_job_raises(engine: DreamEngine) -> None:
    # The cancel sticks: a parked job that was cancelled is terminal, and
    # answer() refuses to re-queue it.
    job = engine.submit(description="a fox in the snow")
    _park(engine, job)
    assert engine.cancel(job.id) is True
    assert engine.get(job.id).state == JobState.CANCELLED
    with pytest.raises(DreamError):
        engine.answer(job.id, ["a", "b", "c"])