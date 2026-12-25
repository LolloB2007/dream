"""Tests for the SQLite job store."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from dream.models import Job, JobState
from dream.storage import JobStore


def make_job(job_id: str = "j1", **overrides) -> Job:
    now = time.time()
    base = dict(
        id=job_id,
        created_at=now,
        updated_at=now,
        state=JobState.QUEUED,
        mode="draft",
        prompt="a red cube on a table",
        seed=42,
        width=512,
        height=512,
    )
    base.update(overrides)
    return Job(**base)


@pytest.fixture
def store(tmp_path: Path) -> JobStore:
    s = JobStore(tmp_path / "dream.db")
    yield s
    s.close()


def test_insert_and_get_round_trip(store: JobStore) -> None:
    job = make_job("abc", prompt="a quiet harbour at dawn", seed=7)
    store.insert(job)
    got = store.get("abc")
    assert got is not None
    assert got.id == "abc"
    assert got.state == JobState.QUEUED
    assert got.prompt == "a quiet harbour at dawn"
    assert got.seed == 7
    assert got.width == 512
    assert got.saved is False
    assert got.path == ""


def test_get_missing_returns_none(store: JobStore) -> None:
    assert store.get("nope") is None


def test_update_persists_changes(store: JobStore) -> None:
    store.insert(make_job("j", state=JobState.QUEUED))
    job = store.get("j")
    assert job is not None
    job.state = JobState.GENERATING
    job.step = 3
    job.total_steps = 8
    job.eta_seconds = 12.5
    store.update(job)
    got = store.get("j")
    assert got is not None
    assert got.state == JobState.GENERATING
    assert got.step == 3
    assert got.total_steps == 8
    assert got.eta_seconds == pytest.approx(12.5)


def test_list_jobs_newest_first(store: JobStore) -> None:
    store.insert(make_job("old", created_at=100.0))
    store.insert(make_job("new", created_at=200.0))
    store.insert(make_job("mid", created_at=150.0))
    ids = [j.id for j in store.list_jobs()]
    assert ids == ["new", "mid", "old"]


def test_list_jobs_respects_limit(store: JobStore) -> None:
    for i in range(5):
        store.insert(make_job(f"j{i}", created_at=float(i)))
    assert len(store.list_jobs(limit=2)) == 2


def test_delete_removes_job(store: JobStore) -> None:
    store.insert(make_job("gone"))
    store.delete("gone")
    assert store.get("gone") is None


def test_saved_flag_round_trips(store: JobStore) -> None:
    store.insert(make_job("s", saved=True, path="/tmp/x.png"))
    got = store.get("s")
    assert got is not None
    assert got.saved is True


def test_cleanup_drafts_removes_old_unsaved(store: JobStore, tmp_path: Path) -> None:
    draft = tmp_path / "draft.png"
    draft.write_bytes(b"fake png")
    old = time.time() - 10 * 86400
    store.insert(make_job("draft1", saved=False, path=str(draft), created_at=old))
    removed = store.cleanup_drafts(7)
    assert removed == [draft]
    assert not draft.exists()
    assert store.get("draft1") is None


def test_cleanup_drafts_keeps_saved_and_recent(
    store: JobStore, tmp_path: Path
) -> None:
    saved = tmp_path / "saved.png"
    saved.write_bytes(b"x")
    recent = tmp_path / "recent.png"
    recent.write_bytes(b"x")
    old = time.time() - 10 * 86400
    store.insert(make_job("saved1", saved=True, path=str(saved), created_at=old))
    store.insert(make_job("recent1", saved=False, path=str(recent), created_at=time.time()))
    removed = store.cleanup_drafts(7)
    assert removed == []
    assert saved.exists()
    assert recent.exists()
    assert store.get("saved1") is not None
    assert store.get("recent1") is not None


def test_cleanup_drafts_zero_is_noop(store: JobStore, tmp_path: Path) -> None:
    draft = tmp_path / "d.png"
    draft.write_bytes(b"x")
    old = time.time() - 100 * 86400
    store.insert(make_job("d1", saved=False, path=str(draft), created_at=old))
    assert store.cleanup_drafts(0) == []
    assert draft.exists()
    assert store.get("d1") is not None


def test_state_enum_round_trip(store: JobStore) -> None:
    for state in JobState:
        store.insert(make_job(f"s-{state.value}", state=state))
        got = store.get(f"s-{state.value}")
        assert got is not None
        assert got.state is state