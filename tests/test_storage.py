"""Tests for the SQLite job store."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from dream.models import Job, JobKind, JobState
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


def test_questions_answers_round_trip(store: JobStore) -> None:
    store.insert(make_job(
        "q",
        questions=["style?", "mood?"],
        answers=["watercolor", "gloomy"],
        questions_asked=True,
    ))
    got = store.get("q")
    assert got is not None
    assert got.questions == ["style?", "mood?"]
    assert got.answers == ["watercolor", "gloomy"]
    assert got.questions_asked is True


def test_question_fields_default_empty(store: JobStore) -> None:
    store.insert(make_job("e"))
    got = store.get("e")
    assert got is not None
    assert got.questions == []
    assert got.answers == []
    assert got.questions_asked is False


def test_decode_list() -> None:
    from dream.storage import _decode_list
    assert _decode_list("") == []
    assert _decode_list(None) == []
    assert _decode_list('["a", "b"]') == ["a", "b"]
    assert _decode_list("not json") == []          # corrupt -> []
    assert _decode_list('{"a": 1}') == []           # not a list -> []
    assert _decode_list("[1, 2]") == ["1", "2"]     # coerced to strings


def test_legacy_database_gains_question_columns(tmp_path: Path) -> None:
    import sqlite3
    db = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db))
    # The schema as it existed before the question columns were added.
    conn.execute(
        "CREATE TABLE jobs ("
        "id TEXT PRIMARY KEY, created_at REAL NOT NULL, updated_at REAL NOT NULL,"
        " state TEXT NOT NULL, mode TEXT NOT NULL,"
        " prompt TEXT NOT NULL DEFAULT '', description TEXT NOT NULL DEFAULT '',"
        " edit_base_prompt TEXT NOT NULL DEFAULT '',"
        " edit_instruction TEXT NOT NULL DEFAULT '',"
        " negative_prompt TEXT NOT NULL DEFAULT '',"
        " seed INTEGER NOT NULL DEFAULT 0, width INTEGER NOT NULL DEFAULT 0,"
        " height INTEGER NOT NULL DEFAULT 0, saved INTEGER NOT NULL DEFAULT 0,"
        " path TEXT NOT NULL DEFAULT '', error TEXT NOT NULL DEFAULT '',"
        " source_job_id TEXT NOT NULL DEFAULT '', step INTEGER NOT NULL DEFAULT 0,"
        " total_steps INTEGER NOT NULL DEFAULT 0, eta_seconds REAL NOT NULL DEFAULT 0.0,"
        " simulate TEXT NOT NULL DEFAULT '', content_checked INTEGER NOT NULL DEFAULT 0,"
        " kind TEXT NOT NULL DEFAULT 'image', factor INTEGER NOT NULL DEFAULT 0,"
        " started_at REAL NOT NULL DEFAULT 0.0, peak_memory_gb REAL NOT NULL DEFAULT 0.0)"
    )
    conn.execute(
        "INSERT INTO jobs (id, created_at, updated_at, state, mode)"
        " VALUES ('old', 1.0, 1.0, 'queued', 'draft')"
    )
    conn.commit()
    conn.close()

    store = JobStore(db)  # opens the legacy db and ALTERs in the new columns
    try:
        got = store.get("old")
        assert got is not None
        assert got.questions == []
        assert got.answers == []
        assert got.questions_asked is False
        # The job is fully writable through the migrated schema.
        got.questions = ["palette?"]
        got.questions_asked = True
        assert store.update_if_active(got)
        assert store.get("old").questions == ["palette?"]
    finally:
        store.close()


def test_model3d_fields_round_trip(store: JobStore) -> None:
    store.insert(make_job(
        "m3d",
        kind=JobKind.MODEL3D,
        input_image_path="/tmp/photo.png",
        asset_format="glb",
        texture=True,
    ))
    got = store.get("m3d")
    assert got is not None
    assert got.kind == JobKind.MODEL3D
    assert got.input_image_path == "/tmp/photo.png"
    assert got.asset_format == "glb"
    assert got.texture is True


def test_texture_defaults_true_and_round_trips(store: JobStore) -> None:
    # A job that does not set texture gets the 3D default (True); the boolean
    # survives the round trip in both directions.
    store.insert(make_job("t1"))
    store.insert(make_job("t2", texture=False))
    assert store.get("t1").texture is True
    assert store.get("t2").texture is False


def test_polygons_round_trip(store: JobStore) -> None:
    store.insert(make_job("p", polygons=12000, full_path="/x-full.glb"))
    got = store.get("p")
    assert (got.polygons, got.full_path) == (12000, "/x-full.glb")
    store.insert(make_job("plain3d"))
    assert (store.get("plain3d").polygons, store.get("plain3d").full_path) == (0, "")


def test_cleanup_removes_the_full_model_too(store: JobStore, tmp_path: Path) -> None:
    old = time.time() - 10 * 86400
    files = {n: tmp_path / n for n in ("a.glb", "a-full.glb", "b-full.glb", "c-full.glb")}
    for f in files.values():
        f.write_bytes(b"x")
    store.insert(make_job("a", state=JobState.DONE, created_at=old,
                          path=str(files["a.glb"]), full_path=str(files["a-full.glb"])))
    # Generated, but reducing it failed: only the full model exists.
    store.insert(make_job("b", state=JobState.FAILED, created_at=old,
                          full_path=str(files["b-full.glb"])))
    store.insert(make_job("c", state=JobState.GENERATING, created_at=old,
                          full_path=str(files["c-full.glb"])))
    store.cleanup_drafts(7)
    assert [n for n, f in files.items() if f.exists()] == ["c-full.glb"]


def test_followup_model3d_round_trips(store: JobStore) -> None:
    store.insert(make_job("img", followup_model3d=True))
    assert store.get("img").followup_model3d is True
    # Default is False for ordinary jobs.
    store.insert(make_job("plain"))
    assert store.get("plain").followup_model3d is False


def test_legacy_database_gains_model3d_columns(tmp_path: Path) -> None:
    import sqlite3
    db = tmp_path / "legacy3d.db"
    conn = sqlite3.connect(str(db))
    # The schema as it existed before the 3D columns were added (no
    # reference_paths either, to exercise both migrations at once).
    conn.execute(
        "CREATE TABLE jobs ("
        "id TEXT PRIMARY KEY, created_at REAL NOT NULL, updated_at REAL NOT NULL,"
        " state TEXT NOT NULL, mode TEXT NOT NULL,"
        " prompt TEXT NOT NULL DEFAULT '', description TEXT NOT NULL DEFAULT '',"
        " edit_base_prompt TEXT NOT NULL DEFAULT '',"
        " edit_instruction TEXT NOT NULL DEFAULT '',"
        " negative_prompt TEXT NOT NULL DEFAULT '',"
        " seed INTEGER NOT NULL DEFAULT 0, width INTEGER NOT NULL DEFAULT 0,"
        " height INTEGER NOT NULL DEFAULT 0, saved INTEGER NOT NULL DEFAULT 0,"
        " path TEXT NOT NULL DEFAULT '', error TEXT NOT NULL DEFAULT '',"
        " source_job_id TEXT NOT NULL DEFAULT '', step INTEGER NOT NULL DEFAULT 0,"
        " total_steps INTEGER NOT NULL DEFAULT 0, eta_seconds REAL NOT NULL DEFAULT 0.0,"
        " simulate TEXT NOT NULL DEFAULT '', content_checked INTEGER NOT NULL DEFAULT 0,"
        " kind TEXT NOT NULL DEFAULT 'image', factor INTEGER NOT NULL DEFAULT 0,"
        " started_at REAL NOT NULL DEFAULT 0.0, peak_memory_gb REAL NOT NULL DEFAULT 0.0)")
    conn.execute(
        "INSERT INTO jobs (id, created_at, updated_at, state, mode)"
        " VALUES ('old3d', 1.0, 1.0, 'queued', 'draft')")
    conn.commit()
    conn.close()

    store = JobStore(db)  # ALTERs in reference_paths + the 3D columns
    try:
        got = store.get("old3d")
        assert got is not None
        assert got.input_image_path == ""
        assert got.asset_format == "glb"
        assert got.texture is True          # INTEGER DEFAULT 1 -> True
        assert got.followup_model3d is False
        # Fully writable through the migrated schema.
        got.texture = False
        got.followup_model3d = True
        assert store.update_if_active(got)
        reloaded = store.get("old3d")
        assert reloaded.texture is False
        assert reloaded.followup_model3d is True
    finally:
        store.close()