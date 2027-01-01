"""SQLite job store.

Keeps job history (prompts, seeds, states) across restarts. One connection is
shared by the engine thread and the API event loop, so every operation is
serialised with a lock; SQLite operations here are fast local writes.

Drafts (unsaved images) live in ``state_dir/drafts``; on save the file is moved
to the output directory. ``cleanup_drafts`` prunes expired unsaved drafts.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

from dream.models import Job, JobKind, JobState

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id              TEXT PRIMARY KEY,
    created_at      REAL NOT NULL,
    updated_at      REAL NOT NULL,
    state           TEXT NOT NULL,
    mode            TEXT NOT NULL,
    prompt          TEXT NOT NULL DEFAULT '',
    description     TEXT NOT NULL DEFAULT '',
    edit_base_prompt TEXT NOT NULL DEFAULT '',
    edit_instruction TEXT NOT NULL DEFAULT '',
    negative_prompt TEXT NOT NULL DEFAULT '',
    seed            INTEGER NOT NULL DEFAULT 0,
    width           INTEGER NOT NULL DEFAULT 0,
    height          INTEGER NOT NULL DEFAULT 0,
    saved           INTEGER NOT NULL DEFAULT 0,
    path            TEXT NOT NULL DEFAULT '',
    error           TEXT NOT NULL DEFAULT '',
    source_job_id   TEXT NOT NULL DEFAULT '',
    step            INTEGER NOT NULL DEFAULT 0,
    total_steps     INTEGER NOT NULL DEFAULT 0,
    eta_seconds     REAL NOT NULL DEFAULT 0.0,
    simulate        TEXT NOT NULL DEFAULT '',
    content_checked INTEGER NOT NULL DEFAULT 0,
    kind            TEXT NOT NULL DEFAULT 'image',
    factor          INTEGER NOT NULL DEFAULT 0,
    started_at      REAL NOT NULL DEFAULT 0.0,
    peak_memory_gb  REAL NOT NULL DEFAULT 0.0,
    questions       TEXT NOT NULL DEFAULT '',
    answers         TEXT NOT NULL DEFAULT '',
    questions_asked INTEGER NOT NULL DEFAULT 0,
    reference_paths TEXT NOT NULL DEFAULT '',
    input_image_path TEXT NOT NULL DEFAULT '',
    asset_format TEXT NOT NULL DEFAULT 'glb',
    texture INTEGER NOT NULL DEFAULT 1,
    followup_model3d INTEGER NOT NULL DEFAULT 0,
    polygons        INTEGER NOT NULL DEFAULT 0,
    full_path       TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs (created_at DESC);
"""

# Columns added after the first release. CREATE TABLE IF NOT EXISTS leaves an
# existing table as it is, so these are added to older databases at start.
_ADDED_COLUMNS = {
    "content_checked": "INTEGER NOT NULL DEFAULT 0",
    "kind": "TEXT NOT NULL DEFAULT 'image'",
    "factor": "INTEGER NOT NULL DEFAULT 0",
    "started_at": "REAL NOT NULL DEFAULT 0.0",
    "peak_memory_gb": "REAL NOT NULL DEFAULT 0.0",
    "questions": "TEXT NOT NULL DEFAULT ''",
    "answers": "TEXT NOT NULL DEFAULT ''",
    "questions_asked": "INTEGER NOT NULL DEFAULT 0",
    "reference_paths": "TEXT NOT NULL DEFAULT ''",
    "input_image_path": "TEXT NOT NULL DEFAULT ''",
    "asset_format": "TEXT NOT NULL DEFAULT 'glb'",
    "texture": "INTEGER NOT NULL DEFAULT 1",
    "followup_model3d": "INTEGER NOT NULL DEFAULT 0",
    "polygons": "INTEGER NOT NULL DEFAULT 0",
    "full_path": "TEXT NOT NULL DEFAULT ''",
}

# Column order used for INSERT/UPDATE and for row -> Job mapping.
_COLUMNS = (
    "id",
    "created_at",
    "updated_at",
    "state",
    "mode",
    "prompt",
    "description",
    "edit_base_prompt",
    "edit_instruction",
    "negative_prompt",
    "seed",
    "width",
    "height",
    "saved",
    "path",
    "error",
    "source_job_id",
    "step",
    "total_steps",
    "eta_seconds",
    "simulate",
    "content_checked",
    "kind",
    "factor",
    "started_at",
    "peak_memory_gb",
    "questions",
    "answers",
    "questions_asked",
    "reference_paths",
    "input_image_path",
    "asset_format",
    "texture",
    "followup_model3d",
    "polygons",
    "full_path",
)


def _decode_list(value) -> list[str]:
    """A JSON-array column to a list of strings; corrupt or empty to [].

    A legacy or hand-edited row must never crash the store, so a value that is
    not a JSON array of strings decodes to an empty list.
    """
    if not value:
        return []
    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return []
    if not isinstance(parsed, list):
        return []
    return [str(item) for item in parsed]


def _row_to_job(row: sqlite3.Row) -> Job:
    return Job(
        id=row["id"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        state=JobState(row["state"]),
        mode=row["mode"],
        prompt=row["prompt"],
        description=row["description"],
        edit_base_prompt=row["edit_base_prompt"],
        edit_instruction=row["edit_instruction"],
        negative_prompt=row["negative_prompt"],
        seed=row["seed"],
        width=row["width"],
        height=row["height"],
        saved=bool(row["saved"]),
        path=row["path"],
        error=row["error"],
        source_job_id=row["source_job_id"],
        step=row["step"],
        total_steps=row["total_steps"],
        eta_seconds=row["eta_seconds"],
        simulate=row["simulate"],
        content_checked=bool(row["content_checked"]),
        kind=JobKind(row["kind"]),
        factor=row["factor"],
        started_at=row["started_at"],
        peak_memory_gb=row["peak_memory_gb"],
        questions=_decode_list(row["questions"]),
        answers=_decode_list(row["answers"]),
        questions_asked=bool(row["questions_asked"]),
        reference_paths=_decode_list(row["reference_paths"]),
        input_image_path=row["input_image_path"],
        asset_format=row["asset_format"],
        texture=bool(row["texture"]),
        followup_model3d=bool(row["followup_model3d"]),
        polygons=row["polygons"],
        full_path=row["full_path"],
    )


class JobStore:
    """Thread-safe SQLite persistence for jobs."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        with self._lock:
            self._conn.executescript(_SCHEMA)
            existing = {r["name"] for r in self._conn.execute("PRAGMA table_info(jobs)")}
            for name, kind in _ADDED_COLUMNS.items():
                if name not in existing:
                    self._conn.execute(f"ALTER TABLE jobs ADD COLUMN {name} {kind}")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def insert(self, job: Job) -> None:
        placeholders = ", ".join("?" for _ in _COLUMNS)
        sql = f"INSERT INTO jobs ({', '.join(_COLUMNS)}) VALUES ({placeholders})"
        with self._lock:
            self._conn.execute(sql, self._values(job))
            self._conn.commit()

    def update(self, job: Job) -> None:
        # id is the primary key; update every other column.
        cols = [c for c in _COLUMNS if c != "id"]
        sql = f"UPDATE jobs SET {', '.join(c + ' = ?' for c in cols)} WHERE id = ?"
        values = self._values(job, exclude={"id"})
        with self._lock:
            self._conn.execute(sql, (*values, job.id))
            self._conn.commit()

    def update_if_active(self, job: Job) -> bool:
        """Update the job only while it is NOT in a terminal state.

        Returns True when the update applied. Terminal transitions (cancel,
        failure, progress) race with the processing thread; a conditional
        UPDATE makes the read-modify-write atomic so a stale write can never
        overwrite DONE/FAILED/CANCELLED.
        """
        cols = [c for c in _COLUMNS if c != "id"]
        sql = (
            f"UPDATE jobs SET {', '.join(c + ' = ?' for c in cols)} "
            "WHERE id = ? AND state NOT IN ('done', 'failed', 'cancelled')"
        )
        values = self._values(job, exclude={"id"})
        with self._lock:
            cur = self._conn.execute(sql, (*values, job.id))
            self._conn.commit()
            return cur.rowcount > 0

    def update_if_unsaved(self, job: Job) -> bool:
        """Update the job only while it is not saved yet. True if applied."""
        cols = [c for c in _COLUMNS if c != "id"]
        sql = (
            f"UPDATE jobs SET {', '.join(c + ' = ?' for c in cols)} "
            "WHERE id = ? AND saved = 0"
        )
        values = self._values(job, exclude={"id"})
        with self._lock:
            cur = self._conn.execute(sql, (*values, job.id))
            self._conn.commit()
            return cur.rowcount > 0

    def delete_if_unsaved(self, job_id: str) -> bool:
        """Delete the job only while it is not saved. True if deleted."""
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM jobs WHERE id = ? AND saved = 0", (job_id,)
            )
            self._conn.commit()
            return cur.rowcount > 0

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
        return _row_to_job(row) if row else None

    def list_jobs(self, limit: int = 100) -> list[Job]:
        """Newest first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [_row_to_job(r) for r in rows]

    def recoverable_jobs(self) -> list[Job]:
        """Non-terminal jobs in creation order, for restart recovery.

        Queued jobs are re-queued by the next engine in their original order;
        jobs that were in progress (writing_prompt / unloading / generating)
        are failed with a clear "interrupted by restart" message. Ordered by
        created_at ASC so the queue order is preserved.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM jobs WHERE state IN "
                "('queued', 'writing_prompt', 'unloading', 'generating') "
                "ORDER BY created_at ASC"
            ).fetchall()
        return [_row_to_job(r) for r in rows]

    def delete(self, job_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
            self._conn.commit()

    def cleanup_drafts(self, retention_days: int) -> list[Path]:
        """Delete unsaved drafts older than ``retention_days``.

        A draft is a job with an image file (``path`` set) that was never saved
        (``saved = 0``). Returns the file paths that were removed. ``0`` means
        never (the engine should not call this). Saved images are never touched.
        """
        if retention_days <= 0:
            return []
        cutoff = time.time() - retention_days * 86400
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, path, full_path FROM jobs WHERE saved = 0 "
                "AND (path != '' OR (full_path != '' "
                "AND state IN ('failed', 'cancelled'))) AND created_at < ?",
                (cutoff,),
            ).fetchall()
            removed: list[Path] = []
            for row in rows:
                for name in filter(None, (row["path"], row["full_path"])):
                    path = Path(name)
                    try:
                        path.unlink()
                    except FileNotFoundError:
                        pass
                    removed.append(path)
                self._conn.execute("DELETE FROM jobs WHERE id = ?", (row["id"],))
            self._conn.commit()
        return removed

    # --- helpers ---

    def _values(self, job: Job, exclude: set[str] = frozenset()) -> tuple:
        out = []
        for col in _COLUMNS:
            if col in exclude:
                continue
            value = getattr(job, col)
            if col == "state":
                value = value.value if isinstance(value, JobState) else value
            elif col == "kind":
                value = JobKind(value).value
            elif col in (
                "saved", "content_checked", "questions_asked",
                "texture", "followup_model3d",
            ):
                value = 1 if value else 0
            elif col in ("questions", "answers", "reference_paths"):
                value = json.dumps(value)
            out.append(value)
        return tuple(out)