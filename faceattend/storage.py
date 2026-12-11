"""SQLite storage for people, raw sightings and daily attendance.

SQLite is enough here: one writer (the camera process or the API), a few
events per minute, and the file can be copied for backup. WAL mode lets
the dashboard read while the camera loop writes.
"""

from __future__ import annotations

import os
import sqlite3
import threading
import uuid
from datetime import datetime

SCHEMA = """
CREATE TABLE IF NOT EXISTS people (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    department  TEXT DEFAULT '',
    role        TEXT DEFAULT 'member',
    shift_start TEXT,                 -- NULL means use the global shift
    shift_end   TEXT,
    active      INTEGER DEFAULT 1,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id TEXT NOT NULL REFERENCES people(id),
    ts        TEXT NOT NULL,
    camera    TEXT DEFAULT '',
    score     REAL,
    track_id  INTEGER,
    snapshot  TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_person_ts ON events(person_id, ts);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);

CREATE TABLE IF NOT EXISTS attendance (
    day          TEXT NOT NULL,
    person_id    TEXT NOT NULL REFERENCES people(id),
    check_in     TEXT NOT NULL,
    check_out    TEXT,
    status       TEXT NOT NULL,       -- present | late | off_day
    late_minutes INTEGER DEFAULT 0,
    PRIMARY KEY (day, person_id)
);

CREATE TABLE IF NOT EXISTS unknown_events (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    ts       TEXT NOT NULL,
    camera   TEXT DEFAULT '',
    score    REAL,
    snapshot TEXT
);
"""


class Store:
    def __init__(self, path: str):
        if path != ":memory:":
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        if path != ":memory:":
            self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)
        self.lock = threading.RLock()

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self.lock:
            return self.conn.execute(sql, params)

    def query(self, sql: str, params: tuple = ()) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    # ---- people ----

    def add_person(self, name: str, department: str = "", role: str = "member",
                   person_id: str | None = None, shift_start: str | None = None,
                   shift_end: str | None = None) -> str:
        pid = person_id or uuid.uuid4().hex[:10]
        self.execute(
            "INSERT INTO people (id, name, department, role, shift_start, shift_end, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (pid, name, department, role, shift_start, shift_end, datetime.now().isoformat(timespec="seconds")),
        )
        return pid

    def get_person(self, pid: str) -> dict | None:
        rows = self.query("SELECT * FROM people WHERE id = ?", (pid,))
        return rows[0] if rows else None

    def list_people(self, active_only: bool = True) -> list[dict]:
        sql = "SELECT * FROM people" + (" WHERE active = 1" if active_only else "") + " ORDER BY name"
        return self.query(sql)

    def deactivate(self, pid: str) -> None:
        self.execute("UPDATE people SET active = 0 WHERE id = ?", (pid,))
