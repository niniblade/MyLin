"""Append-only SQLite execution and snapshot audit log."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from verifier.snapshot import state_dir


def audit_path() -> Path:
    return state_dir() / "audit.db"


SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    run_id TEXT NOT NULL,
    tx_id TEXT,
    phase TEXT NOT NULL,
    goal TEXT,
    command TEXT,
    tier INTEGER,
    exit_code INTEGER,
    outcome TEXT,
    artifact_path TEXT,
    detail_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id);
CREATE INDEX IF NOT EXISTS idx_events_outcome ON events(outcome);
CREATE TRIGGER IF NOT EXISTS events_no_update
BEFORE UPDATE ON events BEGIN
    SELECT RAISE(ABORT, 'audit log is append-only');
END;
CREATE TRIGGER IF NOT EXISTS events_no_delete
BEFORE DELETE ON events BEGIN
    SELECT RAISE(ABORT, 'audit log is append-only');
END;
"""


class AuditLog:
    """Thin append-only wrapper around SQLite."""

    def __init__(self, db_path: Path | str | None = None):
        self.path = Path(db_path) if db_path else audit_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(self.path), check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self.connection.executescript(SCHEMA)
        self.connection.commit()

    def log(
        self,
        phase: str,
        *,
        run_id: str,
        tx_id: str | None = None,
        goal: str | None = None,
        command: str | None = None,
        tier: int | None = None,
        exit_code: int | None = None,
        outcome: str | None = None,
        artifact_path: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> int:
        cursor = self.connection.execute(
            "INSERT INTO events (ts, run_id, tx_id, phase, goal, command, tier, "
            "exit_code, outcome, artifact_path, detail_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                time.time(),
                run_id,
                tx_id,
                phase,
                goal,
                command,
                tier,
                exit_code,
                outcome,
                artifact_path,
                json.dumps(detail or {}, sort_keys=True),
            ),
        )
        self.connection.commit()
        return int(cursor.lastrowid)

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(row) for row in rows]

    def query(
        self,
        *,
        run_id: str | None = None,
        outcome: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if run_id:
            clauses.append("run_id = ?")
            params.append(run_id)
        if outcome:
            clauses.append("outcome = ?")
            params.append(outcome)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.connection.execute(
            f"SELECT * FROM events {where} ORDER BY id DESC LIMIT ?",
            (*params, limit),
        ).fetchall()
        return [dict(row) for row in rows]

    def stats(self) -> dict[str, int]:
        rows = self.connection.execute(
            "SELECT outcome, COUNT(*) AS n FROM events GROUP BY outcome"
        ).fetchall()
        return {str(row["outcome"]): int(row["n"]) for row in rows}

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "AuditLog":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


__all__ = ["AuditLog", "audit_path"]
