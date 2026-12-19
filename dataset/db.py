"""SQLite multi-turn trajectory store and chat-format JSONL export.

The table schema follows the Phase 2 contract exactly; a few operational
columns (scenario, verification log, timestamps) are added for traceability.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterable


def data_dir() -> Path:
    override = os.environ.get("ORCHESTRATOR_DATA_DIR")
    path = Path(override).expanduser() if override else Path(__file__).parent / "data"
    path.mkdir(parents=True, exist_ok=True)
    return path


def db_path() -> Path:
    return data_dir() / "trajectories.db"


SCHEMA = """
CREATE TABLE IF NOT EXISTS trajectories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prompt TEXT NOT NULL,
    profiler_snapshot TEXT NOT NULL,
    messages_json TEXT NOT NULL,
    turn_count INTEGER NOT NULL,
    teacher_model TEXT NOT NULL,
    risk_tier INTEGER NOT NULL DEFAULT 0,
    shellcheck_ok INTEGER NOT NULL DEFAULT 0,
    docker_verified INTEGER NOT NULL DEFAULT 0,
    split TEXT NOT NULL DEFAULT 'train',
    scenario_id TEXT,
    category TEXT,
    verification_log TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_traj_split ON trajectories(split);
CREATE INDEX IF NOT EXISTS idx_traj_verified ON trajectories(docker_verified);
CREATE INDEX IF NOT EXISTS idx_traj_turns ON trajectories(turn_count);
CREATE UNIQUE INDEX IF NOT EXISTS idx_traj_dedupe
    ON trajectories(prompt, messages_json, teacher_model);
"""


class TrajectoryDB:
    """Append-oriented trajectory store with deterministic split assignment."""

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(self.path), check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self.connection.executescript(SCHEMA)
        self.connection.commit()

    @staticmethod
    def split_for(key: str) -> str:
        """Deterministic 80/10/10 split by stable hash."""
        value = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % 100
        if value < 80:
            return "train"
        if value < 90:
            return "val"
        return "test"

    def insert(
        self,
        *,
        prompt: str,
        profiler_snapshot: dict[str, Any],
        messages: list[dict[str, str]],
        teacher_model: str,
        risk_tier: int = 0,
        shellcheck_ok: bool = False,
        docker_verified: bool = False,
        split: str | None = None,
        scenario_id: str | None = None,
        category: str | None = None,
        verification_log: str = "",
    ) -> int | None:
        messages_json = json.dumps(messages, ensure_ascii=False, sort_keys=True)
        key = f"{prompt}|{messages_json}|{teacher_model}"
        split = split or self.split_for(key)
        cursor = self.connection.execute(
            "INSERT OR IGNORE INTO trajectories "
            "(prompt, profiler_snapshot, messages_json, turn_count, teacher_model, "
            " risk_tier, shellcheck_ok, docker_verified, split, scenario_id, "
            " category, verification_log, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                prompt,
                json.dumps(profiler_snapshot, ensure_ascii=False, sort_keys=True),
                messages_json,
                max(1, len(messages) // 2),
                teacher_model,
                risk_tier,
                int(shellcheck_ok),
                int(docker_verified),
                split,
                scenario_id,
                category,
                verification_log[:4000],
                time.time(),
            ),
        )
        self.connection.commit()
        return int(cursor.lastrowid) if cursor.rowcount else None

    def insert_many(self, records: Iterable[dict[str, Any]]) -> int:
        inserted = 0
        for record in records:
            if self.insert(**record) is not None:
                inserted += 1
        return inserted

    def query(
        self,
        *,
        split: str | None = None,
        docker_verified: bool | None = None,
        min_turns: int | None = None,
        category: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if split:
            clauses.append("split = ?")
            params.append(split)
        if docker_verified is not None:
            clauses.append("docker_verified = ?")
            params.append(int(docker_verified))
        if min_turns is not None:
            clauses.append("turn_count >= ?")
            params.append(min_turns)
        if category:
            clauses.append("category = ?")
            params.append(category)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM trajectories {where} ORDER BY id"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        return [dict(row) for row in self.connection.execute(sql, params).fetchall()]

    def stats(self) -> dict[str, Any]:
        rows = self.connection.execute(
            "SELECT split, docker_verified, CASE WHEN turn_count >= 2 THEN 1 ELSE 0 END "
            "AS multi, COUNT(*) AS n FROM trajectories GROUP BY split, docker_verified, multi"
        ).fetchall()
        stats: dict[str, Any] = {
            "total": 0,
            "verified": 0,
            "multi_turn": 0,
            "verified_multi_turn": 0,
            "splits": {"train": 0, "val": 0, "test": 0},
        }
        for row in rows:
            n = int(row["n"])
            stats["total"] += n
            stats["splits"][row["split"]] = stats["splits"].get(row["split"], 0) + n
            if row["docker_verified"]:
                stats["verified"] += n
            if row["multi"]:
                stats["multi_turn"] += n
            if row["docker_verified"] and row["multi"]:
                stats["verified_multi_turn"] += n
        return stats

    def export_jsonl(
        self,
        split: str,
        output: Path | str,
        *,
        verified_only: bool = True,
        tokenizer=None,
    ) -> int:
        """Export chat-format JSONL (assistant-only turns preserved).

        With a tokenizer supplied, each record also carries the rendered
        ``text`` from that model's chat template. TRL's
        ``assistant_only_loss=True`` uses the ``messages`` field and applies
        the template itself, so ``messages`` is always written.
        """
        rows = self.query(split=split, docker_verified=True if verified_only else None)
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as fh:
            for row in rows:
                messages = json.loads(row["messages_json"])
                record: dict[str, object] = {
                    "messages": messages,
                    "category": row["category"],
                    "task_id": row["scenario_id"],
                }
                if tokenizer is not None:
                    try:
                        record["text"] = tokenizer.apply_chat_template(
                            messages, tokenize=False
                        )
                    except Exception:
                        pass
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return len(rows)

    def export_chat_jsonls(
        self,
        output_dir: Path | str,
        *,
        tokenizer=None,
        splits: tuple[str, ...] = ("train", "val", "test"),
    ) -> dict[str, int]:
        """Write ``train.jsonl`` / ``val.jsonl`` / (optionally) ``test.jsonl``."""
        directory = Path(output_dir)
        counts: dict[str, int] = {}
        for split in splits:
            counts[split] = self.export_jsonl(
                split, directory / f"{split}.jsonl", tokenizer=tokenizer
            )
        return counts

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "TrajectoryDB":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


__all__ = ["TrajectoryDB", "db_path", "data_dir"]
