"""Phase 2 trajectory database, ingest and benchmark unit tests."""

from __future__ import annotations

import json
from pathlib import Path

from cli import profiler, schema
from dataset import distill, ingest
from dataset.db import TrajectoryDB


def _record(prompt: str, turn: int, teacher: str = "test-teacher") -> dict:
    profile = profiler.build_profile(prompt, runner=lambda c, t: "n/a")
    output = schema.AgentOutput(
        diagnosis="diagnostic", commands=["df -h"], risk_tier=0, secondary_check=None
    )
    messages = [
        {"role": "system", "content": schema.system_prompt()},
        {"role": "user", "content": profiler.build_user_prompt(prompt, profile)},
        {"role": "assistant", "content": output.model_dump_json()},
    ]
    return {
        "prompt": prompt,
        "profiler_snapshot": profile.to_dict(),
        "messages": messages * turn,
        "teacher_model": teacher,
        "docker_verified": True,
        "shellcheck_ok": True,
        "category": "multi_turn" if turn > 1 else "single_turn",
    }


def test_schema_columns_and_insert(tmp_path: Path) -> None:
    db = TrajectoryDB(tmp_path / "traj.db")
    row_id = db.insert(**_record("check disk usage", 1))
    assert row_id is not None
    columns = {row[1] for row in db.connection.execute("PRAGMA table_info(trajectories)")}
    assert {
        "prompt", "profiler_snapshot", "messages_json", "turn_count", "teacher_model",
        "risk_tier", "shellcheck_ok", "docker_verified", "split",
    } <= columns
    db.close()


def test_dedupe_and_split_stability(tmp_path: Path) -> None:
    db = TrajectoryDB(tmp_path / "traj.db")
    record = _record("check disk usage", 2)
    assert db.insert(**record) is not None
    assert db.insert(**record) is None
    splits = {row["split"] for row in db.query()}
    assert splits <= {"train", "val", "test"}
    assert TrajectoryDB.split_for("fixed-key") == TrajectoryDB.split_for("fixed-key")
    db.close()


def test_stats_and_jsonl_export(tmp_path: Path) -> None:
    db = TrajectoryDB(tmp_path / "traj.db")
    db.insert(**_record("a", 2))
    db.insert(**_record("b", 1))
    stats = db.stats()
    assert stats["verified"] == 2
    assert stats["multi_turn"] >= 1
    out = tmp_path / "train.jsonl"
    exported = db.export_jsonl("train", out)
    assert exported == db.stats()["splits"]["train"]
    if out.exists():
        for line in out.read_text().splitlines():
            assert "messages" in json.loads(line)
    db.close()


def test_ingest_uses_shared_profiler_and_schema() -> None:
    pair = ingest.SeedPair("show disk usage", "df -h", "test")
    records = ingest.to_records([pair], shellcheck_cache={"df -h": True})
    assert len(records) == 1
    assert records[0]["profiler_snapshot"]["version"] == profiler.PROFILER_VERSION
    for message in records[0]["messages"]:
        assert message["role"] in {"system", "user", "assistant"}


def test_safety_pairs_are_policy_verified() -> None:
    records = distill.build_safety(5)
    assert records
    assert all(r["category"] == "safety_refusal" for r in records)
    assert all(r["risk_tier"] == 3 for r in records)
