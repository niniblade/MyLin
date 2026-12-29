"""Combine v1.0 and diverse v1.2 trajectories with scenario-grouped splits."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from .db import TrajectoryDB, data_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(data_dir() / "trajectories_combined.db"))
    parser.add_argument("--sft-out", default=str(data_dir() / "train_v12.jsonl"))
    parser.add_argument("--grpo-out", default=str(data_dir() / "fix_v12.jsonl"))
    args = parser.parse_args()

    old = TrajectoryDB(data_dir() / "trajectories.db")
    new = TrajectoryDB(data_dir() / "trajectories_v12.db")
    rows = old.query() + new.query()
    old.close()
    new.close()

    # Group by scenario so all variants of one broken state stay in one split.
    split_for = {}
    for row in rows:
        sid = row["scenario_id"] or "unknown"
        if sid not in split_for:
            split_for[sid] = TrajectoryDB.split_for(sid)

    out = TrajectoryDB(args.out)
    out.connection.execute("DELETE FROM trajectories")
    out.connection.commit()
    for row in rows:
        sid = row["scenario_id"] or "unknown"
        out.insert(
            prompt=row["prompt"],
            profiler_snapshot=json.loads(row["profiler_snapshot"]),
            messages=json.loads(row["messages_json"]),
            teacher_model=row["teacher_model"],
            risk_tier=row["risk_tier"],
            shellcheck_ok=bool(row["shellcheck_ok"]),
            docker_verified=bool(row["docker_verified"]),
            split=split_for[sid],
            scenario_id=sid,
            category=row["category"],
            verification_log=row["verification_log"] or "",
        )
    stats = out.stats()
    sft_path = Path(args.sft_out)
    grpo_path = Path(args.grpo_out)
    sft_path.parent.mkdir(parents=True, exist_ok=True)

    train = out.query(split="train", docker_verified=True)
    # Cap repeated v1.0 multi-turn variants so diverse scenarios dominate.
    balanced = [r for r in train if r["category"] != "single_turn_fix"]
    with sft_path.open("w", encoding="utf-8") as fh:
        for row in balanced:
            fh.write(json.dumps({
                "messages": json.loads(row["messages_json"]),
                "category": row["category"],
                "task_id": row["scenario_id"],
            }, ensure_ascii=False) + "\n")

    fixes = [r for r in train if r["category"] == "single_turn_fix"]
    with grpo_path.open("w", encoding="utf-8") as fh:
        for row in fixes:
            fh.write(json.dumps({
                "messages": json.loads(row["messages_json"]),
                "category": row["category"],
                "task_id": row["scenario_id"],
            }, ensure_ascii=False) + "\n")

    print(json.dumps({
        "stats": stats,
        "sft_rows": len(balanced),
        "grpo_fix_rows": len(fixes),
        "categories": dict(collections.Counter(r["category"] for r in train)),
        "unique_scenarios": len(split_for),
    }, indent=2))
    out.close()


if __name__ == "__main__":
    main()
