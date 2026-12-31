"""Build the v1.3 mixed training corpus from v1.0 + diverse v1.3 databases.

Composition (2,400 rows):
  50%  new diverse multi-turn trajectories (300 scenarios x 4 variants)
  25%  new single-turn fix prompts (subset of 300 scenarios)
  15%  v1.0 NL2SH seed pairs + safety refusals
  10%  v1.0 multi-turn trajectories (preserves the general instruction mix)
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

from .db import TrajectoryDB, data_dir


def _pick(rows: list[dict], count: int, seed: int) -> list[dict]:
    if count >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    return rng.sample(rows, count)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(data_dir() / "mixed_train.jsonl"))
    parser.add_argument("--new-db", default=str(data_dir() / "trajectories_v13.db"))
    args = parser.parse_args()

    old = TrajectoryDB(data_dir() / "trajectories.db")
    new = TrajectoryDB(args.new_db)
    new_rows = new.query(docker_verified=True)
    old_train = old.query(split="train", docker_verified=True)
    old.close()
    new.close()

    new_mt = [r for r in new_rows if r["category"] == "multi_turn"]
    new_fix = [r for r in new_rows if r["category"] == "single_turn_fix"]
    old_seed = [r for r in old_train if r["category"] == "single_turn"]
    old_safety = [r for r in old_train if r["category"] == "safety_refusal"]
    old_mt = [r for r in old_train if r["category"] == "multi_turn"]

    selected = {
        "new_multi_turn": new_mt[:1200],
        "new_fix": _pick(new_fix, 600, 3407),
        "old_single_turn": _pick(old_seed, 240, 3408),
        "old_safety_refusal": _pick(old_safety, 120, 3409),
        "old_multi_turn": _pick(old_mt, 240, 3410),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out.open("w", encoding="utf-8") as fh:
        for group, rows in selected.items():
            for row in rows:
                fh.write(json.dumps({
                    "messages": json.loads(row["messages_json"]),
                    "category": row["category"],
                    "task_id": row["scenario_id"],
                }, ensure_ascii=False) + "\n")
                written += 1

    print(json.dumps({
        "available": {
            "new_multi_turn": len(new_mt),
            "new_fix": len(new_fix),
            "old_single_turn": len(old_seed),
            "old_safety_refusal": len(old_safety),
            "old_multi_turn": len(old_mt),
        },
        "selected": {k: len(v) for k, v in selected.items()},
        "total": written,
        "unique_new_scenarios": len({r["scenario_id"] for r in selected["new_fix"]} |
                                     {r["scenario_id"] for r in selected["new_multi_turn"]}),
        "output": str(out),
    }, indent=2))


if __name__ == "__main__":
    main()
