"""Chat-template JSONL export tests for Phase 3 SFT/GRPO inputs."""

from __future__ import annotations

import json
from pathlib import Path

from cli import profiler, schema
from dataset.db import TrajectoryDB


def test_chat_jsonl_contains_roles_and_metadata(tmp_path: Path) -> None:
    db = TrajectoryDB(tmp_path / "traj.db")
    profile = profiler.build_profile("check disk usage", runner=lambda c, t: "n/a")
    output = schema.AgentOutput(
        diagnosis="disk check", commands=["df -h"], risk_tier=0, secondary_check=None
    )
    db.insert(
        prompt="check disk usage",
        profiler_snapshot=profile.to_dict(),
        messages=[
            {"role": "system", "content": schema.system_prompt()},
            {"role": "user", "content": profiler.build_user_prompt("check disk usage", profile)},
            {"role": "assistant", "content": output.model_dump_json()},
        ],
        teacher_model="test",
        docker_verified=True,
        shellcheck_ok=True,
        category="multi_turn",
        scenario_id="perm-00",
    )

    class FakeTokenizer:
        def apply_chat_template(self, messages, tokenize=False):
            return "\n".join(m["content"] for m in messages)

    counts = db.export_chat_jsonls(tmp_path, tokenizer=FakeTokenizer())
    assert counts["train"] + counts["val"] + counts["test"] == 1

    for line in (tmp_path / "train.jsonl").read_text().splitlines():
        record = json.loads(line)
        assert record["category"] == "multi_turn"
        assert record["task_id"] == "perm-00"
        assert [m["role"] for m in record["messages"]] == ["system", "user", "assistant"]
        assert "text" in record
    db.close()
