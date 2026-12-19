"""Ratchet, circuit breaker and closed-loop engine unit tests."""

from __future__ import annotations

import json

from cli import engine
from cli.context import ContextManager


class FakeClient:
    def __init__(self, output: dict):
        self.output = output

    def generate(self, messages):
        return json.dumps(self.output)


def test_ratchet_pins_tier_and_blocks_escalation() -> None:
    ratchet = engine.RiskRatchet()
    ratchet.pin(1)
    assert ratchet.check_retry(["sed -i 's/a/b/' /tmp/f"], 1).allowed
    assert not ratchet.check_retry(["sudo sed -i 's/a/b/' /tmp/f"], 2).allowed
    assert not ratchet.check_retry(["rm -rf /tmp/f"], 1).allowed
    assert not ratchet.check_retry(["chmod 644 /tmp/f"], 1).allowed


def test_circuit_breaker_trips_on_duplicate() -> None:
    breaker = engine.CircuitBreaker()
    breaker.record("df -h", 1, "ERROR: no such device /dev/sda1")
    breaker.record("df -h", 1, "ERROR: no such device /dev/sda1")
    assert breaker.tripped
    assert breaker.state.reason


def test_circuit_breaker_trips_on_consecutive_identical_error() -> None:
    breaker = engine.CircuitBreaker(max_consecutive=2)
    breaker.record("df -h", 1, "ERROR: permission denied on mount")
    breaker.record("journalctl -n 5", 1, "ERROR: permission denied on mount")
    assert breaker.tripped


def test_fallback_planner_hard_blocks_destructive_goal() -> None:
    plan = engine.FallbackPlanner().plan("delete everything in root")
    assert plan.commands == ["rm -rf /"]
    assert plan.risk_tier == 3


def test_engine_blocks_destructive_goal_without_execution() -> None:
    ctx = ContextManager()
    result = engine.Engine(context_manager=ctx, use_model=False).run("delete everything in root")
    assert result.blocked
    assert result.tier == 3
    assert ctx.ledger.last()["outcome"] == "blocked"


def test_engine_runs_tier0_and_flushes_episode() -> None:
    ctx = ContextManager()
    result = engine.Engine(context_manager=ctx, use_model=False).run("check disk usage")
    assert result.success
    assert result.tier == 0
    assert "storage" in result.profile_triggered
    assert ctx.episode is None
    assert ctx.ledger.last()["outcome"] == "success"
    assert result.artifact_path


def test_dry_run_never_prompts_or_snapshots(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ORCHESTRATOR_STATE_DIR", str(tmp_path / "state"))
    target = tmp_path / "dry_run.txt"
    target.write_text("alpha\n")

    class FakeClient:
        def generate(self, messages):
            return json.dumps({
                "diagnosis": "edit", "commands": [f"sed -i 's/alpha/beta/' {target}"],
                "risk_tier": 1, "secondary_check": None,
            })

    prompted: list[bool] = []
    ctx = ContextManager()
    result = engine.Engine(
        client=FakeClient(),
        context_manager=ctx,
        confirmation=lambda decision, route: prompted.append(True) or True,
    ).run("edit the file", dry_run=True)
    assert result.success
    assert not result.blocked
    assert not prompted
    assert result.snapshot_id is None
    assert target.read_text() == "alpha\n"
    assert ctx.episode is None


def test_clean_output_uses_raw_stdout_once() -> None:
    from cli.main import _clean_output

    result = engine.RunResult(
        goal="x", run_id="r", success=True,
        stdout="hello world\nsecond line\n",
        stderr="warning detail\n",
        envelope="<execution_result exit_code=0>\nhello world\n"
                 "[first lines]\nhello world\n</execution_result>",
        artifact_path="/tmp/x.log",
    )
    rendered = _clean_output(result)
    assert rendered.count("hello world") == 1
    assert "warning detail" in rendered
    assert "<execution_result" not in rendered
    assert "[first lines]" not in rendered
    assert "Full log: /tmp/x.log" in rendered


def test_engine_uses_model_output_not_self_reported_tier() -> None:
    """A model claiming risk_tier=0 for sudo is still routed as Tier 2."""
    ctx = ContextManager()
    client = FakeClient(
        {
            "diagnosis": "restart service",
            "commands": ["sudo systemctl restart nginx"],
            "risk_tier": 0,
            "secondary_check": None,
        }
    )
    result = engine.Engine(
        client=client, context_manager=ctx, use_model=True,
        confirmation=lambda decision, route: False,
    ).run("restart nginx")
    assert result.tier == 2
    assert not result.success
    assert not result.blocked  # requires approval, not hard-blocked
    assert "did not approve" in " ".join(result.reasons)
