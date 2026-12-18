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
