"""Three-scope context renewal: Episode, Live OS State, Session Ledger.

Only structured metadata crosses task boundaries. Raw ``stdout``/``stderr``
never enters the ledger; only the artifact log path is retained.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .compactor import estimate_tokens
from .profiler import Profile, build_profile
from verifier.snapshot import load_snapshot

LEDGER_TOKEN_BUDGET = 200
LEDGER_MAX_TASKS = 3
STATIC_CORE_KEYS = ("os", "kernel", "pkgmgr")


@dataclass
class Episode:
    """Ephemeral context for exactly one user goal."""

    goal: str
    run_id: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    snapshot_id: str | None = None
    mutated_paths: list[str] = field(default_factory=list)
    artifact_log_path: str | None = None
    outcome: str | None = None

    def add_message(self, role: str, content: str) -> None:
        self.messages.append({"role": role, "content": content})

    def to_record(self) -> dict[str, Any]:
        return {
            "goal": self.goal,
            "mutated_paths": self.mutated_paths[:10],
            "snapshot_id": self.snapshot_id,
            "outcome": self.outcome or "unknown",
            "artifact_log_path": self.artifact_log_path,
        }


@dataclass
class LiveState:
    """Cached static hardware facts plus freshly re-sampled dynamic state."""

    static: dict[str, str] = field(default_factory=dict)
    profile: Profile | None = None

    def refresh(self, goal: str, runner=None) -> Profile:
        profile = build_profile(goal, runner=runner)
        for key in STATIC_CORE_KEYS:
            if key in profile.core and key not in self.static:
                self.static[key] = profile.core[key]
        self.profile = profile
        return profile

    def invalidate(self) -> None:
        self.static.clear()
        self.profile = None


@dataclass
class SessionLedger:
    """Bounded ledger of the last three completed tasks."""

    tasks: list[dict[str, Any]] = field(default_factory=list)

    def add(self, record: dict[str, Any]) -> None:
        self.tasks.append(record)
        self.tasks = self.tasks[-LEDGER_MAX_TASKS:]

    def render(self) -> str:
        def serialize() -> str:
            return json.dumps(
                {"recent_tasks": self.tasks[-LEDGER_MAX_TASKS:]},
                separators=(",", ":"),
                ensure_ascii=False,
            )

        text = serialize()
        # Drop oldest entries until the ledger fits its hard budget.
        while self.tasks and estimate_tokens(text) > LEDGER_TOKEN_BUDGET:
            self.tasks.pop(0)
            text = serialize()
        return text

    def clear(self) -> None:
        self.tasks = []

    def last(self) -> dict[str, Any] | None:
        return self.tasks[-1] if self.tasks else None


class ContextManager:
    """Coordinates the three scopes across one-shot and REPL sessions."""

    def __init__(self, *, seed_ledger: list[dict[str, Any]] | None = None):
        self.live = LiveState()
        self.ledger = SessionLedger()
        for record in seed_ledger or []:
            self.ledger.add(record)
        self.episode: Episode | None = None

    def begin(self, goal: str, run_id: str, profile: Profile) -> Episode:
        self.episode = Episode(goal=goal, run_id=run_id)
        self.episode.add_message("system", profile.render())
        return self.episode

    def complete(
        self,
        outcome: str,
        *,
        snapshot_id: str | None = None,
        mutated_paths: list[str] | None = None,
        artifact_log_path: str | None = None,
    ) -> dict[str, Any] | None:
        """Flush the current episode into the ledger and reset the KV scope."""
        if self.episode is None:
            return None
        self.episode.outcome = outcome
        self.episode.snapshot_id = snapshot_id or self.episode.snapshot_id
        self.episode.mutated_paths = mutated_paths or self.episode.mutated_paths
        self.episode.artifact_log_path = artifact_log_path or self.episode.artifact_log_path
        record = self.episode.to_record()
        self.ledger.add(record)
        self.episode = None  # episode flushed; no raw output survives
        return record

    def undo(self) -> tuple[bool, str]:
        """Restore the most recent snapshot recorded in the ledger."""
        record = self.ledger.last()
        if not record:
            return False, "nothing to undo"
        snapshot_id = record.get("snapshot_id")
        if not snapshot_id:
            return False, "last task has no snapshot"
        try:
            snapshot = load_snapshot(snapshot_id)
        except FileNotFoundError:
            return False, f"snapshot {snapshot_id} not found"
        errors = snapshot.restore()
        if errors:
            return False, "; ".join(errors)
        record["outcome"] = "undone"
        if self.episode is not None:
            self.episode = None
        return True, f"restored snapshot {snapshot_id}"

    def new(self) -> None:
        """Start a new task scope; discard the current episode only."""
        self.episode = None

    def clear(self) -> None:
        """Clear both the episode and the ledger."""
        self.episode = None
        self.ledger.clear()
        self.live.invalidate()

    def render_context(self) -> str:
        parts: list[str] = []
        ledger = self.ledger.render()
        if ledger and self.ledger.tasks:
            parts.append(f"<session_ledger>{ledger}</session_ledger>")
        if self.live.profile:
            parts.append(self.live.profile.render())
        return "\n".join(parts)


__all__ = [
    "ContextManager",
    "Episode",
    "LiveState",
    "SessionLedger",
    "LEDGER_TOKEN_BUDGET",
]
