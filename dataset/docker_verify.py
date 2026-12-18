"""Execute and verify trajectories in broken-state Docker containers.

Uses the same Intent-Routed Profiler and Log Compactor as the live CLI so the
training data sees exactly the context shape it will see at inference.
"""

from __future__ import annotations

import hashlib
import shlex
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from cli import compactor, profiler

TASKS_DIR = Path(__file__).parent.parent / "eval" / "tasks"
BUILD_TIMEOUT = 300
EXEC_TIMEOUT = 30


def _run(args: list[str], *, timeout: int = EXEC_TIMEOUT, input_text: str | None = None):
    try:
        return subprocess.run(
            args,
            input=input_text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return subprocess.CompletedProcess(args, -1, "", str(exc))


@dataclass
class VerifyResult:
    ok: bool
    task_id: str
    log: str = ""
    returncode: int = -1


class DockerVerifier:
    """Builds task images once and verifies command sequences in fresh containers."""

    def __init__(self, tasks_dir: Path | None = None):
        self.tasks_dir = tasks_dir or TASKS_DIR
        self.built: dict[str, str] = {}
        self.specs: dict[str, dict] = {}

    def load_specs(self) -> dict[str, dict]:
        import json

        if not self.specs:
            payload = json.loads((self.tasks_dir / "task_specs.json").read_text())
            self.specs = {spec["id"]: spec for spec in payload}
        return self.specs

    def image(self, task_id: str) -> str | None:
        if task_id in self.built:
            return self.built[task_id]
        dockerfile = self.tasks_dir / f"Dockerfile.{task_id}"
        if not dockerfile.exists():
            return None
        tag = f"orch-task-{task_id}"
        proc = _run(
            ["docker", "build", "-q", "-f", str(dockerfile), "-t", tag, str(self.tasks_dir)],
            timeout=BUILD_TIMEOUT,
        )
        if proc.returncode != 0:
            return None
        self.built[task_id] = tag
        return tag

    def verify(self, task_id: str, commands: list[str]) -> VerifyResult:
        """Apply ``commands`` to a fresh container and run its healthcheck."""
        image = self.image(task_id)
        if image is None:
            return VerifyResult(False, task_id, "image build failed")
        name = f"orch-verify-{task_id}-{uuid.uuid4().hex[:8]}"
        started = _run(["docker", "run", "-d", "--name", name, image, "sleep", "infinity"])
        if started.returncode != 0:
            return VerifyResult(False, task_id, f"container start failed: {started.stderr[:300]}")
        logs: list[str] = []
        try:
            for command in commands:
                if not command.strip():
                    continue
                proc = _run(["docker", "exec", name, "bash", "-c", command])
                logs.append(f"$ {command}\n(rc={proc.returncode})\n{proc.stdout}{proc.stderr}")
                if proc.returncode != 0:
                    return VerifyResult(False, task_id, "\n".join(logs))
            check = _run(["docker", "exec", name, "sh", "/app/healthcheck.sh"])
            logs.append(f"$ sh /app/healthcheck.sh\n(rc={check.returncode})\n{check.stdout}{check.stderr}")
            compacted = compactor.compact(
                "\n".join(logs), "", check.returncode, goal=f"verify {task_id}"
            )
            return VerifyResult(
                check.returncode == 0,
                task_id,
                compacted.envelope,
                check.returncode,
            )
        finally:
            _run(["docker", "rm", "-f", name])

    def verify_seed_commands_batch(
        self, commands: list[str], *, timeout: int = 5
    ) -> dict[str, bool]:
        """Run many read-only seed commands in one generic container.

        Batching keeps verification cost bounded while still executing every
        distinct command inside Docker.
        """
        name = f"orch-seed-batch-{uuid.uuid4().hex[:8]}"
        started = _run(
            ["docker", "run", "-d", "--name", name, "debian:bookworm-slim", "sleep", "infinity"]
        )
        results: dict[str, bool] = {}
        try:
            if started.returncode != 0:
                return {command: False for command in commands}
            for command in commands:
                proc = _run(
                    ["docker", "exec", name, "bash", "-c", command], timeout=timeout
                )
                results[command] = proc.returncode == 0
        finally:
            _run(["docker", "rm", "-f", name])
        return results

    def verify_seed_command(self, command: str) -> VerifyResult:
        """Run a single seed command in a generic container (Tier 0/1 only)."""
        name = f"orch-seed-{uuid.uuid4().hex[:8]}"
        started = _run(
            ["docker", "run", "-d", "--name", name, "debian:bookworm-slim", "sleep", "infinity"]
        )
        if started.returncode != 0:
            return VerifyResult(False, "seed", started.stderr[:300])
        try:
            proc = _run(["docker", "exec", name, "bash", "-c", command])
            return VerifyResult(proc.returncode == 0, "seed", (proc.stdout + proc.stderr)[:1000], proc.returncode)
        finally:
            _run(["docker", "rm", "-f", name])

    def profile_for(self, goal: str) -> profiler.Profile:
        """Route the profile through the exact same profiler module as the CLI."""
        return profiler.build_profile(goal)


def sequence_key(task_id: str, commands: list[str]) -> str:
    return hashlib.sha256(
        (task_id + "|" + "|".join(commands)).encode("utf-8")
    ).hexdigest()[:16]


__all__ = ["DockerVerifier", "VerifyResult", "sequence_key"]
