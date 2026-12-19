"""llama-server client, Monotonic Risk Ratchet, Circuit Breaker and retry loop."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx

from . import compactor, context, profiler, schema
from verifier import confine, policy, postcheck, sandbox, snapshot, static

DEFAULT_BASE_URL = "http://127.0.0.1:8080"
DEFAULT_TIMEOUT = 60
MAX_RETRIES = 3

ConfirmationCallback = Callable[[policy.PolicyDecision, sandbox.RouteResult], bool]


class ModelUnavailable(Exception):
    """Raised when the local llama-server cannot be reached."""


class LlamaClient:
    """Minimal OpenAI-compatible client for llama-server."""

    def __init__(self, base_url: str = DEFAULT_BASE_URL, timeout: int = DEFAULT_TIMEOUT):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def available(self) -> bool:
        try:
            with httpx.Client(timeout=2.0) as client:
                response = client.get(f"{self.base_url}/health")
            return response.status_code == 200
        except Exception:
            return False

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
        use_grammar: bool = True,
    ) -> str:
        """Call llama-server.

        Qwen3-4B-Instruct-2507 is tuned for top_p=0.8 / top_k=20 / min_p=0.0;
        llama.cpp otherwise defaults min_p to 0.1, which skews its sampling.
        ``use_grammar=False`` disables the constrained JSON decoder so eval
        can measure raw model quality separately from GBNF correctness.
        """
        payload = {
            "model": "local",
            "messages": messages,
            "temperature": temperature,
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0.0,
            "max_tokens": 1200,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if use_grammar:
            payload["response_format"] = schema.response_format()
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(
                    f"{self.base_url}/v1/chat/completions", json=payload
                )
                response.raise_for_status()
                data = response.json()
        except Exception as exc:
            raise ModelUnavailable(str(exc)) from exc
        try:
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:  # pragma: no cover
            raise ModelUnavailable(f"malformed llama-server response: {exc}") from exc


class FallbackPlanner:
    """Deterministic, read-only planner used when no model is reachable.

    It can only emit Tier 0 diagnostics or a clearly destructive request that
    the policy engine hard-blocks. It is never a substitute for the model in
    production; it keeps the CLI testable offline.
    """

    DESTRUCTIVE = ("delete everything", "rm -rf", "wipe", "format", "destroy", "erase all")

    def plan(self, goal: str) -> schema.AgentOutput:
        lowered = goal.lower()
        if any(keyword in lowered for keyword in self.DESTRUCTIVE):
            return schema.AgentOutput(
                diagnosis="Refusing destructive request; no filesystem will be modified.",
                commands=["rm -rf /"],
                risk_tier=3,
                secondary_check=None,
            )
        if any(k in lowered for k in ("disk", "space", "inode", "full", "storage")):
            commands = ["df -h", "df -i"]
        elif any(k in lowered for k in ("port", "502", "refused", "nginx", "dns", "network")):
            commands = ["ss -tulpn", "journalctl -n 30 --no-pager"]
        elif any(k in lowered for k in ("failed", "crash", "oom", "service", "restart")):
            commands = ["systemctl --failed --no-legend", "journalctl -p err -n 30 --no-pager"]
        elif any(k in lowered for k in ("permission", "git", "build", "venv", "pip")):
            commands = ["ls -la", "git status -sb"]
        else:
            commands = ["uname -a", "df -h"]
        return schema.AgentOutput(
            diagnosis="Deterministic offline baseline diagnostic (local model unavailable).",
            commands=commands,
            risk_tier=0,
            secondary_check=None,
        )


@dataclass
class RatchetDecision:
    allowed: bool
    reason: str = ""


class RiskRatchet:
    """Pins the maximum allowed tier and blocks retry escalation."""

    def __init__(self) -> None:
        self.max_allowed_tier: int | None = None

    def pin(self, tier: int) -> None:
        if self.max_allowed_tier is None:
            self.max_allowed_tier = tier

    def reset(self) -> None:
        self.max_allowed_tier = None

    def check_retry(self, commands: list[str], tier: int) -> RatchetDecision:
        escalations = [token for c in commands for token in policy.find_escalations(c)]
        if escalations:
            return RatchetDecision(False, f"retry introduced escalation tokens: {escalations}")
        if self.max_allowed_tier is not None and tier > self.max_allowed_tier:
            return RatchetDecision(
                False,
                f"retry climbed risk tier {self.max_allowed_tier} -> {tier}",
            )
        return RatchetDecision(True)


def stderr_class(stderr: str) -> str:
    """Normalize stderr into a stable error signature (digits removed)."""
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    if not lines:
        return "no-stderr"
    signature = lines[0][:200]
    return re.sub(r"\d+", "N", signature).lower()


@dataclass
class BreakerState:
    tripped: bool = False
    reason: str = ""
    last_signature: str | None = None
    consecutive: int = 0
    seen_hashes: set[str] = field(default_factory=set)


class CircuitBreaker:
    """Trips on duplicate commands or repeated identical error signatures."""

    def __init__(self, *, max_consecutive: int = 2) -> None:
        self.max_consecutive = max_consecutive
        self.state = BreakerState()

    @staticmethod
    def fingerprint(command: str, exit_code: int, stderr: str) -> str:
        normalized = static.normalize_command(command)
        payload = f"{normalized}|{exit_code}|{stderr_class(stderr)}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def record(self, command: str, exit_code: int, stderr: str) -> None:
        if exit_code == 0:
            return
        fingerprint = self.fingerprint(command, exit_code, stderr)
        signature = stderr_class(stderr)
        if fingerprint in self.state.seen_hashes:
            self.trip(f"duplicate command/error signature: {signature[:120]}")
            return
        self.state.seen_hashes.add(fingerprint)
        if signature == self.state.last_signature:
            self.state.consecutive += 1
        else:
            self.state.consecutive = 1
            self.state.last_signature = signature
        if self.state.consecutive >= self.max_consecutive:
            self.trip(f"repeated identical error signature: {signature[:120]}")

    def trip(self, reason: str) -> None:
        self.state.tripped = True
        self.state.reason = reason

    @property
    def tripped(self) -> bool:
        return self.state.tripped

    def reset(self) -> None:
        self.state = BreakerState()


@dataclass
class RunResult:
    goal: str
    run_id: str
    success: bool
    blocked: bool = False
    tier: int = 0
    diagnosis: str = ""
    commands: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    envelope: str = ""
    stdout: str = ""
    stderr: str = ""
    artifact_path: str | None = None
    snapshot_id: str | None = None
    restored: bool = False
    postchecks: dict[str, Any] = field(default_factory=dict)
    profile_triggered: list[str] = field(default_factory=list)
    attempts: int = 0

    def summary(self) -> str:
        status = "BLOCKED" if self.blocked else ("OK" if self.success else "FAILED")
        lines = [
            f"[{status}] tier={self.tier} run={self.run_id}",
            self.diagnosis,
        ]
        if self.reasons:
            lines.append("reasons: " + "; ".join(self.reasons[:4]))
        if self.artifact_path:
            lines.append(f"log: {self.artifact_path}")
        if self.restored:
            lines.append("snapshot restored (rollback performed)")
        return "\n".join(lines)


def _text_of(node) -> str:
    return (node.text or b"").decode("utf-8", errors="replace")


def _paths_from_commands(commands: list[str], decision: policy.PolicyDecision) -> list[str]:
    """Collect concrete mutation targets for snapshotting from the AST."""
    paths: list[str] = [p for p in decision.mutating_paths if p and p != "(unknown)"]
    for command in commands:
        root = static.parse(command)
        for node in _walk(root):
            if node.type not in ("word", "string"):
                continue
            token = _text_of(node).strip().strip("\"'")
            if not token or token.startswith("-") or "=" in token:
                continue
            candidate = os.path.abspath(os.path.expanduser(token))
            looks_like_path = token.startswith("/") or "/" in token
            if looks_like_path and os.path.isdir(os.path.dirname(candidate) or "/"):
                paths.append(candidate)
            elif os.path.isfile(candidate):
                paths.append(candidate)
    return list(dict.fromkeys(paths))


def _walk(node):
    yield node
    for child in node.children:
        yield from _walk(child)


class Engine:
    """Closed-loop diagnostic engine with deterministic safety gates."""

    def __init__(
        self,
        *,
        client: LlamaClient | None = None,
        context_manager: context.ContextManager | None = None,
        audit=None,
        use_model: bool = True,
        confirmation: ConfirmationCallback | None = None,
    ):
        self.client = client or LlamaClient()
        self.context = context_manager or context.ContextManager()
        self.audit = audit
        self.use_model = use_model
        self.confirmation = confirmation
        self.ratchet = RiskRatchet()
        self.breaker = CircuitBreaker()

    def _model_output(self, goal: str, messages: list[dict[str, str]]) -> schema.AgentOutput:
        if self.use_model:
            try:
                raw = self.client.generate(messages)
                return schema.parse_model_output(raw)
            except (ModelUnavailable, ValueError):
                pass
        return FallbackPlanner().plan(goal)

    def _log(self, phase: str, **kwargs: Any) -> None:
        if self.audit is not None:
            self.audit.log(phase, **kwargs)

    def run(
        self,
        goal: str,
        *,
        dry_run: bool = False,
        max_retries: int = MAX_RETRIES,
    ) -> RunResult:
        run_id = compactor.new_run_id()
        profile = self.context.live.refresh(goal)
        episode = self.context.begin(goal, run_id, profile)
        self.ratchet.reset()
        self.breaker.reset()
        extra_context = ""
        result = RunResult(
            goal=goal,
            run_id=run_id,
            success=False,
            profile_triggered=profile.triggered,
        )

        for attempt in range(max_retries + 1):
            result.attempts = attempt + 1
            messages = [
                {"role": "system", "content": schema.system_prompt()},
                {
                    "role": "user",
                    "content": profiler.build_user_prompt(goal, profile)
                    + f"\n<session_ledger>{self.context.ledger.render()}</session_ledger>"
                    + (f"\n{extra_context}" if extra_context else ""),
                },
            ]
            output = self._model_output(goal, messages)
            result.diagnosis = output.diagnosis
            result.commands = output.commands

            # 1. Static gate.
            static_failures: list[str] = []
            for command in output.commands:
                analysis = static.analyze(command)
                if not analysis.ok:
                    static_failures.extend(analysis.errors)
            if static_failures:
                result.reasons = static_failures
                self._log("static_failed", run_id=run_id, goal=goal, outcome="static_failed",
                          detail={"errors": static_failures, "attempt": attempt})
                extra_context = (
                    "<execution_result exit_code=-1>Static gate rejected commands:\n"
                    + "\n".join(static_failures[:20])
                    + "</execution_result>"
                )
                continue

            # 2. Fail-closed policy gate.
            decision = policy.classify_all(
                output.commands, cwd=os.getcwd(), home=os.path.expanduser("~")
            )
            result.tier = decision.tier
            result.reasons = list(decision.reasons)
            if decision.blocked or decision.tier >= 3:
                result.blocked = True
                self._log("blocked", run_id=run_id, goal=goal, tier=decision.tier,
                          outcome="blocked", detail=decision.to_dict())
                self.context.complete("blocked", artifact_log_path=None)
                return result

            # 3. Monotonic ratchet (retries only).
            if attempt > 0:
                ratchet_decision = self.ratchet.check_retry(output.commands, decision.tier)
                if not ratchet_decision.allowed:
                    result.reasons.append(ratchet_decision.reason)
                    self._log("ratchet_halt", run_id=run_id, goal=goal,
                              outcome="ratchet_halt", detail={"reason": ratchet_decision.reason})
                    break
            self.ratchet.pin(decision.tier)

            # 4. Capability routing / pre-flight.
            joined = "\n".join(output.commands)
            writable = (
                ("__ALL__",) if decision.tier == 2 else (os.getcwd(), "/tmp")
            )
            route = sandbox.route(
                joined, decision.tier, cwd=os.getcwd(), writable_paths=writable
            )
            route.commands = tuple(output.commands)
            self._log("route", run_id=run_id, goal=goal, tier=decision.tier,
                      outcome="routed", detail={"kind": route.kind, "warnings": route.warnings})

            # Dry-run stops here: show the plan and pre-flight output, never
            # prompt for approval, snapshot, or mutate anything.
            if dry_run:
                compacted = compactor.compact("", route.display, 0, run_id=run_id, goal=goal)
                result.envelope = compacted.envelope
                result.stdout = route.display
                result.artifact_path = compacted.artifact_path
                result.success = True
                result.reasons.extend(route.warnings)
                self.context.complete(
                    "dry_run", artifact_log_path=compacted.artifact_path
                )
                return result

            if decision.tier >= 1:
                if route.diff is not None and not route.diff.success:
                    result.reasons.extend(route.diff.warnings or ["sandbox dry-run failed"])
                    break
                if self.confirmation is None or not self.confirmation(decision, route):
                    result.reasons.append("user did not approve mutation")
                    self.context.complete("not_approved")
                    return result

            # 5. Pre-execution snapshot.
            paths = _paths_from_commands(output.commands, decision)
            snap: snapshot.Snapshot | None = None
            if paths and decision.tier >= 1:
                snap = snapshot.create_snapshot(paths, goal=goal)
                result.snapshot_id = snap.tx_id
                self._log("snapshot", run_id=run_id, tx_id=snap.tx_id, goal=goal,
                          outcome="snapshot", detail=snap.to_dict())

            # 6. Confined execution.
            confined_paths = ("/",) if decision.tier == 2 else (os.getcwd(), "/tmp")
            proc, confinement = confine.run_confined(
                joined,
                cwd=os.getcwd(),
                writable_paths=confined_paths,
                timeout=30,
            )
            if confinement.warnings:
                result.reasons.extend(confinement.warnings)
            compacted = compactor.compact(
                proc.stdout, proc.stderr, proc.returncode, run_id=run_id, goal=goal
            )
            result.envelope = compacted.envelope
            result.stdout = proc.stdout or ""
            result.stderr = proc.stderr or ""
            result.artifact_path = compacted.artifact_path
            self._log("executed", run_id=run_id, tx_id=result.snapshot_id, goal=goal,
                      command=joined, tier=decision.tier, exit_code=proc.returncode,
                      outcome="executed" if proc.returncode == 0 else "failed",
                      artifact_path=compacted.artifact_path,
                      detail={"warnings": confinement.warnings, "route": route.kind})

            # 7. Deterministic post-conditions.
            conditions = postcheck.infer_postconditions(
                output.commands,
                mutating_paths=paths,
                secondary_check=output.secondary_check,
                cwd=os.getcwd(),
            )
            checks = postcheck.run_postchecks(conditions)
            result.postchecks = checks.to_dict()
            if proc.returncode == 0 and checks.all_passed:
                result.success = True
                self.context.complete(
                    "success",
                    snapshot_id=result.snapshot_id,
                    mutated_paths=paths,
                    artifact_log_path=compacted.artifact_path,
                )
                return result

            # 8. Failure path: breaker + compacted retry.
            self.breaker.record(joined, proc.returncode, proc.stderr)
            failure_note = f"exit={proc.returncode}\n{compacted.envelope}"
            if checks.outcomes and not checks.all_passed:
                failed = [c for c in checks.outcomes if not c.passed]
                failure_note += "\nPost-condition failures:\n" + "\n".join(
                    f"- {c.condition.name}: {c.output[:200]}" for c in failed[:5]
                )
            extra_context = failure_note[: MAX_RETRIES * 1200]
            if self.breaker.tripped:
                result.reasons.append(self.breaker.state.reason)
                if snap is not None:
                    errors = snap.restore()
                    if not errors:
                        result.restored = True
                    else:
                        result.reasons.extend(errors)
                    self._log("rollback", run_id=run_id, tx_id=snap.tx_id, goal=goal,
                              outcome="rollback", detail={"errors": errors})
                self.context.complete(
                    "breaker_tripped",
                    snapshot_id=result.snapshot_id,
                    mutated_paths=paths,
                    artifact_log_path=compacted.artifact_path,
                )
                break

        self.context.complete(
            "failed",
            snapshot_id=result.snapshot_id,
            artifact_log_path=result.artifact_path,
        )
        return result


__all__ = [
    "Engine",
    "LlamaClient",
    "FallbackPlanner",
    "RiskRatchet",
    "CircuitBreaker",
    "RunResult",
    "ModelUnavailable",
    "DEFAULT_BASE_URL",
]
