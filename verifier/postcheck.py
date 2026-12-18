"""Deterministic post-condition registry.

OS-level checks are inferred from the *verified* command AST, never from the
model's claims. The model's ``secondary_check`` is allowed only as an extra
read-only check and is rejected when it is a tautology or would mutate state.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field

from . import policy

TIMEOUT_SECONDS = 15

TAUTOLOGIES: frozenset[str] = frozenset(
    {"true", ":", "false", "exit 0", "echo", "printf", "sleep 0", ":", "!", "test"}
)
_TAUTOLOGY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^echo\s*(\"\"|''|\s*)$"),
    re.compile(r"^printf\s*(\"\"|''|\s*)$"),
    re.compile(r"^:\s*(#.*)?$"),
    re.compile(r"^true\s*(#.*)?$"),
)


@dataclass(frozen=True)
class PostCondition:
    name: str
    check_command: str
    expected: str | None = None
    origin: str = "registry"  # registry | secondary

    def description(self) -> str:
        suffix = f" (expects: {self.expected})" if self.expected else ""
        return f"{self.name}: `{self.check_command}`{suffix}"


@dataclass
class CheckOutcome:
    condition: PostCondition
    returncode: int
    output: str
    passed: bool


@dataclass
class PostCheckResult:
    outcomes: list[CheckOutcome] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        return all(outcome.passed for outcome in self.outcomes)

    def to_dict(self) -> dict:
        return {
            "all_passed": self.all_passed,
            "checks": [
                {
                    "name": o.condition.name,
                    "command": o.condition.check_command,
                    "passed": o.passed,
                    "returncode": o.returncode,
                    "output": o.output[:500],
                }
                for o in self.outcomes
            ],
        }


def validate_secondary_check(command: str | None, *, cwd: str | None = None) -> tuple[bool, str]:
    """Return (valid, reason) for a model-supplied secondary check."""
    if command is None:
        return True, "not supplied"
    normalized = command.strip().lower()
    if not normalized:
        return True, "not supplied"
    if normalized in TAUTOLOGIES or any(p.match(normalized) for p in _TAUTOLOGY_PATTERNS):
        return False, "secondary_check is a tautology or no-op"
    decision = policy.classify(command, cwd=cwd)
    if decision.blocked or decision.tier != 0:
        return False, "secondary_check must be a Tier 0 read-only command"
    if any(">" in path or ">" in command for path in decision.mutating_paths):
        return False, "secondary_check must not redirect output"
    return True, "ok"


def _service_unit(command: str) -> str | None:
    match = re.search(
        r"(?:systemctl|service)\s+(?:start|stop|restart|reload|enable|disable|status)\s+"
        r"([^\s;|&]+)",
        command,
    )
    return match.group(1) if match else None


def infer_postconditions(
    commands: list[str],
    *,
    mutating_paths: list[str] | None = None,
    secondary_check: str | None = None,
    cwd: str | None = None,
) -> list[PostCondition]:
    """Derive deterministic OS checks from the command list."""
    conditions: list[PostCondition] = []
    seen: set[str] = set()

    def add(condition: PostCondition) -> None:
        key = (condition.name, condition.check_command)
        if key not in seen:
            seen.add(key)
            conditions.append(condition)

    for command in commands:
        unit = _service_unit(command)
        if unit and re.search(r"\b(start|restart|enable)\b", command):
            add(
                PostCondition(
                    name=f"service active: {unit}",
                    check_command=f"systemctl is-active {unit}",
                    expected="active",
                )
            )
            add(
                PostCondition(
                    name=f"listening sockets for {unit}",
                    check_command="ss -tulpn",
                )
            )
        if re.search(r"\bnginx\b", command):
            add(PostCondition(name="nginx config valid", check_command="nginx -t", expected="successful"))
        if re.search(r"\b(sshd|sshd_config)\b", command):
            add(PostCondition(name="sshd config valid", check_command="sshd -t"))
        if re.search(r"\bvisudo\b", command):
            add(PostCondition(name="sudoers syntax valid", check_command="visudo -c"))
        package = re.search(r"(?:apt-get|apt|pacman|dnf|yum|apk)\s+(?:install|add|-S)\s+(?:-y\s+)?([^\s]+)", command)
        if package:
            name = package.group(1)
            if "pacman" in command:
                add(PostCondition(name=f"package installed: {name}", check_command=f"pacman -Q {name}"))
            elif "apk" in command:
                add(PostCondition(name=f"package installed: {name}", check_command=f"apk info -e {name}"))
            else:
                add(
                    PostCondition(
                        name=f"package installed: {name}",
                        check_command=f"dpkg -s {name}",
                        expected="install ok installed",
                    )
                )

    for path in mutating_paths or []:
        if path and path != "(unknown)":
            add(
                PostCondition(
                    name=f"file exists: {path}",
                    check_command=f"test -e {path}",
                )
            )

    if secondary_check:
        valid, reason = validate_secondary_check(secondary_check, cwd=cwd)
        if valid and secondary_check.strip():
            add(
                PostCondition(
                    name="model secondary check",
                    check_command=secondary_check.strip(),
                    origin="secondary",
                )
            )
    return conditions


def _default_runner(command: str, timeout: int) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            ["bash", "-c", command],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return -1, str(exc)
    return proc.returncode, ((proc.stdout or "") + (proc.stderr or "")).strip()[:4000]


def run_postchecks(
    conditions: list[PostCondition],
    *,
    runner=None,
    timeout: int = TIMEOUT_SECONDS,
) -> PostCheckResult:
    """Execute the registry checks with a bounded, deterministic runner."""
    runner = runner or _default_runner
    result = PostCheckResult()
    for condition in conditions:
        rc, output = runner(condition.check_command, timeout)
        if condition.expected:
            passed = rc == 0 and condition.expected.lower() in output.lower()
        else:
            passed = rc == 0
        result.outcomes.append(CheckOutcome(condition, rc, output, passed))
    return result


__all__ = [
    "PostCondition",
    "PostCheckResult",
    "CheckOutcome",
    "infer_postconditions",
    "validate_secondary_check",
    "run_postchecks",
    "TAUTOLOGIES",
]
