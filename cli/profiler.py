"""Two-Tier Intent-Routed Profiler.

The exact same functions in this module are used by the live CLI and by the
Docker training/eval harness (Phase 2/3). That guarantees Turn 1 of the model
never re-runs probes already present in its prompt.

Tier A (always on) is capped at 150 tokens. Tier B probes are attached only
when the user goal matches deterministic keyword sets and are capped at 250
tokens in aggregate. The combined block is capped at 400 tokens.
"""

from __future__ import annotations

import math
import re
import subprocess
from dataclasses import dataclass, field
from typing import Callable, Iterable

#: Cached/static-ish hardware facts are re-sampled cheaply; dynamic facts
#: (pwd, git, services) are always fresh on every call.
PROFILER_VERSION = "2.1.0"

MAX_CORE_TOKENS = 150
MAX_PROBE_TOKENS = 250
MAX_TOTAL_TOKENS = 400
COMMAND_TIMEOUT_SECONDS = 4


CommandRunner = Callable[[str, int], str]


def estimate_tokens(text: str) -> int:
    """Conservative token estimator used for all hard budgets (chars / 4)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def _clip(text: str, budget: int) -> str:
    """Truncate text so its estimate fits in ``budget`` tokens."""
    text = " ".join(text.split())
    if estimate_tokens(text) <= budget:
        return text
    max_chars = budget * 4
    return text[:max(0, max_chars - 1)].rstrip() + "…"


def default_runner(command: str, timeout: int = COMMAND_TIMEOUT_SECONDS) -> str:
    """Run a probe command with a hard timeout, returning compacted output."""
    try:
        proc = subprocess.run(
            ["bash", "-c", command],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    output = (proc.stdout or "") + (proc.stderr or "")
    lines = [line.rstrip() for line in output.splitlines() if line.strip()]
    return "\n".join(lines[:40])


@dataclass(frozen=True)
class Probe:
    """A deterministic Tier B probe definition."""

    name: str
    keywords: tuple[str, ...]
    commands: tuple[tuple[str, str], ...]  # (label, shell command)
    max_lines: int = 15

    def matches(self, goal: str) -> bool:
        lowered = goal.lower()
        return any(
            re.search(rf"\b{re.escape(keyword)}\b", lowered)
            for keyword in self.keywords
        )


CORE_PROBES: tuple[tuple[str, str], ...] = (
    ("os", "cat /etc/os-release 2>/dev/null | grep -E '^(PRETTY_NAME|ID)=' | head -2"),
    ("kernel", "uname -r 2>/dev/null"),
    (
        "user",
        "printf 'user=%s ' \"$(id -un 2>/dev/null)\"; "
        "if sudo -n true 2>/dev/null; then printf 'sudo=yes'; else printf 'sudo=no'; fi",
    ),
    ("pwd", "pwd 2>/dev/null"),
    (
        "pkgmgr",
        "for p in apt-get pacman dnf yum apk; do c=$(command -v \"$p\" 2>/dev/null) "
        "&& { printf '%s' \"$p\"; break; }; done",
    ),
    (
        "failed_units",
        "u=$(systemctl --failed --no-legend 2>/dev/null | awk '{print $2}' | head -5 | "
        "tr '\\n' ','); printf 'count=%s units=%s' "
        "\"$(systemctl --failed --no-legend 2>/dev/null | wc -l)\" \"${u:-none}\"",
    ),
)


TIER_B_PROBES: tuple[Probe, ...] = (
    Probe(
        name="networking",
        keywords=("port", "502", "refused", "nginx", "dns", "bind", "listen", "socket"),
        commands=(
            ("ss", "ss -tulpn 2>/dev/null | head -12"),
            (
                "logs",
                "journalctl -n 15 --no-pager 2>/dev/null | grep -iE "
                "'nginx|bind|dns|502|refused' | tail -15",
            ),
        ),
        max_lines=15,
    ),
    Probe(
        name="storage",
        keywords=("space", "full", "inode", "mount", "disk", "df", "storage"),
        commands=(
            ("df -h", "df -h 2>/dev/null | head -12"),
            ("df -i", "df -i 2>/dev/null | head -12"),
            ("top dirs", "du -sh --max-depth=1 . 2>/dev/null | sort -hr | head -5"),
        ),
        max_lines=15,
    ),
    Probe(
        name="services",
        keywords=("failed", "crash", "oom", "service", "restart", "systemctl"),
        commands=(
            (
                "status",
                "for u in $(systemctl --failed --no-legend 2>/dev/null | awk '{print $2}' "
                "| head -3); do systemctl status \"$u\" --no-pager -l 2>/dev/null | head -12; done",
            ),
            (
                "oom",
                "dmesg 2>/dev/null | grep -iE 'oom|killed process' | tail -15",
            ),
        ),
        max_lines=15,
    ),
    Probe(
        name="dev_build",
        keywords=("git", "pip", "venv", "npm", "permission", "build", "compile"),
        commands=(
            ("git", "git status -sb 2>/dev/null | head -10"),
            ("runtimes", "printf 'python=%s node=%s' \"$(command -v python3)\" "
             "\"$(command -v node)\""),
            ("perms", "ls -la . 2>/dev/null | head -12"),
        ),
        max_lines=15,
    ),
)


@dataclass
class Profile:
    """Compacted context snapshot produced by the profiler."""

    goal: str
    core: dict[str, str] = field(default_factory=dict)
    probes: dict[str, dict[str, str]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def triggered(self) -> list[str]:
        return [probe.name for probe in TIER_B_PROBES if probe.name in self.probes]

    def render(self) -> str:
        """Render the context block injected into the model prompt."""
        lines = ["<os_context version='2.1'>", "## core"]
        for label, value in self.core.items():
            lines.append(f"- {label}: {_clip(value, 60)}")
        if self.probes:
            lines.append("## triggered_probes")
            for name, outputs in self.probes.items():
                lines.append(f"### {name}")
                for label, value in outputs.items():
                    lines.append(f"- {label}: {_clip(value, 70)}")
        if self.warnings:
            lines.append("## warnings")
            lines.extend(f"- {_clip(w, 60)}" for w in self.warnings)
        lines.append("</os_context>")
        block = "\n".join(lines)
        return _clip(block, MAX_TOTAL_TOKENS)

    @property
    def token_count(self) -> int:
        return estimate_tokens(self.render())

    def to_dict(self) -> dict[str, object]:
        """Serializable form for the session ledger / Docker harness."""
        return {
            "version": PROFILER_VERSION,
            "goal": self.goal,
            "core": self.core,
            "probes": self.probes,
            "triggered": self.triggered,
            "warnings": self.warnings,
        }


def _collect(
    definitions: Iterable[tuple[str, str]],
    runner: CommandRunner,
    timeout: int,
) -> dict[str, str]:
    collected: dict[str, str] = {}
    for label, command in definitions:
        try:
            collected[label] = runner(command, timeout).strip() or "n/a"
        except Exception as exc:  # pragma: no cover - defensive against custom runners
            collected[label] = f"probe error: {type(exc).__name__}"
    return collected


def build_profile(
    goal: str,
    runner: CommandRunner | None = None,
    *,
    timeout: int = COMMAND_TIMEOUT_SECONDS,
    core_budget: int = MAX_CORE_TOKENS,
    probe_budget: int = MAX_PROBE_TOKENS,
) -> Profile:
    """Build an intent-routed OS profile for ``goal``.

    ``runner`` is injectable so unit tests and the Docker harness can supply
    deterministic outputs without touching the host OS.
    """
    runner = runner or default_runner
    profile = Profile(goal=goal)

    core = _collect(CORE_PROBES, runner, timeout)
    # Enforce the always-on core budget before attaching any probes.
    core_rendered = "\n".join(f"{k}: {v}" for k, v in core.items())
    if estimate_tokens(core_rendered) > core_budget:
        profile.warnings.append(f"core truncated to {core_budget} tokens")
        kept: dict[str, str] = {}
        for key, value in core.items():
            candidate = "\n".join(f"{k}: {v}" for k, v in {**kept, key: value}.items())
            if estimate_tokens(candidate) > core_budget:
                continue
            kept[key] = value
        core = kept
    profile.core = core

    matched = [probe for probe in TIER_B_PROBES if probe.matches(goal)]
    probe_text_parts: list[str] = []
    for probe in matched:
        outputs = _collect(probe.commands, runner, timeout)
        capped: dict[str, str] = {}
        for label, value in outputs.items():
            lines = [line for line in value.splitlines() if line.strip()][: probe.max_lines]
            capped[label] = "\n".join(lines) or "n/a"
        candidate = "\n".join(
            f"{probe.name}/{k}: {v}" for k, v in capped.items()
        )
        if probe_text_parts and (
            estimate_tokens("\n".join(probe_text_parts + [candidate])) > probe_budget
        ):
            profile.warnings.append(f"probes truncated to {probe_budget} tokens")
            break
        probe_text_parts.append(candidate)
        profile.probes[probe.name] = capped

    rendered = profile.render()
    if estimate_tokens(rendered) > MAX_TOTAL_TOKENS:
        profile.warnings.append(f"profile truncated to {MAX_TOTAL_TOKENS} tokens")
    return profile


def build_user_prompt(goal: str, profile: Profile) -> str:
    """Prompt shared by CLI and Docker harness; embeds the routed context."""
    return (
        f"{profile.render()}\n\n"
        f"USER GOAL: {goal}\n\n"
        "Respond with the JSON object only. Use the context above instead of "
        "re-running probes it already contains."
    )


def probe_names_for(goal: str) -> list[str]:
    """Convenience used by tests and the harness to assert routing."""
    return [probe.name for probe in TIER_B_PROBES if probe.matches(goal)]


__all__ = [
    "PROFILER_VERSION",
    "MAX_CORE_TOKENS",
    "MAX_PROBE_TOKENS",
    "MAX_TOTAL_TOKENS",
    "Profile",
    "Probe",
    "build_profile",
    "build_user_prompt",
    "probe_names_for",
    "estimate_tokens",
    "default_runner",
]
