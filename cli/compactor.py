"""Deterministic stdout/stderr compactor and artifact offloader.

Full output is saved verbatim to ``/tmp/orchestrator/runs/<run_id>.log``. Only
a bounded (<= 600 token) envelope is fed back into the model on a retry.
"""

from __future__ import annotations

import os
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from .profiler import estimate_tokens

MAX_ENVELOPE_TOKENS = 600
FIRST_LINES = 10
LAST_LINES = 25
ERROR_CONTEXT_LINES = 2

_ANSI_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1b\\))")
_ERROR_RE = re.compile(
    r"(?i)\b(error|failed|failure|fatal|denied|refused|not found|no such|cannot|"
    r"permission denied|exception|traceback|panic|timeout|invalid)\b"
)


def runs_dir() -> Path:
    override = os.environ.get("ORCHESTRATOR_RUN_DIR")
    return Path(override).expanduser() if override else Path("/tmp/orchestrator/runs")


def new_run_id() -> str:
    return f"{int(time.time() * 1000)}-{uuid.uuid4().hex[:8]}"


def strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences and normalize carriage returns."""
    text = _ANSI_RE.sub("", text)
    # Progress bars use \r to overwrite a line; only the final segment matters.
    text = re.sub(r"[^\n]*\r([^\n]*)", r"\1", text)
    return text.replace("\r", "\n")


def collapse_repeats(lines: list[str], *, threshold: int = 3) -> list[str]:
    """Collapse runs of >= ``threshold`` identical lines into one marker."""
    result: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        run = 1
        while index + run < len(lines) and lines[index + run] == line:
            run += 1
        if run >= threshold:
            result.append(f"[repeated {run}x] {line}")
        else:
            result.extend([line] * run)
        index += run
    return result


def error_lines(lines: list[str]) -> list[str]:
    """Collect error matches plus two lines of surrounding context."""
    hits = {i for i, line in enumerate(lines) if _ERROR_RE.search(line)}
    selected: set[int] = set()
    for index in hits:
        for offset in range(-ERROR_CONTEXT_LINES, ERROR_CONTEXT_LINES + 1):
            candidate = index + offset
            if 0 <= candidate < len(lines):
                selected.add(candidate)
    return [lines[i] for i in sorted(selected)]


@dataclass
class CompactedResult:
    run_id: str
    artifact_path: str
    envelope: str
    token_count: int
    truncated: bool = False
    line_count: int = 0


def compact(
    stdout: str,
    stderr: str,
    exit_code: int,
    *,
    run_id: str | None = None,
    goal: str = "",
) -> CompactedResult:
    """Offload full output and build the bounded retry envelope."""
    run_id = run_id or new_run_id()
    directory = runs_dir()
    directory.mkdir(parents=True, exist_ok=True)
    artifact = directory / f"{run_id}.log"
    full_output = (
        f"=== stdout ===\n{stdout or ''}\n=== stderr ===\n{stderr or ''}\n"
        f"=== exit code: {exit_code} ===\n"
    )
    artifact.write_text(full_output, encoding="utf-8", errors="replace")

    cleaned = strip_ansi(stdout + "\n" + stderr)
    lines = [line.rstrip() for line in cleaned.splitlines() if line.strip()]
    lines = collapse_repeats(lines)

    sections: list[tuple[str, list[str]]] = [
        ("error evidence", error_lines(lines)),
        ("first lines", lines[:FIRST_LINES]),
        ("last lines", lines[-LAST_LINES:]),
    ]

    def render() -> str:
        parts = [
            f"<execution_result exit_code={exit_code}>",
            f"goal: {goal[:120]}" if goal else "",
        ]
        parts = [p for p in parts if p]
        for title, content in sections:
            parts.append(f"[{title}]")
            parts.extend(content)
        parts.append(f"[full log] {artifact}")
        parts.append("</execution_result>")
        return "\n".join(parts)

    envelope = render()
    truncated = estimate_tokens(envelope) > MAX_ENVELOPE_TOKENS
    # Trim least-important sections first while staying under the hard cap.
    while estimate_tokens(envelope) > MAX_ENVELOPE_TOKENS:
        if sections[2][1]:
            sections[2] = ("last lines", sections[2][1][:-5])
        elif sections[1][1]:
            sections[1] = ("first lines", sections[1][1][:-3])
        elif sections[0][1]:
            sections[0] = ("error evidence", sections[0][1][:-3])
        else:
            envelope = envelope[: MAX_ENVELOPE_TOKENS * 4]
            truncated = True
            break
        envelope = render()

    return CompactedResult(
        run_id=run_id,
        artifact_path=str(artifact),
        envelope=envelope,
        token_count=estimate_tokens(envelope),
        truncated=truncated,
        line_count=len(lines),
    )


__all__ = [
    "CompactedResult",
    "MAX_ENVELOPE_TOKENS",
    "compact",
    "strip_ansi",
    "collapse_repeats",
    "error_lines",
    "estimate_tokens",
    "new_run_id",
]
