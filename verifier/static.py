"""Static gate: ``bash -n`` -> ``shellcheck`` -> tree-sitter-bash AST.

Nothing from this module executes user commands. It only parses and lints.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass, field

import tree_sitter_bash as tsb
from tree_sitter import Language, Parser

_BASH_LANGUAGE: Language | None = None
TIMEOUT_SECONDS = 5


def language() -> Language:
    """Load (once) the tree-sitter bash grammar."""
    global _BASH_LANGUAGE
    if _BASH_LANGUAGE is None:
        _BASH_LANGUAGE = Language(tsb.language())
    return _BASH_LANGUAGE


def parser() -> Parser:
    return Parser(language())


def parse(command: str):
    """Parse a shell string, returning the tree-sitter root node."""
    return parser().parse(command.encode("utf-8", errors="replace")).root_node


@dataclass
class StaticResult:
    command: str
    syntax_ok: bool
    syntax_error: str | None = None
    shellcheck_available: bool = True
    shellcheck_issues: list[dict] = field(default_factory=list)
    shellcheck_error: str | None = None
    ast_error: str | None = None

    @property
    def ok(self) -> bool:
        """Syntax is mandatory; shellcheck *errors* are mandatory too."""
        if not self.syntax_ok or self.ast_error:
            return False
        return not any(
            issue.get("level") == "error" for issue in self.shellcheck_issues
        )

    @property
    def errors(self) -> list[str]:
        out: list[str] = []
        if self.syntax_error:
            out.append(f"syntax: {self.syntax_error}")
        if self.ast_error:
            out.append(f"ast: {self.ast_error}")
        for issue in self.shellcheck_issues:
            if issue.get("level") == "error":
                out.append(f"shellcheck SC{issue.get('code')}: {issue.get('message')}")
        return out

    def to_dict(self) -> dict:
        return {
            "command": self.command,
            "ok": self.ok,
            "syntax_error": self.syntax_error,
            "shellcheck_available": self.shellcheck_available,
            "shellcheck_issues": self.shellcheck_issues,
            "ast_error": self.ast_error,
        }


def syntax_check(command: str) -> tuple[bool, str | None]:
    """Run ``bash -n`` without executing the command."""
    try:
        proc = subprocess.run(
            ["bash", "-n", "-c", command],
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"bash -n unavailable: {exc}"
    if proc.returncode == 0:
        return True, None
    return False, (proc.stderr or "bash -n failed").strip()[:500]


def shellcheck_check(command: str) -> tuple[bool, list[dict], str | None]:
    """Run ``shellcheck -s bash -f json -`` over the command text."""
    binary = shutil.which("shellcheck")
    if binary is None:
        return False, [], "shellcheck not installed"
    try:
        proc = subprocess.run(
            [binary, "-s", "bash", "-f", "json", "-"],
            input=command,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return True, [], f"shellcheck failed to run: {exc}"
    try:
        issues = json.loads(proc.stdout or "[]")
    except json.JSONDecodeError:
        issues = []
    if not isinstance(issues, list):
        issues = []
    return True, issues, None


def normalize_command(command: str) -> str:
    """Canonicalize a command for stable circuit-breaker hashing."""
    command = re.sub(r"#.*$", "", command, flags=re.MULTILINE)
    command = re.sub(r"\s+", " ", command).strip()
    return command


def analyze(command: str) -> StaticResult:
    """Run the full static gate (parse + lint, no execution)."""
    syntax_ok, syntax_error = syntax_check(command)
    available, issues, shell_error = shellcheck_check(command)
    root = parse(command)
    ast_error = None
    if root.type == "ERROR" or (root.child_count == 0 and command.strip()):
        ast_error = "tree-sitter could not parse command"
    return StaticResult(
        command=command,
        syntax_ok=syntax_ok,
        syntax_error=syntax_error,
        shellcheck_available=available,
        shellcheck_issues=issues,
        shellcheck_error=shell_error,
        ast_error=ast_error,
    )


__all__ = [
    "StaticResult",
    "parse",
    "parser",
    "language",
    "analyze",
    "syntax_check",
    "shellcheck_check",
    "normalize_command",
]
