"""Capability Router: OverlayFS diffs for Tier 1, native dry-runs for Tier 2.

Tier 1 commands are executed inside bubblewrap with an OverlayFS upper dir on
the host. The real workspace is never touched; the captured upper dir is turned
into a unified diff that is shown to the user before approval.

Tier 2 commands are checked with their native simulation/verification flags
(``apt-get -s``, ``nginx -t``, ``systemd-analyze verify``, ``visudo -c`` ...).
"""

from __future__ import annotations

import difflib
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

TIMEOUT_SECONDS = 30
MAX_DIFF_LINES = 200


def bwrap_available() -> bool:
    return shutil.which("bwrap") is not None


@dataclass
class FileChange:
    path: str
    kind: str  # added | modified | deleted | binary-modified
    detail: str = ""


@dataclass
class DiffResult:
    success: bool
    returncode: int
    changes: list[FileChange] = field(default_factory=list)
    diff_text: str = ""
    stderr: str = ""
    warnings: list[str] = field(default_factory=list)
    upper_dirs: tuple[str, ...] = ()

    @property
    def display(self) -> str:
        if not self.changes and not self.diff_text:
            return "(no filesystem changes detected in sandbox)"
        header = "\n".join(f"[{c.kind}] {c.path}" for c in self.changes[:50])
        if not header:
            header = "[modified] (unified diff below)"
        return f"{header}\n\n{self.diff_text}".strip()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _compare_files(upper_file: Path, real_file: Path, display_path: str) -> FileChange | str:
    """Return a FileChange or a unified diff string (empty when identical)."""
    if not real_file.exists():
        return FileChange(display_path, "added", f"sha256={_sha256(upper_file)}")
    try:
        original = real_file.read_text(encoding="utf-8", errors="strict")
        proposed = upper_file.read_text(encoding="utf-8", errors="strict")
    except (UnicodeDecodeError, OSError):
        return FileChange(
            display_path,
            "binary-modified",
            f"before={_sha256(real_file)[:12]} after={_sha256(upper_file)[:12]}",
        )
    if original == proposed:
        return ""
    diff = "".join(
        difflib.unified_diff(
            original.splitlines(keepends=True),
            proposed.splitlines(keepends=True),
            fromfile=f"a/{display_path.lstrip('/')}",
            tofile=f"b/{display_path.lstrip('/')}",
            n=3,
        )
    )
    return diff


def _walk_upper(upper: Path, root: str) -> tuple[list[FileChange], list[str]]:
    changes: list[FileChange] = []
    diff_parts: list[str] = []
    try:
        entries = sorted(upper.rglob("*"))
    except OSError:
        return changes, diff_parts
    for entry in entries:
        if not entry.is_file():
            continue
        rel = entry.relative_to(upper).as_posix()
        name = entry.name
        if name.startswith(".wh."):
            changes.append(FileChange(os.path.join(root, name[4:]), "deleted"))
            continue
        display = os.path.join(root, rel)
        real = Path(root) / rel
        result = _compare_files(entry, real, display)
        if isinstance(result, FileChange):
            changes.append(result)
        elif result:
            diff_parts.append(result)
        if len(changes) + len(diff_parts) >= MAX_DIFF_LINES:
            break
    return changes, diff_parts


def overlay_diff(
    command: str,
    *,
    cwd: str | None = None,
    writable_paths: tuple[str, ...] = (),
    timeout: int = TIMEOUT_SECONDS,
) -> DiffResult:
    """Dry-run ``command`` inside bubblewrap and return its filesystem diff."""
    if not bwrap_available():
        return DiffResult(
            success=False,
            returncode=-1,
            warnings=["bwrap not available; Tier 1 dry-run failed closed"],
        )
    workdir = cwd or os.getcwd()
    roots = [os.path.abspath(workdir), "/tmp"]
    roots = list(dict.fromkeys(r for r in roots if os.path.isdir(r)))
    for path in writable_paths:
        absolute = os.path.abspath(path)
        if os.path.isdir(absolute) and absolute not in roots:
            roots.append(absolute)

    tmpdir = tempfile.mkdtemp(prefix="orchestrator-overlay-", dir="/tmp")
    args = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc"]
    upper_dirs: list[str] = []
    try:
        for index, root in enumerate(roots):
            upper = Path(tmpdir) / f"upper{index}"
            work = Path(tmpdir) / f"work{index}"
            upper.mkdir(parents=True, exist_ok=True)
            work.mkdir(parents=True, exist_ok=True)
            args += ["--overlay-src", root, "--overlay", str(upper), str(work), root]
            upper_dirs.append(str(upper))
        args += ["--chdir", workdir, "--", "bash", "-c", command]
        try:
            proc = subprocess.run(
                args,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return DiffResult(
                success=False,
                returncode=124,
                warnings=[f"sandbox dry-run timed out after {timeout}s"],
            )
        except OSError as exc:
            return DiffResult(success=False, returncode=-1, warnings=[str(exc)])

        changes: list[FileChange] = []
        diff_parts: list[str] = []
        for root, upper in zip(roots, upper_dirs):
            found, diff = _walk_upper(Path(upper), root)
            changes.extend(found)
            diff_parts.extend(diff)
        return DiffResult(
            success=proc.returncode == 0,
            returncode=proc.returncode,
            changes=changes,
            diff_text="".join(diff_parts)[:8000],
            stderr=(proc.stderr or "")[:2000],
            warnings=[] if proc.returncode == 0 else [f"dry-run exited {proc.returncode}"],
            upper_dirs=tuple(upper_dirs),
        )
    finally:
        # Upper dirs are inspected above; the temp tree is disposed of here.
        shutil.rmtree(tmpdir, ignore_errors=True)


@dataclass
class PreflightResult:
    checker: str | None
    ok: bool
    output: str
    returncode: int | None
    warnings: list[str] = field(default_factory=list)


_PREFLIGHT_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^(?:sudo\s+)?(?:apt|apt-get)\s+"), "apt"),
    (re.compile(r"^(?:sudo\s+)?pacman\s+"), "pacman"),
    (re.compile(r"^(?:sudo\s+)?(?:dnf|yum)\s+"), "dnf"),
    (re.compile(r"^(?:sudo\s+)?systemctl\s+"), "systemctl"),
    (re.compile(r"^(?:sudo\s+)?nginx\b"), "nginx"),
    (re.compile(r"^(?:sshd|/usr/sbin/sshd)\b"), "sshd"),
    (re.compile(r"^(?:sudo\s+)?visudo\b"), "visudo"),
    (re.compile(r"^(?:sudo\s+)?(?:apachectl|httpd)\b"), "apache"),
    (re.compile(r"^(?:sudo\s+)?ufw\s+"), "ufw"),
)

FLAGS_TO_STRIP = ("-y", "--yes", "--assumeyes", "--noconfirm", "--force", "-f")


def _clean_args(command: str) -> str:
    words = command.split()
    return " ".join(w for w in words if w not in FLAGS_TO_STRIP)


def preflight_command(command: str) -> str | None:
    """Map a Tier 2 command to its native verification command."""
    cleaned = _clean_args(command)
    for pattern, kind in _PREFLIGHT_RULES:
        if not pattern.match(command):
            continue
        rest = re.sub(r"^(?:sudo\s+)?(?:apt|apt-get|pacman|dnf|yum|systemctl|nginx|sshd|visudo|apachectl|httpd|ufw)\s*", "", cleaned).strip()
        if kind == "apt":
            return f"apt-get -s {rest}".strip()
        if kind == "pacman":
            return f"pacman --dryrun {rest}".strip()
        if kind == "dnf":
            return f"dnf --dryrun {rest}".strip()
        if kind == "systemctl":
            match = re.search(r"\b([^\s/]+\.service|[^\s/]+\.socket|[^\s/]+\.timer)\b", rest)
            unit = match.group(1) if match else ""
            candidate = f"/etc/systemd/system/{unit}" if unit else ""
            if candidate and os.path.exists(candidate):
                return f"systemd-analyze verify {candidate} | head -20"
            if unit:
                return f"systemctl cat {unit} | head -20"
            # Scope the fallback to services only; unscoped list-units dumps
            # dozens of irrelevant .device units.
            return "systemctl list-units --type=service --no-pager | head -20"
        if kind == "nginx":
            return "nginx -t"
        if kind == "sshd":
            return "sshd -t"
        if kind == "visudo":
            return "visudo -c"
        if kind == "apache":
            return "apachectl configtest"
        if kind == "ufw":
            return f"ufw --dry-run {rest}".strip()
    return None


def preflight(command: str, *, timeout: int = TIMEOUT_SECONDS) -> PreflightResult:
    """Execute the native pre-flight checker for a Tier 2 command."""
    checker = preflight_command(command)
    if checker is None:
        return PreflightResult(
            checker=None,
            ok=False,
            output="",
            returncode=None,
            warnings=["no native dry-run available; explicit user approval required"],
        )
    # Checkers are themselves read-only verification commands.
    try:
        proc = subprocess.run(
            ["bash", "-c", checker],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return PreflightResult(
            checker=checker, ok=False, output="", returncode=None, warnings=[str(exc)]
        )
    output = ((proc.stdout or "") + (proc.stderr or "")).strip()[:4000]
    warnings = [] if proc.returncode == 0 else [f"pre-flight checker exited {proc.returncode}"]
    return PreflightResult(
        checker=checker,
        ok=proc.returncode == 0,
        output=output,
        returncode=proc.returncode,
        warnings=warnings,
    )


@dataclass
class RouteResult:
    kind: str  # none | overlay | native
    diff: DiffResult | None = None
    preflight: PreflightResult | None = None
    warnings: list[str] = field(default_factory=list)
    commands: tuple[str, ...] = ()

    @property
    def display(self) -> str:
        if self.diff is not None:
            return self.diff.display
        if self.preflight is not None:
            return f"checker: {self.preflight.checker}\n{self.preflight.output}".strip()
        return "no pre-flight route"


def route(
    command: str,
    tier: int,
    *,
    cwd: str | None = None,
    writable_paths: tuple[str, ...] = (),
) -> RouteResult:
    """Route a command to its capability-appropriate pre-flight check."""
    if tier == 0:
        return RouteResult(kind="none")
    if tier == 1:
        diff = overlay_diff(command, cwd=cwd, writable_paths=writable_paths)
        return RouteResult(kind="overlay", diff=diff, warnings=list(diff.warnings))
    if tier == 2:
        result = preflight(command)
        return RouteResult(kind="native", preflight=result, warnings=list(result.warnings))
    return RouteResult(kind="none", warnings=["Tier 3 commands are never routed; hard-blocked"])


__all__ = [
    "bwrap_available",
    "DiffResult",
    "FileChange",
    "PreflightResult",
    "RouteResult",
    "overlay_diff",
    "preflight",
    "preflight_command",
    "route",
]
