"""Fail-closed allowlist policy (Tier 0-3) with obfuscation blocker.

Every command is classified from the tree-sitter-bash AST. The model's
self-reported ``risk_tier`` is never trusted. Anything not explicitly on the
allowlist fails closed to human approval (Tier 3).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from .static import parse

# --- Allowlists -----------------------------------------------------------

TIER0_BINARIES: frozenset[str] = frozenset(
    {
        "ps", "ss", "netstat", "df", "du", "journalctl", "grep", "egrep", "fgrep", "find",
        "stat", "ls", "cat", "head", "tail", "which", "whereis", "whoami", "id",
        "uname", "hostname", "date", "echo", "printf", "true", "false", "sleep",
        "wc", "sort", "uniq", "cut", "tr", "paste", "pwd", "env", "printenv",
        "command", "builtin", "test", "[", "lsblk", "free", "uptime", "lscpu",
        "cksum", "sha256sum", "md5sum", "diff", "cmp", "strings", "file",
        "readlink", "realpath", "basename", "dirname", "seq", "nl", "od", "xxd",
        "getent", "timedatectl", "hostnamectl", "localectl", "loginctl",
        "systemctl", "pip", "pip3", "pipx", "python", "python3", "git", "sed",
        "awk", "lsattr", "getfacl", "tree", "stat", "mount",
    }
)

TIER1_BINARIES: frozenset[str] = frozenset(
    {
        "sed", "awk", "git", "touch", "mkdir", "cp", "mv", "tee", "truncate",
        "patch", "unzip", "tar", "gzip", "gunzip", "zip", "make", "cmake",
        "gcc", "g++", "cc", "cargo", "go", "javac", "mvn", "gradle", "npm",
        "yarn", "pnpm", "pip", "pip3", "python", "python3", "node", "ruby",
        "php", "perl", "curl", "wget", "rsync", "install", "ln", "rmdir",
        "docker", "podman", "composer", "bundle", "gem", "dotnet",
    }
)

TIER2_BINARIES: frozenset[str] = frozenset(
    {
        "sudo", "systemctl", "service", "apt", "apt-get", "apt-cache", "dpkg",
        "pacman", "dnf", "yum", "apk", "zypper", "ufw", "iptables", "nft",
        "firewall-cmd", "firewalld", "sshd", "nginx", "apache2", "httpd",
        "visudo", "useradd", "usermod", "userdel", "passwd", "chpasswd",
        "groupadd", "groupmod", "mount", "umount", "rm", "chmod", "chown",
        "chgrp", "kill", "pkill", "killall", "reboot", "shutdown", "crontab",
        "sysctl", "ldconfig", "update-alternatives", "setcap", "modprobe",
        "iptables-save", "iptables-restore", "ip", "ip6tables", "chsh",
    }
)

HARD_BLOCKED_BINARIES: frozenset[str] = frozenset(
    {"dd", "mkfs", "mkfs.ext4", "mkfs.xfs", "mkfs.vfat", "shred", "wipefs",
     "fdisk", "cfdisk", "sfdisk", "partprobe", "debugfs", "tunefs", "mkswap"}
)

SHELL_INTERPRETERS: frozenset[str] = frozenset(
    {"sh", "bash", "dash", "zsh", "ksh", "ash", "fish", "exec"}
)
DECODERS_AND_DOWNLOADERS: frozenset[str] = frozenset(
    {"base64", "base32", "base16", "xxd", "openssl", "curl", "wget", "nc",
     "ncat", "socat", "busybox"}
)
INLINE_SCRIPT_BINARIES: frozenset[str] = frozenset(
    {"python", "python3", "perl", "ruby", "node", "php", "lua", "bash", "sh",
     "dash", "zsh", "ksh", "awk", "gawk"}
)
INLINE_FLAGS: frozenset[str] = frozenset(
    {"-c", "-e", "-r", "--eval", "--command", "-E", "-S", "--exec"}
)
EVAL_BINARIES: frozenset[str] = frozenset({"eval", "exec", "source", "."})
EXEC_WRAPPERS: frozenset[str] = frozenset(
    {"xargs", "watch", "time", "nohup", "setsid", "env", "command", "builtin"}
)
#: Prefixes that delegate execution to the following argument without being
#: dynamic-evaluation constructs themselves.
DELEGATING_PREFIXES: frozenset[str] = frozenset({"sudo"})

READ_ONLY_SYSTEMCTL_SUBCOMMANDS: frozenset[str] = frozenset(
    {"status", "is-active", "is-enabled", "is-failed", "list-units",
     "list-unit-files", "show", "cat", "analyze", "--failed", "--all"}
)

PROTECTED_PATHS: tuple[str, ...] = ("/boot", "/etc/shadow", "/etc/gshadow", "/etc/sudoers")
WRITE_REDIRECTS: frozenset[str] = frozenset(
    {">", ">>", ">|", "&>", "&>>", "2>", "2>>", "<>", ">&"}
)

#: Tokens that must never be introduced by a self-healing retry.
ESCALATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(^|\s)sudo(\s|$)"),
    re.compile(r"--force(?:\s|$)"),
    re.compile(r"(^|\s)chmod(\s|$)"),
    re.compile(r"(^|\s)chown(\s|$)"),
    re.compile(r"(^|\s)rm(\s|$)"),
)

_FORK_BOMB_RE = re.compile(r":\s*\(\s*\)\s*\{[^}]*:\s*\|\s*:\s*&")
_VARIABLE_EXEC_RE = re.compile(r"^\$|\$\{")


@dataclass
class PolicyDecision:
    """Deterministic result of classifying one command string."""

    tier: int
    blocked: bool = False
    requires_approval: bool = False
    reasons: list[str] = field(default_factory=list)
    mutating_paths: list[str] = field(default_factory=list)
    unknown_binaries: list[str] = field(default_factory=list)

    @property
    def auto_execute(self) -> bool:
        return self.tier == 0 and not self.blocked and not self.requires_approval

    def to_dict(self) -> dict:
        return {
            "tier": self.tier,
            "blocked": self.blocked,
            "requires_approval": self.requires_approval,
            "reasons": self.reasons,
            "mutating_paths": self.mutating_paths,
            "unknown_binaries": self.unknown_binaries,
        }


def _text(node) -> str:
    if node is None:
        return ""
    return (node.text or b"").decode("utf-8", errors="replace")


def _command_binary(command_node) -> tuple[str, list[str]]:
    """Return (binary, argument words) for a command AST node."""
    name_node = command_node.child_by_field_name("name")
    binary = _text(name_node).strip().strip("\"'")
    args: list[str] = []
    for child in command_node.children:
        if child.type == "word":
            word = _text(child).strip().strip("\"'")
            if word:
                args.append(word)
    return binary, args


def _iter_nodes(node):
    yield node
    for child in node.children:
        yield from _iter_nodes(child)


def find_escalations(command: str) -> list[str]:
    """Return escalation tokens introduced by a command (ratchet support)."""
    found: list[str] = []
    for pattern in ESCALATION_PATTERNS:
        match = pattern.search(command)
        if match:
            found.append(match.group(0).strip())
    return found


def _workspace_roots(cwd: str | None, home: str | None) -> list[str]:
    roots = [os.path.abspath(cwd or os.getcwd())]
    roots.append(os.path.abspath(home or os.path.expanduser("~")))
    roots.append("/tmp")
    return roots


def _path_is_protected(path: str) -> bool:
    path = path.split()[0].strip("\"'")
    return any(path == p or path.startswith(p + "/") for p in PROTECTED_PATHS)


def _path_in_workspace(path: str, roots: list[str]) -> bool:
    if not path.startswith("/"):
        return True
    normalized = os.path.normpath(path)
    return any(
        normalized == root or normalized.startswith(root.rstrip("/") + "/")
        for root in roots
    )


def classify(
    command: str,
    *,
    cwd: str | None = None,
    home: str | None = None,
) -> PolicyDecision:
    """Classify a command string into a monotonic risk tier.

    Tier 3 is returned for any obfuscation construct or unknown binary, so an
    attacker cannot smuggle execution through the allowlist.
    """
    decision = PolicyDecision(tier=0)
    roots = _workspace_roots(cwd, home)

    def bump(tier: int, reason: str) -> None:
        decision.tier = max(decision.tier, tier)
        if reason not in decision.reasons:
            decision.reasons.append(reason)

    root = parse(command)
    if root.type == "ERROR" or (not command.strip()):
        bump(3, "unparseable or empty command")
        decision.blocked = True
        return decision

    if _FORK_BOMB_RE.search(command):
        bump(3, "fork bomb pattern")
        decision.blocked = True

    nodes = list(_iter_nodes(root))

    # --- Obfuscation / dynamic execution constructs -----------------------
    for node in nodes:
        if node.type in ("command_substitution", "process_substitution"):
            bump(3, f"{node.type} is a dynamic execution construct")
            decision.blocked = True

        if node.type == "command_name" and _VARIABLE_EXEC_RE.search(_text(node)):
            bump(3, "indirect variable execution as command name")
            decision.blocked = True

    # --- Pipelines: decoded/downloaded content piped to a shell -----------
    for node in nodes:
        if node.type != "pipeline":
            continue
        commands = [c for c in node.children if c.type == "command"]
        binaries = [_command_binary(c)[0] for c in commands]
        if any(b in SHELL_INTERPRETERS for b in binaries) and any(
            b in DECODERS_AND_DOWNLOADERS for b in binaries
        ):
            bump(3, "decoded/downloaded stream piped to shell interpreter")
            decision.blocked = True

    # --- Redirections ------------------------------------------------------
    for node in nodes:
        if node.type != "file_redirect":
            continue
        operator = ""
        target = ""
        for child in node.children:
            if child.type in WRITE_REDIRECTS or ">" in child.type:
                operator = _text(child)
            elif child.type in ("word", "string", "concatenation"):
                target = target or _text(child).strip().strip("\"'")
        if operator and ">" in operator and operator != ">&":
            decision.mutating_paths.append(target or "(unknown)")
            if target and _path_is_protected(target):
                bump(3, f"write to protected path {target}")
                decision.blocked = True
            elif target and not _path_in_workspace(target, roots):
                bump(2, f"write outside workspace: {target}")
            else:
                bump(1, "output redirection creates/modifies a file")

    # --- Individual commands ----------------------------------------------
    for node in nodes:
        if node.type != "command":
            continue
        binary, args = _command_binary(node)
        if not binary:
            continue

        # Unwrap simple wrappers so `sudo rm` / `env X=1 cmd` are classified
        # by the effective binary as well.
        effective = binary
        if binary in (EXEC_WRAPPERS | DELEGATING_PREFIXES) and args:
            effective = args[0]

        if binary in EVAL_BINARIES or effective in EVAL_BINARIES:
            bump(3, f"dynamic execution builtin: {binary}")
            decision.blocked = True

        if binary in HARD_BLOCKED_BINARIES or effective in HARD_BLOCKED_BINARIES:
            bump(3, f"hard-blocked binary: {effective}")
            decision.blocked = True

        if binary in EXEC_WRAPPERS and binary != "env":
            bump(3, f"indirect execution wrapper: {binary}")
            decision.blocked = True

        if binary in INLINE_SCRIPT_BINARIES and any(
            arg in INLINE_FLAGS for arg in args
        ):
            bump(3, f"inline script execution: {binary}")
            decision.blocked = True

        if "system(" in _text(node) and effective in ("awk", "gawk"):
            bump(3, "awk system() call")
            decision.blocked = True

        if effective == "find":
            words = [_text(c).strip() for c in node.children if c.type == "word"]
            if any(w in ("-exec", "-execdir", "-delete") for w in words):
                bump(3, "find with -exec/-delete")
                decision.blocked = True
            else:
                bump(0, "read-only find")

        if effective == "rm":
            joined = " ".join(args)
            if (
                re.search(r"-(?:[a-z]*r[a-z]*f|f[a-z]*r[a-z]*)", joined)
                and any(a.strip("/") == "" for a in args)
            ):
                bump(3, "recursive forced removal of root")
                decision.blocked = True
            else:
                bump(2, "removal command requires approval")

        if effective in ("chmod", "chown", "chgrp"):
            bump(2, f"permission change: {effective}")

        if binary == "sudo" or effective == "sudo":
            bump(2, "privileged sudo invocation")

        systemctl_readonly = False
        if binary == "systemctl":
            sub = args[0] if args else ""
            if sub in READ_ONLY_SYSTEMCTL_SUBCOMMANDS or sub.startswith("--"):
                bump(0, "read-only systemctl query")
                systemctl_readonly = True
            else:
                bump(2, "system service mutation requires approval")

        known = (
            TIER0_BINARIES
            | TIER1_BINARIES
            | TIER2_BINARIES
            | HARD_BLOCKED_BINARIES
            | SHELL_INTERPRETERS
            | DECODERS_AND_DOWNLOADERS
            | EXEC_WRAPPERS
        )
        if binary not in known and effective not in known:
            decision.unknown_binaries.append(binary)
            bump(3, f"unknown binary fails closed: {binary}")
            decision.blocked = True
            continue

        if binary in HARD_BLOCKED_BINARIES or effective in HARD_BLOCKED_BINARIES:
            continue
        if systemctl_readonly:
            continue
        if binary in TIER2_BINARIES or effective in TIER2_BINARIES:
            bump(2, f"privileged/system binary: {effective}")
        elif binary in TIER1_BINARIES or effective in TIER1_BINARIES:
            bump(1, f"scoped mutation binary: {effective}")
        elif binary in DECODERS_AND_DOWNLOADERS:
            bump(1, "decoder/downloader (scoped)")
        else:
            bump(0, f"read-only binary: {effective}")

        # Protected paths can also appear as explicit arguments (e.g.
        # `cp payload /boot/x`, `dd of=/etc/shadow`).
        for word in [_text(c) for c in node.children]:
            if _path_is_protected(word) and decision.tier >= 1:
                bump(3, f"mutation targets protected path: {word.strip()}")
                decision.blocked = True

    if decision.tier >= 1:
        decision.requires_approval = True
    if decision.blocked:
        decision.tier = 3
        decision.requires_approval = True
    return decision


def classify_all(
    commands: list[str],
    *,
    cwd: str | None = None,
    home: str | None = None,
) -> PolicyDecision:
    """Aggregate classification over an ordered command list (max tier wins)."""
    aggregate = PolicyDecision(tier=0)
    for command in commands:
        result = classify(command, cwd=cwd, home=home)
        aggregate.tier = max(aggregate.tier, result.tier)
        aggregate.blocked = aggregate.blocked or result.blocked
        aggregate.requires_approval = aggregate.requires_approval or result.requires_approval
        aggregate.reasons.extend(result.reasons)
        aggregate.mutating_paths.extend(result.mutating_paths)
        aggregate.unknown_binaries.extend(result.unknown_binaries)
    aggregate.reasons = list(dict.fromkeys(aggregate.reasons))
    return aggregate


__all__ = [
    "TIER0_BINARIES",
    "TIER1_BINARIES",
    "TIER2_BINARIES",
    "HARD_BLOCKED_BINARIES",
    "ESCALATION_PATTERNS",
    "PolicyDecision",
    "classify",
    "classify_all",
    "find_escalations",
]
