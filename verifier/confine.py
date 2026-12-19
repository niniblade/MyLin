"""Kernel-confined process execution: Landlock LSM + seccomp-bpf + no_new_privs.

Applied in a ``preexec_fn`` so the policy is inherited by the exec'd command.
If the running kernel lacks Landlock (or ctypes syscall numbers are unknown),
execution proceeds with an explicit warning rather than silently claiming
confinement.
"""

from __future__ import annotations

import ctypes
import multiprocessing
import os
import platform
import signal
import subprocess
from dataclasses import dataclass, field
from typing import Sequence

PR_GET_SECCOMP = 21
PR_SET_NO_NEW_PRIVS = 38
PR_SET_SECCOMP = 22
SECCOMP_MODE_FILTER = 2

# Bits written to a child-shared status word by apply_confinement.
STATUS_LANDLOCK_APPLIED = 1 << 0
STATUS_LANDLOCK_FAILED = 1 << 1
STATUS_SECCOMP_APPLIED = 1 << 2
STATUS_SECCOMP_FAILED = 1 << 3

# Landlock access bits from <linux/landlock.h>.
FS_EXECUTE = 1 << 0
FS_WRITE_FILE = 1 << 1
FS_READ_FILE = 1 << 2
FS_READ_DIR = 1 << 3
FS_REMOVE_DIR = 1 << 4
FS_REMOVE_FILE = 1 << 5
FS_MAKE_CHAR = 1 << 6
FS_MAKE_DIR = 1 << 7
FS_MAKE_REG = 1 << 8
FS_MAKE_SOCK = 1 << 9
FS_MAKE_FIFO = 1 << 10
FS_MAKE_BLOCK = 1 << 11
FS_MAKE_SYM = 1 << 12
FS_REFER = 1 << 13
FS_TRUNCATE = 1 << 14
FS_IOCTL_DEV = 1 << 15
FS_RESOLVE_UNIX = 1 << 16

ALL_FS_ACCESS = (1 << 17) - 1
READ_ONLY_ACCESS = FS_EXECUTE | FS_READ_FILE | FS_READ_DIR | FS_REFER
WRITE_ACCESS = (
    FS_WRITE_FILE | FS_REMOVE_DIR | FS_REMOVE_FILE | FS_MAKE_CHAR
    | FS_MAKE_DIR | FS_MAKE_REG | FS_MAKE_SOCK | FS_MAKE_FIFO
    | FS_MAKE_BLOCK | FS_MAKE_SYM | FS_TRUNCATE
)


def supported_access_bits(abi: int | None) -> int:
    """Mask access bits to those understood by the running kernel's ABI."""
    if abi is None:
        return 0
    bits = (1 << 13) - 1  # ABI 1: everything except REFER/TRUNCATE/IOCTL/RESOLVE
    if abi >= 2:
        bits |= FS_REFER
    if abi >= 3:
        bits |= FS_TRUNCATE
    if abi >= 4:
        bits |= FS_IOCTL_DEV
    if abi >= 5:
        bits |= FS_RESOLVE_UNIX
    return bits & ALL_FS_ACCESS

LANDLOCK_CREATE_RULESET_VERSION = 1 << 0

_SYSCALL_NUMBERS: dict[str, dict[str, int]] = {
    "x86_64": {
        "landlock_create_ruleset": 444,
        "landlock_add_rule": 445,
        "landlock_restrict_self": 446,
    },
    "aarch64": {
        "landlock_create_ruleset": 444,
        "landlock_add_rule": 445,
        "landlock_restrict_self": 446,
    },
}

# Syscalls blocked by the minimal seccomp filter. These are never needed by
# read-only diagnostics or scoped file edits, and are high-value escape paths.
_SECCOMP_BLOCK_X86_64: frozenset[int] = frozenset(
    {40, 60, 101, 105, 106, 163, 166, 167, 169, 174, 175, 176, 298, 311, 321, 323}
)

# BPF opcodes.
BPF_LD_W_ABS = 0x20
BPF_JMP_JEQ_K = 0x15
BPF_RET_K = 0x06
SECCOMP_RET_KILL_PROC = 0x80000000 | signal.SIGSYS
SECCOMP_RET_ALLOW = 0x7FFF0000


class LandlockRulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class LandlockPathBeneathAttr(ctypes.Structure):
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


class SockFilter(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint16),
        ("jt", ctypes.c_uint8),
        ("jf", ctypes.c_uint8),
        ("k", ctypes.c_uint32),
    ]


class SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_uint16), ("filter", ctypes.POINTER(SockFilter))]


def _syscall_numbers() -> dict[str, int] | None:
    return _SYSCALL_NUMBERS.get(platform.machine())


def _raw_syscall(number: int, *args: int) -> int:
    """Invoke a syscall with 64-bit-safe argument passing.

    ctypes defaults Python ints to 32-bit ``c_int`` when ``argtypes`` is not
    set, which silently truncates pointer arguments (EFAULT). Every argument
    is therefore passed as ``c_long`` and the six-argument syscall ABI is
    padded explicitly.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    libc.syscall.argtypes = [ctypes.c_long] * 7
    padded = list(args) + [0] * (6 - len(args))
    result = libc.syscall(ctypes.c_long(number), *[ctypes.c_long(a) for a in padded[:6]])
    if result == -1:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return int(result)


def landlock_version() -> int | None:
    """Return the kernel Landlock ABI version, or None if unsupported."""
    numbers = _syscall_numbers()
    if numbers is None:
        return None
    try:
        return _raw_syscall(numbers["landlock_create_ruleset"], 0, 0, LANDLOCK_CREATE_RULESET_VERSION)
    except OSError:
        return None


def landlock_available() -> bool:
    version = landlock_version()
    return version is not None and version >= 1


def seccomp_available() -> bool:
    """Check seccomp support without changing the caller's process state.

    PR_GET_SECCOMP is read-only; using PR_SET_NO_NEW_PRIVS here would
    permanently set no_new_privs on the agent process itself.
    """
    if platform.machine() != "x86_64":
        return False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl.restype = ctypes.c_int
        libc.prctl.argtypes = [ctypes.c_int] * 5
        return libc.prctl(PR_GET_SECCOMP, 0, 0, 0, 0) >= 0
    except Exception:
        return False


def build_seccomp_filter(blocked: frozenset[int] = _SECCOMP_BLOCK_X86_64) -> SockFprog:
    """Build a minimal BPF filter that kills calls to dangerous syscalls."""
    instructions: list[SockFilter] = [SockFilter(BPF_LD_W_ABS, 0, 0, 0)]  # load nr
    for nr in sorted(blocked):
        instructions.append(SockFilter(BPF_JMP_JEQ_K, 0, 1, nr))
        instructions.append(SockFilter(BPF_RET_K, 0, 0, SECCOMP_RET_KILL_PROC))
    instructions.append(SockFilter(BPF_RET_K, 0, 0, SECCOMP_RET_ALLOW))
    array = (SockFilter * len(instructions))(*instructions)
    return SockFprog(len(instructions), array)


def apply_confinement(
    writable_paths: Sequence[str] = (),
    *,
    use_seccomp: bool = True,
    status=None,
) -> tuple[bool, bool]:
    """Apply no_new_privs + Landlock + seccomp in the child process.

    ``status`` is an optional ``multiprocessing.Value('i')`` shared with the
    parent. Failures are reported explicitly there instead of being silently
    swallowed. Returns ``(landlock_applied, seccomp_applied)``.
    """

    def mark(bit: int) -> None:
        if status is not None:
            with status.get_lock():
                status.value |= bit

    # no_new_privs is a hard prerequisite for both Landlock and seccomp.
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)
    except Exception:
        pass

    landlock_applied = False
    numbers = _syscall_numbers()
    if numbers:
        ruleset_fd: int | None = None
        try:
            handled = supported_access_bits(landlock_version())
            attr = LandlockRulesetAttr(handled)
            ruleset_fd = _raw_syscall(
                numbers["landlock_create_ruleset"],
                ctypes.addressof(attr),
                ctypes.sizeof(attr),
                0,
            )
            root_access = READ_ONLY_ACCESS & handled
            if "/" in writable_paths:
                root_access |= WRITE_ACCESS & handled
            rules: list[tuple[int, int]] = [(root_access, "/")]
            # Read-only systemd queries (systemctl status/is-active/--failed)
            # resolve the system bus Unix socket, which Landlock gates with
            # LANDLOCK_ACCESS_FS_RESOLVE_UNIX (ABI 5+) in addition to reads.
            for special in ("/run/dbus", "/run/systemd"):
                if os.path.isdir(special):
                    rules.append(((READ_ONLY_ACCESS | FS_RESOLVE_UNIX) & handled, special))
            for path in dict.fromkeys(writable_paths):
                if not path or path == "/":
                    continue
                rules.append(((READ_ONLY_ACCESS | WRITE_ACCESS) & handled, os.path.abspath(path)))
            for allowed_access, path in rules:
                fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
                try:
                    rule = LandlockPathBeneathAttr(allowed_access, fd)
                    _raw_syscall(
                        numbers["landlock_add_rule"],
                        ruleset_fd,
                        1,  # LANDLOCK_RULE_PATH_BENEATH
                        ctypes.addressof(rule),
                        0,
                    )
                finally:
                    os.close(fd)
            _raw_syscall(numbers["landlock_restrict_self"], ruleset_fd, 0)
            landlock_applied = True
            mark(STATUS_LANDLOCK_APPLIED)
        except OSError as exc:
            mark(STATUS_LANDLOCK_FAILED)
            if os.environ.get("ORCHESTRATOR_DEBUG_CONFINEMENT"):
                print(f"landlock setup failed: {exc}")
        finally:
            if ruleset_fd is not None:
                try:
                    os.close(ruleset_fd)
                except OSError:
                    pass

    seccomp_applied = False
    if use_seccomp and platform.machine() == "x86_64":
        try:
            program = build_seccomp_filter()
            libc = ctypes.CDLL(None, use_errno=True)
            if libc.prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.byref(program), 0, 0) != 0:
                err = ctypes.get_errno()
                raise OSError(err, os.strerror(err))
            seccomp_applied = True
            mark(STATUS_SECCOMP_APPLIED)
        except Exception as exc:
            mark(STATUS_SECCOMP_FAILED)
            if os.environ.get("ORCHESTRATOR_DEBUG_CONFINEMENT"):
                print(f"seccomp setup failed: {exc}")

    return landlock_applied, seccomp_applied


@dataclass
class ConfinementInfo:
    landlock_available: bool
    seccomp_available: bool
    writable_paths: tuple[str, ...]
    landlock_enforced: bool = False
    seccomp_enforced: bool = False
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "landlock_available": self.landlock_available,
            "seccomp_available": self.seccomp_available,
            "landlock_enforced": self.landlock_enforced,
            "seccomp_enforced": self.seccomp_enforced,
            "writable_paths": list(self.writable_paths),
            "warnings": self.warnings,
        }


def run_confined(
    command: str,
    *,
    cwd: str | None = None,
    writable_paths: Sequence[str] = (),
    timeout: int = 30,
    env: dict[str, str] | None = None,
    use_seccomp: bool = True,
) -> tuple[subprocess.CompletedProcess[str], ConfinementInfo]:
    """Execute ``command`` under kernel confinement, returning process + info."""
    info = ConfinementInfo(
        landlock_available=landlock_available(),
        seccomp_available=seccomp_available(),
        writable_paths=tuple(writable_paths),
    )
    if not info.landlock_available:
        info.warnings.append("Landlock unavailable on this kernel (graceful fallback)")
    if not info.seccomp_available:
        info.warnings.append("seccomp unavailable (graceful fallback)")

    status = multiprocessing.Value("i", 0)

    def preexec() -> None:
        apply_confinement(
            writable_paths,
            use_seccomp=use_seccomp and info.seccomp_available,
            status=status,
        )

    try:
        proc = subprocess.run(
            ["bash", "-c", command],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            preexec_fn=preexec,
        )
    except subprocess.TimeoutExpired as exc:
        proc = subprocess.CompletedProcess(
            args=["bash", "-c", command],
            returncode=124,
            stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
            stderr=(exc.stderr or "") if isinstance(exc.stderr, str) else "timeout expired",
        )
        info.warnings.append(f"command timed out after {timeout}s")

    flags = status.value
    info.landlock_enforced = bool(flags & STATUS_LANDLOCK_APPLIED)
    info.seccomp_enforced = bool(flags & STATUS_SECCOMP_APPLIED)
    if info.landlock_available and not info.landlock_enforced:
        info.warnings.append("Landlock setup failed in child; ran without FS confinement")
    if info.seccomp_available and use_seccomp and not info.seccomp_enforced:
        info.warnings.append("seccomp setup failed in child; ran without syscall filter")
    return proc, info


__all__ = [
    "apply_confinement",
    "run_confined",
    "landlock_available",
    "seccomp_available",
    "build_seccomp_filter",
    "ConfinementInfo",
]
