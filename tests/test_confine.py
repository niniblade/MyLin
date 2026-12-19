"""Kernel-confinement enforcement tests (no silent fallback)."""

from __future__ import annotations

import os
import signal
from pathlib import Path

import pytest

from verifier import confine


pytestmark = pytest.mark.skipif(
    not confine.landlock_available() or not confine.seccomp_available(),
    reason="kernel lacks Landlock or seccomp",
)


def test_landlock_blocks_write_outside_workspace(tmp_path: Path) -> None:
    work = tmp_path / "workspace"
    work.mkdir()
    outside = tmp_path / "outside.txt"
    command = (
        f"echo inside > {work}/inside.txt && echo 'inside write OK'; "
        f"( echo x > {outside} ) 2>&1; echo write_rc=$?"
    )
    proc, info = confine.run_confined(command, cwd=str(work), writable_paths=(str(work),), timeout=15)

    assert "inside write OK" in proc.stdout
    assert "write_rc=1" in proc.stdout
    assert "Permission denied" in proc.stdout
    assert not outside.exists()
    assert info.landlock_enforced
    assert info.seccomp_enforced
    assert not info.warnings, info.warnings


def test_seccomp_kills_blocked_syscall(tmp_path: Path) -> None:
    script = tmp_path / "syscall_probe.py"
    script.write_text(
        "import ctypes\n"
        "ctypes.CDLL(None, use_errno=True).syscall(40, 0, 0, 0, 0, 0, 0)\n"  # mount
        "print('BAD: syscall was allowed')\n"
    )
    proc, info = confine.run_confined(
        f"python3 {script}", cwd=str(tmp_path), writable_paths=(str(tmp_path),), timeout=15
    )
    assert proc.returncode == -signal.SIGSYS
    assert "BAD" not in proc.stdout
    assert info.seccomp_enforced


@pytest.mark.skipif(
    not Path("/run/dbus/system_bus_socket").exists(),
    reason="no system bus socket on this host",
)
def test_readonly_systemctl_query_can_resolve_system_bus() -> None:
    proc, info = confine.run_confined(
        "systemctl --failed --no-legend", cwd="/tmp", writable_paths=("/tmp",), timeout=15
    )
    combined = proc.stdout + proc.stderr
    assert "Operation not permitted" not in combined
    assert info.landlock_enforced


def test_supported_access_bits_tracks_abi() -> None:
    assert confine.supported_access_bits(None) == 0
    assert confine.supported_access_bits(1) == (1 << 13) - 1
    assert confine.supported_access_bits(11) == confine.ALL_FS_ACCESS
