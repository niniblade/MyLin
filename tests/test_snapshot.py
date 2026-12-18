"""Atomic file/permission rollback and git stash unit tests."""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

from verifier import snapshot


def test_snapshot_restores_content_and_mode(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ORCHESTRATOR_STATE_DIR", str(tmp_path / "state"))
    target = tmp_path / "file.txt"
    target.write_text("original\n")
    target.chmod(0o640)

    snap = snapshot.create_snapshot([str(target)], goal="edit file")
    assert snap.entries[0].sha256
    assert snap.entries[0].mode == 0o640

    target.write_text("changed\n")
    target.chmod(0o600)
    errors = snap.restore()

    assert errors == []
    assert target.read_text() == "original\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o640


def test_snapshot_records_missing_file_and_restore_removes_it(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ORCHESTRATOR_STATE_DIR", str(tmp_path / "state"))
    target = tmp_path / "new.txt"
    snap = snapshot.create_snapshot([str(target)])
    assert snap.entries[0].existed is False

    target.write_text("created by mutation\n")
    assert snap.restore() == []
    assert not target.exists()


def test_snapshot_restores_symlink(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ORCHESTRATOR_STATE_DIR", str(tmp_path / "state"))
    link = tmp_path / "link"
    link.symlink_to("a.txt")
    snap = snapshot.create_snapshot([str(link)])
    assert snap.entries[0].is_symlink

    link.unlink()
    link.symlink_to("b.txt")
    snap.restore()
    assert os.readlink(link) == "a.txt"


def test_manifest_roundtrip_and_listing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ORCHESTRATOR_STATE_DIR", str(tmp_path / "state"))
    target = tmp_path / "file.txt"
    target.write_text("data")
    snap = snapshot.create_snapshot([str(target)], goal="roundtrip")

    assert snap.tx_id in snapshot.list_snapshots()
    loaded = snapshot.load_snapshot(snap.tx_id)
    assert loaded.goal == "roundtrip"
    assert loaded.entries[0].path == str(target.resolve())
    assert loaded.entries[0].sha256 == snap.entries[0].sha256


def test_git_stash_create_recorded(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ORCHESTRATOR_STATE_DIR", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@t.io"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
    tracked = repo / "tracked.txt"
    tracked.write_text("committed\n")
    subprocess.run(["git", "-C", str(repo), "add", "tracked.txt"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "init"], check=True)
    tracked.write_text("modified\n")

    snap = snapshot.create_snapshot([str(tracked)])
    assert snap.git_stashes
    assert all(len(item["hash"]) == 40 for item in snap.git_stashes)
