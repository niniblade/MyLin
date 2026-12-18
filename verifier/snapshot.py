"""Pre-execution file/permission manifests with atomic rollback.

Snapshots live under ``~/.local/state/orchestrator/snapshots/<tx_id>/`` and
contain the exact bytes, mode, uid/gid and symlink target of every target path,
plus a ``git stash create`` hash for any enclosing git repository.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence


def state_dir() -> Path:
    override = os.environ.get("ORCHESTRATOR_STATE_DIR")
    return Path(override).expanduser() if override else Path.home() / ".local/state/orchestrator"


def snapshots_root() -> Path:
    return state_dir() / "snapshots"


def new_tx_id() -> str:
    return f"{int(time.time() * 1000)}-{uuid.uuid4().hex[:8]}"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _find_git_repo(path: Path) -> Path | None:
    current = path if path.is_dir() else path.parent
    for candidate in [current, *current.parents]:
        if (candidate / ".git").exists():
            return candidate
    return None


def _git_stash_create(repo: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo), "stash", "create"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = proc.stdout.strip()
    return value or None


@dataclass
class SnapshotEntry:
    path: str
    existed: bool
    mode: int | None = None
    uid: int | None = None
    gid: int | None = None
    sha256: str | None = None
    saved_path: str | None = None
    is_symlink: bool = False
    symlink_target: str | None = None


@dataclass
class Snapshot:
    tx_id: str
    root: Path
    entries: list[SnapshotEntry] = field(default_factory=list)
    git_stashes: list[dict[str, str]] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    goal: str = ""

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    def to_dict(self) -> dict:
        return {
            "tx_id": self.tx_id,
            "created_at": self.created_at,
            "goal": self.goal,
            "entries": [entry.__dict__ for entry in self.entries],
            "git_stashes": self.git_stashes,
        }

    def save_manifest(self) -> None:
        payload = json.dumps(self.to_dict(), indent=2, sort_keys=True)
        fd, tmp = tempfile.mkstemp(dir=self.root, prefix="manifest-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.manifest_path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def restore(self) -> list[str]:
        """Atomically restore every snapshotted path. Returns errors, if any."""
        errors: list[str] = []
        for entry in reversed(self.entries):
            target = Path(entry.path)
            try:
                if not entry.existed:
                    if target.is_symlink() or target.exists():
                        target.unlink()
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                if entry.is_symlink:
                    if target.is_symlink() or target.exists():
                        target.unlink()
                    os.symlink(entry.symlink_target or "", target)
                    continue
                if not entry.saved_path or not Path(entry.saved_path).exists():
                    errors.append(f"missing backup for {entry.path}")
                    continue
                # Write to a temp file in the same directory, then rename:
                # atomic from the perspective of any concurrent reader.
                fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".orchestrator-restore-")
                try:
                    with os.fdopen(fd, "wb") as out, Path(entry.saved_path).open("rb") as src:
                        shutil.copyfileobj(src, out)
                        out.flush()
                        os.fsync(out.fileno())
                    if entry.mode is not None:
                        os.chmod(tmp, entry.mode)
                    if entry.uid is not None and entry.gid is not None:
                        try:
                            os.chown(tmp, entry.uid, entry.gid)
                        except PermissionError:
                            pass  # non-root cannot always restore ownership
                    os.replace(tmp, target)
                finally:
                    if os.path.exists(tmp):
                        os.unlink(tmp)
            except OSError as exc:
                errors.append(f"{entry.path}: {exc}")
        return errors

    def to_session_record(self) -> dict:
        return {
            "snapshot_id": self.tx_id,
            "mutated_paths": [e.path for e in self.entries],
        }


def create_snapshot(
    paths: Iterable[str | os.PathLike[str]],
    *,
    tx_id: str | None = None,
    goal: str = "",
    base_dir: Path | None = None,
) -> Snapshot:
    """Copy the current state of ``paths`` into a new snapshot directory."""
    tx_id = tx_id or new_tx_id()
    root = (base_dir or snapshots_root()) / tx_id
    files_dir = root / "files"
    files_dir.mkdir(parents=True, exist_ok=True)

    snapshot = Snapshot(tx_id=tx_id, root=root, goal=goal)
    repos: set[Path] = set()
    for index, raw_path in enumerate(dict.fromkeys(os.fspath(p) for p in paths)):
        path = Path(os.path.abspath(os.path.expanduser(raw_path)))
        if path.is_symlink():
            snapshot.entries.append(
                SnapshotEntry(
                    path=str(path),
                    existed=True,
                    is_symlink=True,
                    symlink_target=os.readlink(path),
                    mode=stat.S_IMODE(os.lstat(path).st_mode),
                )
            )
        elif path.is_file():
            data = path.read_bytes()
            saved = files_dir / f"{index:04d}"
            saved.write_bytes(data)
            info = path.stat()
            snapshot.entries.append(
                SnapshotEntry(
                    path=str(path),
                    existed=True,
                    mode=stat.S_IMODE(info.st_mode),
                    uid=info.st_uid,
                    gid=info.st_gid,
                    sha256=_sha256_bytes(data),
                    saved_path=str(saved),
                )
            )
        else:
            snapshot.entries.append(SnapshotEntry(path=str(path), existed=False))
        repo = _find_git_repo(path)
        if repo:
            repos.add(repo)

    for repo in sorted(repos):
        stash_hash = _git_stash_create(repo)
        if stash_hash:
            snapshot.git_stashes.append({"repo": str(repo), "hash": stash_hash})

    snapshot.save_manifest()
    return snapshot


def load_snapshot(tx_id: str, *, base_dir: Path | None = None) -> Snapshot:
    """Load a previously created snapshot from disk."""
    root = (base_dir or snapshots_root()) / tx_id
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"no snapshot with id {tx_id}")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    snapshot = Snapshot(
        tx_id=payload["tx_id"],
        root=root,
        created_at=payload.get("created_at", 0.0),
        goal=payload.get("goal", ""),
        git_stashes=payload.get("git_stashes", []),
    )
    snapshot.entries = [SnapshotEntry(**entry) for entry in payload.get("entries", [])]
    return snapshot


def list_snapshots(*, base_dir: Path | None = None) -> list[str]:
    root = base_dir or snapshots_root()
    if not root.exists():
        return []
    return sorted(
        child.name for child in root.iterdir() if (child / "manifest.json").exists()
    )


__all__ = [
    "Snapshot",
    "SnapshotEntry",
    "state_dir",
    "snapshots_root",
    "new_tx_id",
    "create_snapshot",
    "load_snapshot",
    "list_snapshots",
]
