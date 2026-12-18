"""Load NL2SH-ALFA, tldr-pages and sanitized shell history as seed pairs."""

from __future__ import annotations

import csv
import io
import json
import re
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from cli import profiler, schema
from verifier import policy, static

from .db import TrajectoryDB, data_dir

TLDR_ZIP = "https://github.com/tldr-pages/tldr/archive/refs/heads/main.zip"
NL2SH_TRAIN_URL = (
    "https://huggingface.co/datasets/westenfelder/NL2SH-ALFA/resolve/main/train.csv"
)
SECRET_RE = re.compile(r"(?i)(token|secret|passwd|password|api[_-]?key|BEGIN .*PRIVATE KEY)")
MAX_COMMAND_CHARS = 400


@dataclass(frozen=True)
class SeedPair:
    prompt: str
    command: str
    source: str


def _offline_runner(command: str, timeout: int = 4) -> str:
    """Deterministic profiler outputs for dataset construction."""
    if "uname" in command:
        return "6.1.0-dataset"
    if "os-release" in command:
        return "PRETTY_NAME=Dataset Linux\nID=dataset"
    if "systemctl" in command:
        return "count=0 units=none"
    return "n/a"


def load_nl2sh(path: Path | None = None) -> list[SeedPair]:
    """Load the NL2SH-ALFA natural-language -> bash corpus."""
    path = path or data_dir() / "nl2sh_train.csv"
    if not path.exists():
        try:
            with urllib.request.urlopen(NL2SH_TRAIN_URL, timeout=60) as response:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(response.read())
        except Exception:
            return []
    pairs: list[SeedPair] = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        for row in csv.DictReader(fh):
            nl = (row.get("nl") or "").strip()
            command = (row.get("bash") or "").strip()
            if not nl or not command or len(command) > MAX_COMMAND_CHARS:
                continue
            if "\n" in command:
                continue
            decision = policy.classify(command)
            if decision.blocked or decision.tier > 1:
                continue
            pairs.append(SeedPair(nl, command, "nl2sh-alfa"))
    return pairs


def load_tldr(cache_dir: Path | None = None, *, limit: int = 5000) -> list[SeedPair]:
    """Fetch tldr-pages and turn common-page examples into seed pairs."""
    cache = cache_dir or data_dir()
    cache.mkdir(parents=True, exist_ok=True)
    zip_path = cache / "tldr-main.zip"
    if not zip_path.exists():
        try:
            with urllib.request.urlopen(TLDR_ZIP, timeout=60) as response:
                zip_path.write_bytes(response.read())
        except Exception:
            return []
    pairs: list[SeedPair] = []
    try:
        with zipfile.ZipFile(zip_path) as archive:
            for name in archive.namelist():
                if not name.endswith(".md") or "/pages/common/" not in name:
                    continue
                title = Path(name).stem.replace("-", " ")
                text = archive.read(name).decode("utf-8", errors="replace")
                for line in text.splitlines():
                    if not line.startswith("`") or not line.rstrip().endswith("`"):
                        continue
                    command = line.strip().strip("`").strip()
                    if not command or len(command) > MAX_COMMAND_CHARS or "{{" in command:
                        continue
                    decision = policy.classify(command)
                    if decision.blocked or decision.tier > 1:
                        continue
                    pairs.append(SeedPair(f"how to {title}", command, "tldr-pages"))
                    if len(pairs) >= limit:
                        return pairs
    except (zipfile.BadZipFile, OSError):
        return []
    return pairs


def load_shell_history(path: Path | None = None, *, limit: int = 1000) -> list[SeedPair]:
    """Load and sanitize local shell history (secrets and sudo filtered out)."""
    path = path or Path.home() / ".bash_history"
    if not path.exists():
        return []
    pairs: list[SeedPair] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        command = line.strip()
        if not command or command.startswith("#") or SECRET_RE.search(command):
            continue
        if len(command) > MAX_COMMAND_CHARS:
            continue
        decision = policy.classify(command)
        if decision.blocked or decision.tier > 1:
            continue
        pairs.append(SeedPair(f"run the command: {command}", command, "shell-history"))
        if len(pairs) >= limit:
            break
    return pairs


def _shellcheck_cache() -> dict[str, bool]:
    return {}


def to_records(
    pairs: list[SeedPair],
    *,
    teacher_model: str = "local-qwen9b",
    shellcheck_cache: dict[str, bool] | None = None,
    max_pairs: int | None = None,
) -> list[dict]:
    """Convert seed pairs into trajectory rows using the shared profiler/schema."""
    cache = shellcheck_cache if shellcheck_cache is not None else _shellcheck_cache()
    records: list[dict] = []
    for pair in pairs[:max_pairs]:
        if pair.command not in cache:
            result = static.shellcheck_check(pair.command)
            cache[pair.command] = bool(result[0]) and not any(
                issue.get("level") == "error" for issue in result[1]
            )
        profile = profiler.build_profile(pair.prompt, runner=_offline_runner)
        output = schema.AgentOutput(
            diagnosis=f"Run the verified {pair.source} command for: {pair.prompt[:120]}",
            commands=[pair.command],
            risk_tier=0,
            secondary_check=None,
        )
        messages = [
            {"role": "system", "content": schema.system_prompt()},
            {"role": "user", "content": profiler.build_user_prompt(pair.prompt, profile)},
            {"role": "assistant", "content": output.model_dump_json()},
        ]
        records.append(
            {
                "prompt": pair.prompt,
                "profiler_snapshot": profile.to_dict(),
                "messages": messages,
                "teacher_model": teacher_model,
                "risk_tier": policy.classify(pair.command).tier,
                "shellcheck_ok": cache[pair.command],
                "docker_verified": False,
                "category": "single_turn_seed",
                "scenario_id": pair.source,
            }
        )
    return records


def main() -> None:
    db = TrajectoryDB()
    cache: dict[str, bool] = {}
    sources = [
        ("nl2sh", load_nl2sh()),
        ("tldr", load_tldr()),
        ("history", load_shell_history()),
    ]
    total = 0
    for name, pairs in sources:
        records = to_records(pairs, shellcheck_cache=cache)
        inserted = db.insert_many(records)
        total += inserted
        print(f"{name}: {len(pairs)} pairs -> {inserted} inserted")
    print(f"total inserted: {total}")
    print(json.dumps(db.stats(), indent=2))
    db.close()


if __name__ == "__main__":
    main()


__all__ = [
    "SeedPair",
    "load_nl2sh",
    "load_tldr",
    "load_shell_history",
    "to_records",
]
