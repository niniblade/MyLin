"""Stage dataset, GGUF weights and model card for Hugging Face upload."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage HF release artifacts")
    parser.add_argument("--out", type=Path, default=ROOT / "hf_release")
    parser.add_argument(
        "--gguf-dir", type=Path, default=ROOT / "outputs" / "gguf_gguf"
    )
    args = parser.parse_args()

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "base_model": "Qwen/Qwen3-4B-Instruct-2507",
        "training": "Unsloth NF4 QLoRA SFT + TRL GRPO on 5,099 Docker-verified trajectories",
        "files": {},
    }

    for name in ("train.jsonl", "val.jsonl", "test.jsonl"):
        source = ROOT / "dataset" / "data" / name
        if source.exists():
            target = out / name
            shutil.copy2(source, target)
            manifest["files"][name] = {"sha256": sha256(target), "size": target.stat().st_size}

    for gguf in sorted(args.gguf_dir.glob("*.gguf")):
        quant = "Q4_K_M" if "Q4_K_M" in gguf.name else ("Q6_K" if "Q6_K" in gguf.name else None)
        name = f"MyLin.{quant}.gguf" if quant else gguf.name
        target = out / name
        if not target.exists() or target.stat().st_size != gguf.stat().st_size:
            shutil.copy2(gguf, target)
        manifest["files"][name] = {
            "sha256": sha256(target),
            "size": target.stat().st_size,
            "source": gguf.name,
        }

    card = out / "README.md"
    source_card = Path(__file__).parent / "HF_README.md"
    if source_card.exists():
        card.write_text(source_card.read_text())
    else:  # minimal fallback card
        card.write_text("# MyLin\n\nSee the project README for details.\n")
    manifest["files"]["README.md"] = {"sha256": sha256(card)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"staged {len(manifest['files'])} files in {out}")


if __name__ == "__main__":
    main()
