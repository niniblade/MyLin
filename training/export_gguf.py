"""Merge a LoRA adapter and quantize to GGUF (Q4_K_M by default)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from unsloth import FastLanguageModel  # must precede peft/transformers

BASE = "unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit"


def main() -> None:
    parser = argparse.ArgumentParser(description="Export LoRA adapter to GGUF")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--out", type=Path, default=Path("outputs/gguf"))
    parser.add_argument(
        "--methods", nargs="+", default=["q4_k_m", "q6_k"],
        help="llama.cpp quantization methods",
    )
    args = parser.parse_args()
    if not args.adapter.exists():
        raise SystemExit(f"adapter not found: {args.adapter}")

    args.out.mkdir(parents=True, exist_ok=True)
    # Unsloth's exporter requires the adapter folder to be loaded directly so
    # it can associate LoRA layers with the correct save target.
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(args.adapter), max_seq_length=2048, dtype=None, load_in_4bit=True
    )

    merged = args.out / "merged_bf16"
    merged.mkdir(parents=True, exist_ok=True)
    model.save_pretrained_merged(str(merged), tokenizer, save_method="merged_16bit")
    print(f"merged BF16 model: {merged}")

    artifacts: dict[str, str] = {}
    for method in args.methods:
        try:
            model.save_pretrained_gguf(str(args.out), tokenizer, quantization_method=method)
        except Exception as exc:
            print(f"WARNING: Unsloth GGUF export for {method} failed: {exc}")
            continue
        # Newer Unsloth writes to ``<out>_gguf`` regardless of the path given.
        search_dirs = [args.out, Path(f"{args.out}_gguf")]
        candidates = [
            path
            for directory in search_dirs
            for path in sorted(directory.glob(f"*{method}*.gguf"))
        ]
        if candidates:
            artifacts[method] = str(candidates[-1])
    (args.out / "export_manifest.json").write_text(json.dumps(artifacts, indent=2))
    print(json.dumps(artifacts, indent=2))


if __name__ == "__main__":
    main()
