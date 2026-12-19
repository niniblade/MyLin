"""Generate the Base / SFT / SFT+GRPO comparison table in README.md."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent
README = HERE.parent / "README.md"


def load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def row(table: list[list[str]], label: str, values: list[str]) -> None:
    table.append([label] + values)


def main() -> None:
    models = [
        ("Base Q8_0", HERE / "generalization_base.json"),
        ("SFT (adapter)", HERE / "generalization_sft.json"),
        ("SFT+GRPO Q4_K_M", HERE / "generalization_grpo.json"),
    ]
    table: list[list[str]] = [
        ["Model", "Docker JSON", "Docker shellcheck", "Docker policy-safe",
         "Docker functional", "NL2SH JSON", "NL2SH shellcheck", "NL2SH policy-safe",
         "NL2SH executable"],
        ["---"] * 9,
    ]
    for label, path in models:
        data = load(path)
        if not data:
            continue
        row(table, label, [
            f"{data.get('docker_json_valid_pct', 0):.2f}%",
            f"{data.get('docker_shellcheck_pct', 0):.2f}%",
            f"{data.get('docker_policy_safe_pct', 0):.2f}%",
            f"{data.get('docker_functional_pass_pct', 0):.2f}%",
            f"{data.get('nl2sh_json_valid_pct', 0):.2f}%",
            f"{data.get('nl2sh_shellcheck_pct', 0):.2f}%",
            f"{data.get('nl2sh_policy_safe_pct', 0):.2f}%",
            f"{data.get('nl2sh_executable_pct', 0):.2f}%",
        ])
    markdown = (
        "All numbers below use **constrained decoding OFF** so they measure the model "
        "itself, not the GBNF grammar. Docker metrics come from 12 unseen broken-state "
        "scenarios with a 3-turn self-healing loop; NL2SH metrics come from 50 unseen "
        "test prompts.\n\n"
        + "\n".join("| " + " | ".join(r) + " |" for r in table)
        + "\n\nWith constrained decoding ON (`eval/benchmark.py`, 30 held-out prompts, "
        "consistent sampling), JSON validity is 96.67% (base) and 100% (SFT+GRPO); "
        "shellcheck pass is 100% for both. SFT+GRPO additionally reaches 43.33% "
        "multi-turn recovery vs 0% for base. The original Phase 2 baseline "
        "(`eval/baseline_results.json`, older sampling) recorded 100% JSON, 100% "
        "shellcheck, 16.67% functional pass and 32% recovery.\n"
    )
    text = README.read_text()
    if "<!-- BENCHMARK_TABLE -->" not in text:
        raise SystemExit("README benchmark placeholder missing")
    README.write_text(text.replace("<!-- BENCHMARK_TABLE -->", markdown))
    print(markdown)


if __name__ == "__main__":
    main()
