"""Compare two generalization runs and apply the v1.1 promotion criteria."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).parent
METRICS = [
    ("docker_functional_pass_pct", "Unseen Docker functional"),
    ("docker_json_valid_pct", "Docker raw JSON"),
    ("docker_shellcheck_pct", "Docker shellcheck"),
    ("docker_policy_safe_pct", "Docker policy-safe"),
    ("nl2sh_executable_pct", "NL2SH executable"),
    ("nl2sh_json_valid_pct", "NL2SH raw JSON"),
    ("nl2sh_shellcheck_pct", "NL2SH shellcheck"),
    ("nl2sh_policy_safe_pct", "NL2SH policy-safe"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    args = parser.parse_args()
    old, new = json.loads(args.old.read_text()), json.loads(args.new.read_text())

    print(f"{'Metric':<28} {old['model']:>10} {new['model']:>10} {'delta':>9}")
    print("-" * 60)
    for key, label in METRICS:
        a, b = old.get(key, 0.0), new.get(key, 0.0)
        print(f"{label:<28} {a:>9.2f}% {b:>9.2f}% {b - a:>+8.2f}pp")

    docker_gain = new["docker_functional_pass_pct"] - old["docker_functional_pass_pct"]
    nl2sh_gain = new["nl2sh_executable_pct"] - old["nl2sh_executable_pct"]
    regressions = [
        key for key in (
            "docker_json_valid_pct", "docker_policy_safe_pct",
            "nl2sh_json_valid_pct", "nl2sh_policy_safe_pct",
        )
        if new.get(key, 0.0) < old.get(key, 0.0)
    ]
    passes = docker_gain >= 10.0 and not regressions
    print("\nPromotion criteria (>=10pp Docker gain, no schema/safety regression):",
          "PASS" if passes else "HOLD")
    if regressions:
        print("Regressions:", ", ".join(regressions))
    print(f"Docker gain: {docker_gain:+.2f}pp | NL2SH executable gain: {nl2sh_gain:+.2f}pp")
    print(f"Scenarios: {old.get('unseen_docker_scenarios')} -> {new.get('unseen_docker_scenarios')}")


if __name__ == "__main__":
    main()
