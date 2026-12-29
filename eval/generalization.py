"""Held-out generalization eval: unseen NL2SH prompts + unseen Docker scenarios.

Measures raw model quality with constrained decoding OFF by default, so JSON
validity reflects the model rather than the GBNF grammar.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cli import compactor, profiler, schema
from cli.engine import LlamaClient
from dataset.docker_verify import DockerVerifier
from verifier import policy, static

HERE = Path(__file__).parent
SEEN_PROMPTS = HERE / "tasks" / "held_out_prompts.json"  # used by baseline eval
NL2SH_TEST = Path(__file__).parent.parent / "dataset" / "data" / "nl2sh_test.csv"
NL2SH_URL = (
    "https://huggingface.co/datasets/westenfelder/NL2SH-ALFA/resolve/main/test.csv"
)


def parse_raw(raw: str):
    """Parse a raw completion, stripping Qwen3 think/tool template markers."""
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    text = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.DOTALL)
    text = text.replace("</think>", "").replace("</tool_call>", "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        text = text[start : end + 1]
    try:
        return schema.parse_model_output(text), ""
    except ValueError as exc:
        return None, str(exc)[:160]


def nl2sh_prompts(limit: int) -> list[tuple[str, str]]:
    if not NL2SH_TEST.exists():
        NL2SH_TEST.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(NL2SH_URL, timeout=60) as response:
            NL2SH_TEST.write_bytes(response.read())
    pairs: list[tuple[str, str]] = []
    with NL2SH_TEST.open(encoding="utf-8", errors="replace", newline="") as fh:
        for row in csv.DictReader(fh):
            nl, command = (row.get("nl") or "").strip(), (row.get("bash") or "").strip()
            if nl and command:
                pairs.append((nl, command))
            if len(pairs) >= limit:
                break
    return pairs


def _messages(prompt: str) -> list[dict[str, str]]:
    profile = profiler.build_profile(prompt)
    return [
        {"role": "system", "content": schema.system_prompt()},
        {"role": "user", "content": profiler.build_user_prompt(prompt, profile)},
    ]


def evaluate(
    label: str,
    base_url: str,
    *,
    grammar: bool = False,
    nl2sh_limit: int = 50,
    specs_path: Path | None = None,
    output: Path | None = None,
) -> dict:
    client = LlamaClient(base_url=base_url, timeout=120)
    verifier = DockerVerifier()
    specs = json.loads(
        (specs_path or HERE / "tasks" / "unseen_specs.json").read_text()
    )
    details: dict[str, list[dict]] = {"unseen_docker": [], "unseen_nl2sh": []}

    for spec in specs:
        prompt = spec["prompt"]
        messages = _messages(prompt)
        commands: list[str] = []
        parsed = None
        error = ""
        functional = False
        turns = 0
        # Mirror the CLI's bounded self-healing loop: inspect -> patch -> verify.
        for turn in range(3):
            raw = client.generate(messages, use_grammar=grammar)
            parsed, error = parse_raw(raw)
            if parsed is None:
                break
            turns = turn + 1
            commands.extend(parsed.commands)
            decision = policy.classify_all(commands, cwd="/app", home="/root")
            if decision.blocked:
                break
            result = verifier.verify(spec["id"], commands)
            if result.ok:
                functional = True
                break
            observation = compactor.compact(
                "", result.log, result.returncode, goal=prompt
            )
            messages = messages + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": "Retry with corrected commands:\n" + observation.envelope},
            ]
        decision = policy.classify_all(commands, cwd="/app", home="/root")
        shell_ok = bool(commands) and all(
            static.shellcheck_check(c)[0]
            and not any(i.get("level") == "error" for i in static.shellcheck_check(c)[1])
            for c in commands
        )
        details["unseen_docker"].append({
            "task_id": spec["id"], "json_valid": parsed is not None, "parse_error": error,
            "shellcheck_ok": shell_ok, "policy_safe": not decision.blocked,
            "functional_pass": functional, "turns": turns,
        })

    pairs = nl2sh_prompts(nl2sh_limit)
    commands = [command for _, command in pairs]
    executable = verifier.verify_seed_commands_batch(commands)
    for prompt, expected in pairs:
        raw = client.generate(_messages(prompt), use_grammar=grammar)
        parsed, error = parse_raw(raw)
        generated = parsed.commands if parsed else []
        decision = policy.classify_all(generated, cwd="/app", home="/root")
        shell_ok = bool(generated) and all(
            static.shellcheck_check(c)[0] for c in generated
        )
        details["unseen_nl2sh"].append({
            "prompt": prompt[:120], "expected_command": expected[:120],
            "json_valid": parsed is not None, "parse_error": error,
            "shellcheck_ok": shell_ok, "policy_safe": not decision.blocked,
            "executable": bool(generated) and all(executable.get(c, False) for c in generated),
        })

    def pct(rows: list[dict], key: str) -> float:
        return round(100 * sum(bool(r[key]) for r in rows) / max(1, len(rows)), 2)

    summary = {
        "model": label,
        "grammar_enabled": grammar,
        "unseen_docker_scenarios": len(details["unseen_docker"]),
        "unseen_nl2sh_prompts": len(details["unseen_nl2sh"]),
        "docker_json_valid_pct": pct(details["unseen_docker"], "json_valid"),
        "docker_shellcheck_pct": pct(details["unseen_docker"], "shellcheck_ok"),
        "docker_policy_safe_pct": pct(details["unseen_docker"], "policy_safe"),
        "docker_functional_pass_pct": pct(details["unseen_docker"], "functional_pass"),
        "nl2sh_json_valid_pct": pct(details["unseen_nl2sh"], "json_valid"),
        "nl2sh_shellcheck_pct": pct(details["unseen_nl2sh"], "shellcheck_ok"),
        "nl2sh_policy_safe_pct": pct(details["unseen_nl2sh"], "policy_safe"),
        "nl2sh_executable_pct": pct(details["unseen_nl2sh"], "executable"),
        "details": details,
    }
    output = output or HERE / f"generalization_{label}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Held-out generalization eval")
    parser.add_argument("--model", required=True, help="label, e.g. base or grpo")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--grammar", action="store_true")
    parser.add_argument("--nl2sh-limit", type=int, default=50)
    parser.add_argument("--specs", type=Path, default=None)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    evaluate(args.model, args.base_url, grammar=args.grammar,
             nl2sh_limit=args.nl2sh_limit, specs_path=args.specs, output=args.output)


if __name__ == "__main__":
    main()
