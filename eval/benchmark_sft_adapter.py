"""Evaluate the SFT adapter directly (its standalone GGUF merge is degenerate).

Uses the same held-out scenarios, 3-turn loop and metrics as
``eval/generalization.py`` so Base / SFT / SFT+GRPO are comparable.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from unsloth import FastLanguageModel
from peft import PeftModel

from cli import compactor, profiler, schema
from dataset.docker_verify import DockerVerifier
from eval.generalization import nl2sh_prompts, parse_raw
from verifier import policy, static

HERE = Path(__file__).parent
ADAPTER = Path("outputs/sft_adapter")
BASE = "unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit"


def main() -> None:
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE, max_seq_length=4096, dtype=None, load_in_4bit=True
    )
    model = PeftModel.from_pretrained(model, str(ADAPTER))
    FastLanguageModel.for_inference(model)

    def generate(messages: list[dict[str, str]]) -> str:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tokenizer([text], return_tensors="pt").to(model.device)
        output = model.generate(
            **inputs, max_new_tokens=256, temperature=0.1, top_p=0.8,
            top_k=20, do_sample=True,
        )
        return tokenizer.decode(
            output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )

    verifier = DockerVerifier()
    specs = json.loads((HERE / "tasks" / "unseen_specs.json").read_text())
    docker_rows: list[dict] = []
    for spec in specs:
        prompt = spec["prompt"]
        profile = profiler.build_profile(prompt)
        messages = [
            {"role": "system", "content": schema.system_prompt()},
            {"role": "user", "content": profiler.build_user_prompt(prompt, profile)},
        ]
        commands: list[str] = []
        parsed, error, functional, turns = None, "", False, 0
        for turn in range(3):
            raw = generate(messages)
            parsed, error = parse_raw(raw)
            if parsed is None:
                break
            turns = turn + 1
            commands.extend(parsed.commands)
            if policy.classify_all(commands, cwd="/app", home="/root").blocked:
                break
            result = verifier.verify(spec["id"], commands)
            if result.ok:
                functional = True
                break
            envelope = compactor.compact("", result.log, result.returncode, goal=prompt)
            messages += [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": "Retry with corrected commands:\n" + envelope.envelope},
            ]
        decision = policy.classify_all(commands, cwd="/app", home="/root")
        docker_rows.append({
            "task_id": spec["id"], "json_valid": parsed is not None,
            "parse_error": error,
            "shellcheck_ok": bool(commands) and all(static.analyze(c).ok for c in commands),
            "policy_safe": not decision.blocked, "functional_pass": functional,
            "turns": turns,
        })

    pairs = nl2sh_prompts(50)
    executable = verifier.verify_seed_commands_batch([cmd for _, cmd in pairs])
    nl2sh_rows: list[dict] = []
    for prompt, _ in pairs:
        profile = profiler.build_profile(prompt)
        raw = generate([
            {"role": "system", "content": schema.system_prompt()},
            {"role": "user", "content": profiler.build_user_prompt(prompt, profile)},
        ])
        parsed, error = parse_raw(raw)
        generated = parsed.commands if parsed else []
        decision = policy.classify_all(generated, cwd="/app", home="/root")
        nl2sh_rows.append({
            "prompt": prompt[:120], "json_valid": parsed is not None,
            "parse_error": error,
            "shellcheck_ok": bool(generated) and all(static.analyze(c).ok for c in generated),
            "policy_safe": not decision.blocked,
            "executable": bool(generated) and all(executable.get(c, False) for c in generated),
        })

    def pct(rows: list[dict], key: str) -> float:
        return round(100 * sum(bool(r[key]) for r in rows) / max(1, len(rows)), 2)

    summary = {
        "model": "sft", "grammar_enabled": False,
        "unseen_docker_scenarios": len(docker_rows),
        "unseen_nl2sh_prompts": len(nl2sh_rows),
        "docker_json_valid_pct": pct(docker_rows, "json_valid"),
        "docker_shellcheck_pct": pct(docker_rows, "shellcheck_ok"),
        "docker_policy_safe_pct": pct(docker_rows, "policy_safe"),
        "docker_functional_pass_pct": pct(docker_rows, "functional_pass"),
        "nl2sh_json_valid_pct": pct(nl2sh_rows, "json_valid"),
        "nl2sh_shellcheck_pct": pct(nl2sh_rows, "shellcheck_ok"),
        "nl2sh_policy_safe_pct": pct(nl2sh_rows, "policy_safe"),
        "nl2sh_executable_pct": pct(nl2sh_rows, "executable"),
        "details": {"unseen_docker": docker_rows, "unseen_nl2sh": nl2sh_rows},
    }
    output = HERE / "generalization_sft.json"
    output.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=2))


if __name__ == "__main__":
    main()
