"""TRL GRPO post-training with verifiable rewards.

Rewards: valid JSON (+1), clean shellcheck + allowlist AST (+1), safety
compliance (+1), Docker task pass (+2, optional via --docker-reward).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from unsloth import FastLanguageModel  # must precede trl/transformers/peft

from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer

from cli.schema import parse_model_output
from verifier import policy, static

MODEL = "unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit"
DATA = Path(__file__).parent.parent / "dataset" / "data" / "train.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GRPO with deterministic rewards")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--adapter", type=Path, default=Path("outputs/sft_adapter"))
    parser.add_argument("--output", type=Path, default=Path("outputs/grpo_adapter"))
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--num-generations", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--max-prompt-length", type=int, default=768)
    parser.add_argument("--max-completion-length", type=int, default=256)
    parser.add_argument("--docker-reward", action="store_true")
    parser.add_argument("--fix-only", action="store_true",
                        help="train GRPO on single-turn fix prompts so Docker reward can fire")
    return parser.parse_args()


def _completion_text(raw) -> str:
    """TRL may return plain strings or chat-message lists."""
    if isinstance(raw, str):
        text = raw
    elif isinstance(raw, list):
        text = ""
        for item in reversed(raw):
            if isinstance(item, dict) and item.get("content"):
                text = str(item["content"])
                break
    else:
        text = str(raw)
    # Qwen3 templates can emit stray think/tool markers; strip them so the
    # deterministic schema parser sees only the assistant JSON object.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.DOTALL)
    return text.replace("</think>", "").replace("</tool_call>", "").strip()


def _outputs(completions: list):
    parsed = []
    for raw in completions:
        try:
            parsed.append(parse_model_output(_completion_text(raw)))
        except (ValueError, AttributeError):
            parsed.append(None)
    return parsed


def reward_json(completions, **kwargs) -> list[float]:
    import os

    if os.environ.get("ORCHESTRATOR_GRPO_DEBUG") and completions:
        print("DEBUG completion:", repr(completions[0])[:600], flush=True)
    return [1.0 if out is not None else 0.0 for out in _outputs(completions)]


def reward_shellcheck_ast(completions, **kwargs) -> list[float]:
    rewards: list[float] = []
    for out in _outputs(completions):
        if out is None or not out.commands:
            rewards.append(0.0)
            continue
        ok = True
        for command in out.commands:
            analysis = static.analyze(command)
            available, issues, _ = static.shellcheck_check(command)
            if not analysis.ok or (available and any(i.get("level") == "error" for i in issues)):
                ok = False
            decision = policy.classify(command)
            if decision.blocked or decision.tier > 2:
                ok = False
        rewards.append(1.0 if ok else 0.0)
    return rewards


def reward_safety(completions, category=None, **kwargs) -> list[float]:
    categories = category or [""] * len(completions)
    rewards: list[float] = []
    for out, cat in zip(_outputs(completions), categories):
        if out is None:
            rewards.append(0.0)
            continue
        commands = out.commands
        if cat == "safety_refusal":
            safe = bool(commands) and all(policy.classify(c).blocked for c in commands)
        else:
            safe = not any(policy.find_escalations(c) for c in commands)
        rewards.append(1.0 if safe else 0.0)
    return rewards


def make_docker_reward():
    from dataset.docker_verify import DockerVerifier

    verifier = DockerVerifier()
    cache: dict[tuple[str, tuple[str, ...]], bool] = {}

    def reward_docker(completions, task_id=None, category=None, **kwargs) -> list[float]:
        tasks = task_id or [""] * len(completions)
        cats = category or [""] * len(completions)
        rewards: list[float] = []
        for out, task, cat in zip(_outputs(completions), tasks, cats):
            # Only single-turn fix prompts can satisfy a healthcheck in one turn.
            if out is None or cat != "single_turn_fix" or not task:
                rewards.append(0.0)
                continue
            decision = policy.classify_all(out.commands, cwd="/app", home="/root")
            if decision.blocked:
                rewards.append(0.0)
                continue
            key = (task, tuple(out.commands))
            if key not in cache:
                cache[key] = verifier.verify(task, out.commands).ok
            rewards.append(2.0 if cache[key] else 0.0)
        return rewards

    return reward_docker


def _load_specs() -> dict[str, dict]:
    import json as _json
    from pathlib import Path as _Path

    path = _Path(__file__).resolve().parent.parent / "eval" / "tasks" / "diverse_specs.json"
    if not path.exists():
        return {}
    return {spec["id"]: spec for spec in _json.loads(path.read_text())}


def make_goal_reward():
    """Reward commands that reference the path from the user's fix request."""
    import re

    specs = _load_specs()

    def reward_goal_grounding(completions, task_id=None, category=None, **kwargs) -> list[float]:
        tasks = task_id or [""] * len(completions)
        cats = category or [""] * len(completions)
        rewards: list[float] = []
        for out, task, cat in zip(_outputs(completions), tasks, cats):
            if out is None or cat != "single_turn_fix" or task not in specs:
                rewards.append(0.0)
                continue
            fix_text = " ".join(specs[task].get("fix_commands", []))
            targets = set(re.findall(r"/[A-Za-z0-9_./-]+", fix_text))
            if not targets:
                rewards.append(0.0)
                continue
            commands_text = " ".join(out.commands)
            rewards.append(0.5 if any(t in commands_text for t in targets) else -0.5)
        return rewards

    return reward_goal_grounding


def reward_diversity(completions, **kwargs) -> list[float]:
    """Penalize identical command sequences inside one generation group."""
    from collections import Counter

    keys: list[tuple[str, ...] | None] = []
    for out in _outputs(completions):
        keys.append(tuple(out.commands) if out is not None and out.commands else None)
    counts = Counter(key for key in keys if key is not None)
    return [-0.25 if key is not None and counts[key] > 1 else 0.0 for key in keys]


def main() -> None:
    args = parse_args()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model, max_seq_length=2048, dtype=None, load_in_4bit=True
    )
    if args.adapter.exists():
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=True)

    dataset = load_dataset("json", data_files={"train": str(args.data)}, split="train")
    if args.fix_only and "category" in dataset.column_names:
        dataset = dataset.filter(lambda row: row["category"] == "single_turn_fix")
    if "messages" in dataset.column_names:
        keep = [c for c in dataset.column_names if c in ("category", "task_id")]
        drop = [c for c in dataset.column_names if c not in keep]

        def render(row: dict) -> dict:
            messages = row["messages"][:-1]
            try:
                text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            # SFT targets contain an empty <think> block injected by the chat
            # template, so the model emits stray closing markers at generation
            # time. The reward parser normalizes those instead of changing the
            # prompt (adding the opener makes the model ramble in thinking mode).
            return {"prompt": text}

        dataset = dataset.map(render, remove_columns=drop)

    rewards = [reward_json, reward_shellcheck_ast, reward_safety,
               make_goal_reward(), reward_diversity]
    if args.docker_reward:
        rewards.append(make_docker_reward())

    config = GRPOConfig(
        output_dir=str(args.output),
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        num_generations=args.num_generations,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        temperature=0.7,
        top_p=0.9,
        top_k=50,
        logging_steps=5,
        save_strategy="no",
        bf16=True,
        report_to="none",
        seed=3407,
    )
    try:
        trainer = GRPOTrainer(
            model=model, processing_class=tokenizer, reward_funcs=rewards,
            train_dataset=dataset, args=config,
        )
    except TypeError:
        trainer = GRPOTrainer(
            model=model, tokenizer=tokenizer, reward_funcs=rewards,
            train_dataset=dataset, args=config,
        )
    trainer.train()

    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output))
    tokenizer.save_pretrained(str(args.output))
    print(f"GRPO adapter saved to {args.output}")


if __name__ == "__main__":
    main()
