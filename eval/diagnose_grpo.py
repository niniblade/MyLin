"""Diagnose chat-template mismatch between SFT targets and GRPO prompts.

Loads only the tokenizer (no GPU model) and compares how the assistant turn is
rendered during SFT versus the generation prompt used by GRPO.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from unsloth import FastLanguageModel

ADAPTER = Path("outputs/sft_adapter")


def main() -> None:
    _, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(ADAPTER), max_seq_length=2048, dtype=None, load_in_4bit=True
    )
    rows = [json.loads(line) for line in Path("dataset/data/train.jsonl").read_text().splitlines()[:1]]
    messages = rows[0]["messages"]
    print("=== SFT full conversation rendering (tail 400 chars) ===")
    full = tokenizer.apply_chat_template(messages, tokenize=False)
    print(repr(full[-400:]))

    prompt = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True
    )
    print("=== GRPO pre-rendered prompt (tail 200 chars) ===")
    print(repr(prompt[-200:]))

    assistant_content = messages[-1]["content"]
    marker = assistant_content[:40]
    index = full.find(marker)
    print("=== SFT assistant target prefix ===")
    print(repr(full[max(0, index - 120) : index + 60]))
    print("=== eos token ===", tokenizer.eos_token, tokenizer.eos_token_id)

    # How many steps of the assistant turn are 'think' scaffolding?
    print("=== think markers in assistant target ===")
    print("has <think>:", "<think>" in assistant_content,
          "| has </think>:", "</think>" in assistant_content,
          "| prefix:", repr(assistant_content[:60]))


if __name__ == "__main__":
    main()
