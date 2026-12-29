"""Unsloth 4-bit NF4 QLoRA SFT with assistant-only loss masking.

Uses the Phase 2 chat-format JSONL exported from the verified trajectory DB.
Terminal observations (tool envelopes) are masked out of the loss; only the
assistant's v2.1 JSON turns contribute gradients.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from unsloth import FastLanguageModel  # must precede trl/transformers/peft

from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

MODEL = "unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit"
DATA = Path(__file__).parent.parent / "dataset" / "data" / "train.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SFT the verified trajectory set")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--init-adapter", type=Path, default=None,
                        help="continue training an existing LoRA adapter")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=Path("outputs/sft_adapter"))
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--r", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data.exists():
        raise SystemExit(f"missing training data: {args.data} (run dataset.distill first)")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )
    if args.init_adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(args.init_adapter), is_trainable=True)
    else:
        model = FastLanguageModel.get_peft_model(
            model,
            r=args.r,
            lora_alpha=args.alpha,
            lora_dropout=args.dropout,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=3407,
            use_rslora=False,
        )

    dataset = load_dataset("json", data_files={"train": str(args.data)}, split="train")
    config_kwargs = dict(
        output_dir=str(args.output),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        save_strategy="no",
        bf16=True,
        optim="adamw_torch",
        report_to="none",
        max_length=args.max_seq_length,
        dataset_num_proc=1,
        seed=3407,
    )
    try:
        config = SFTConfig(**config_kwargs, assistant_only_loss=True)
    except TypeError:  # older TRL: fall back without the built-in masking flag
        print("WARNING: this TRL version lacks assistant_only_loss; "
              "tool envelopes will not be masked by the trainer")
        config = SFTConfig(**config_kwargs)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=config,
    )
    trainer.train()

    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output))
    tokenizer.save_pretrained(str(args.output))
    (args.output / "train_args.json").write_text(
        json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2)
    )
    print(f"SFT adapter saved to {args.output}")


if __name__ == "__main__":
    main()
