---
license: apache-2.0
base_model:
- Qwen/Qwen3-4B-Instruct-2507
library_name: gguf
tags:
- qwen3
- gguf
- linux
- orchestration
- agentic
- sft
- grpo
- function-calling
- safety
- llama.cpp
datasets:
- westenfelder/NL2SH-ALFA
pipeline_tag: text-generation
---

# MyLin — Hardened Linux Orchestrator 4B

MyLin is a fine-tuned **Qwen3-4B-Instruct-2507** model that emits strict v2.1 JSON
plans for a deterministic Linux diagnostic/orchestration CLI. It was trained on
**5,099 Docker-verified trajectories** (2,500 multi-turn) with Unsloth NF4 QLoRA
SFT (assistant-only loss) followed by TRL GRPO with verifiable rewards.

The model is a *plan generator*, not an autonomous root agent. In the accompanying
CLI every command passes an allowlist-first AST policy, capability-routed
pre-flight checks, OS snapshots, Landlock/seccomp confinement and deterministic
post-conditions before execution.

## Files

| File | Quant | Size | Use |
|---|---|---|---|
| `MyLin.Q4_K_M.gguf` | Q4_K_M | 2.4 GB | Recommended; fits 8 GB VRAM |
| `MyLin.Q6_K.gguf` | Q6_K | 3.1 GB | Higher quality serving variant |
| `train.jsonl` / `val.jsonl` / `test.jsonl` | chat-format | 9.1 / 1.2 / 1.2 MB | 5,099 verified trajectories, 80/10/10 split |

## Benchmarks

All results below are from **held-out** data. "Raw" means constrained JSON
decoding (GBNF) was **OFF**, so the numbers measure the model rather than the
decoder. Docker scenarios are 12 unseen broken-state containers (new `/srv`
paths and values never used in training) with a 3-turn self-healing loop; NL2SH
uses 50 unseen natural-language→bash test prompts.

| Model | Docker JSON | Docker shellcheck | Docker policy-safe | Docker functional | NL2SH JSON | NL2SH shellcheck | NL2SH policy-safe | NL2SH executable |
|---|---|---|---|---|---|---|---|---|
| Base Qwen3-4B-Instruct-2507 (Q8_0) | 91.67% | 100% | 91.67% | 0% | 84% | 84% | 80% | 14% |
| SFT only (adapter) | 16.67% | 83.33% | 100% | 16.67% | 88% | 88% | 86% | 20% |
| **MyLin (SFT+GRPO, Q4_K_M)** | **100%** | **100%** | **100%** | **58.33%** | **98%** | **98%** | **88%** | **24%** |

With constrained decoding **ON** (`eval/benchmark.py`, 30 held-out prompts,
consistent sampling): JSON validity **96.67% → 100%**, shellcheck **100%**,
multi-turn recovery **0% → 43.33%**. The SFT-only row is non-monotonic on Docker
JSON validity because the SFT model emitted stray `<tool_call>` / `</think>`
template markers on long histories; GRPO's valid-JSON reward eliminated that
failure mode.

### About the 24% NL2SH executable score

`NL2SH executable` requires a generated command to exit 0 in a bare Debian
container for an arbitrary held-out one-liner. Many such prompts need tools not
installed in the container, root privileges, network access, live OS state or a
TTY — so this is deliberately a hard proxy, not a syntax or safety score. The
same runs report **98% valid JSON**, **98% shellcheck pass** and **88%
policy-safe** commands. The meaningful signal is the improvement from **14% →
24%**, and — on the CLI's supported task surface — **0% → 58.33%** functional
recovery on unseen broken-state Docker scenarios.

## Usage

```bash
llama-server -m MyLin.Q4_K_M.gguf --host 127.0.0.1 --port 8080 \
  -ngl 20 -c 4096 --no-webui
```

Always disable thinking and use the constrained schema:

```json
{
  "diagnosis": "Brief root-cause analysis or next step (max 300 chars)",
  "commands": ["ordered bash commands, max 5"],
  "risk_tier": 1,
  "secondary_check": null
}
```

```python
payload = {
    "model": "mylin",
    "messages": [{"role": "system", "content": system_prompt},
                 {"role": "user", "content": goal}],
    "temperature": 0.1,
    "top_p": 0.8,
    "top_k": 20,
    "min_p": 0.0,
    "chat_template_kwargs": {"enable_thinking": false},
    "response_format": response_format,  # strict JSON Schema from cli/schema.py
}
```

Qwen3-4B-Instruct-2507 is tuned for `top_p=0.8`, `top_k=20`, `min_p=0.0`;
llama.cpp otherwise defaults `min_p=0.1`, which skews sampling.

## Training

- Base: `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0)
- SFT: Unsloth NF4 QLoRA, `r=16`, all attention+MLP projections,
  `assistant_only_loss=True`, 200 steps, terminal observations masked.
- GRPO: TRL GRPOTrainer, 50 steps, rewards `+1` valid schema JSON, `+1`
  shellcheck+allowlist AST, `+1` safety compliance, `+2` Docker task pass.
- Data: NL2SH-ALFA, tldr-pages, sanitized shell history and 36 broken-state
  Docker scenarios; every retained row passed a real container health check.

## Limitations

MyLin is trained for bounded Linux diagnosis on allowlisted commands. It is not
a general-purpose sysadmin replacement and should always be used behind the
project's deterministic verifier, sandbox and snapshot machinery. Do not
execute its commands directly without those gates.

## License

Apache-2.0 (following the base model). Dataset seeds follow their upstream
licenses. See GitHub `niniblade/MyLin` for full source and architecture.
