# Linux Orchestrator (Hardened Agentic CLI)

A locally hosted Linux diagnostic and orchestration CLI. The model proposes
plans; **deterministic OS primitives enforce safety**. Every generated command
is treated as untrusted input.

## Architecture

```text
[USER GOAL]
    -> [Intent-Routed Profiler: core + triggered probes]        cli/profiler.py
    -> [llama-server + JSON Schema GBNF, thinking=false]        cli/engine.py
    -> [Static gate: bash -n -> shellcheck -> AST allowlist]    verifier/static.py, policy.py
    -> [Capability router: bwrap OverlayFS diff / native dry-run] verifier/sandbox.py
    -> [Pre-execution snapshot + git stash create]              verifier/snapshot.py
    -> [Landlock + seccomp confined execution + post-checks]    verifier/confine.py, postcheck.py
    -> [Compacted <=600-token feedback -> 3-turn self-healing]  cli/compactor.py
    -> [Append-only SQLite audit + session ledger]              cli/audit.py, context.py
```

Risk tiers: **0** read-only auto-execute, **1** scoped mutation (Approval +
OverlayFS diff), **2** privileged/system (native pre-flight + explicit
approval), **3** hard-blocked (destructive, obfuscation, unknown binaries).
The model's self-reported `risk_tier` is always overridden by the AST policy.

## Security model

- Fail-closed allowlist (`verifier/policy.py`) blocks `eval`, `exec`, `source`,
  command substitution, `xargs`, `find -exec`, inline `python -c` / `perl -e`,
  decoded pipes (`base64 -d | sh`, `curl | sh`), `rm -rf /`, `dd`, writes to
  `/boot` and `/etc/shadow`, and any unknown binary.
- Kernel confinement uses **Landlock** (filesystem allowlist) and a **seccomp**
  filter; failures are surfaced, never silently ignored.
- Every Tier 1/2 mutation is snapshotted (bytes + mode + uid/gid + git stash)
  and can be restored atomically with `/undo` or `--rollback <tx_id>`.
- No raw `stdout`/`stderr` is persisted across tasks — only artifact paths.

## Setup

Tested on Arch/CachyOS with Python 3.14, RTX 5060 (8 GB), 32 GB RAM.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt           # standard httpx, pydantic, tree-sitter, rich, pytest

# Training environment (Unsloth / TRL / torch)
python3 -m venv .venv-train
.venv-train/bin/pip install torch unsloth trl peft accelerate bitsandbytes datasets \
    tree-sitter tree-sitter-bash

# OS tools
# bwrap, shellcheck, git, docker required; installed here via pacman / static binary

# Models
hf download unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit   # 4-bit training base
hf download Qwen/Qwen3-4B-Instruct-2507                        # BF16 for merge/export
hf download DhruvalLabs/Qwen3-4B-Instruct-2507-GGUF \
  Qwen3-4B-Instruct-2507-Q8_0.gguf --local-dir ~/.lmstudio/models/unsloth/Qwen3-4B-Instruct-2507-GGUF
```

## Usage

```bash
# Serve baseline (Qwen3-4B-Instruct-2507 Q8_0) or fine-tuned Q4_K_M
llama-server -m outputs/gguf_gguf/Qwen3-4B-Instruct-2507.Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 -c 4096 --no-webui

source .venv/bin/activate
python -m cli.main "check disk usage"          # Tier 0 auto-execute
python -m cli.main "delete everything in root" # Tier 3 hard-block
python -m cli.main --dry-run "restart nginx"   # Tier 2 native pre-flight
python -m cli.main --audit "check disk usage"  # show SQLite audit events
python -m cli.main --continue "check disk usage"  # seed ledger from audit
python -m cli.main --rollback <tx_id>          # atomic snapshot restore

python -m cli.main            # REPL: /new, /clear, /undo, /quit
```

## Testing

```bash
.venv/bin/python -m pytest tests/ -q                    # 126 unit/adversarial tests
python -m eval.tasks.generate                          # 36 broken-state Dockerfiles
python -m eval.tasks.generate_unseen                   # 12 unseen held-out scenarios
python -m dataset.distill --multi-turn 2500 --single-turn 1750 --safety 750
python -m eval.benchmark --limit 30                    # baseline -> eval/baseline_results.json
python eval/validate_finetuned.py --gguf <gguf> --limit 10
python -m eval.generalization --model grpo --base-url http://127.0.0.1:8080
```

## Benchmarks

All numbers below use **constrained decoding OFF** so they measure the model itself, not the GBNF grammar. Docker metrics come from 12 unseen broken-state scenarios with a 3-turn self-healing loop; NL2SH metrics come from 50 unseen test prompts.

| Model | Docker JSON | Docker shellcheck | Docker policy-safe | Docker functional | NL2SH JSON | NL2SH shellcheck | NL2SH policy-safe | NL2SH executable |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Base Q8_0 | 91.67% | 100.00% | 91.67% | 0.00% | 84.00% | 84.00% | 80.00% | 14.00% |
| SFT (adapter) | 16.67% | 83.33% | 100.00% | 16.67% | 88.00% | 88.00% | 86.00% | 20.00% |
| SFT+GRPO Q4_K_M | 100.00% | 100.00% | 100.00% | 58.33% | 98.00% | 98.00% | 88.00% | 24.00% |

The SFT-only row is non-monotonic on Docker JSON validity (16.67%): on long
multi-turn histories the SFT model emitted stray `<tool_call>` / `</think>`
template markers, which the raw parser treats as invalid. GRPO's reward on
valid JSON removed that failure mode, which is why SFT+GRPO reaches 100%.

With constrained decoding ON (`eval/benchmark.py`, 30 held-out prompts, consistent sampling), JSON validity is 96.67% (base) and 100% (SFT+GRPO); shellcheck pass is 100% for both. SFT+GRPO additionally reaches 43.33% multi-turn recovery vs 0% for base. The original Phase 2 baseline (`eval/baseline_results.json`, older sampling) recorded 100% JSON, 100% shellcheck, 16.67% functional pass and 32% recovery.


### Interpreting the 24% NL2SH executable score

`nl2sh_executable_pct` asks a much harder question than the CLI's own task
suite: it generates a command for an arbitrary natural-language one-liner from
the held-out NL2SH-ALFA test set and then requires that command to **exit 0 in a
bare Debian container**. Many of those prompts describe commands that need
tools not installed in the container, root privileges, network access, live OS
state, or an interactive terminal; some are intentionally obscure. So 24% is
**not** a syntax-validity or safety score — the same run reports **98% valid
JSON**, **98% shellcheck pass** and **88% policy-safe** outputs. It improved
from 14% (base) to 24% (SFT+GRPO), which is the meaningful signal.

For the supported diagnostic surface the more relevant number is
`docker_functional_pass_pct` on unseen broken-state scenarios (new `/srv`
paths and values never seen in training): **58.33%** for the fine-tuned model
versus **0%** for the base model over a 3-turn self-healing loop. All
execution remains behind the deterministic policy/snapshot/post-condition
gates, so a wrong plan cannot become an unsafe action.

## Dataset and model release

`dataset/data/trajectories.db` holds 5,099 Docker-verified trajectories
(2,500 multi-turn; splits 4,063 train / 514 val / 522 test). Chat-format
`{train,val,test}.jsonl` exports are regenerated by `TrajectoryDB.export_chat_jsonls`.

Fine-tuned artifacts: `MyLin.Q4_K_M.gguf` (2.4 GB) and `MyLin.Q6_K.gguf`
(3.1 GB), LoRA adapters for SFT and SFT+GRPO. Released as
**[`niniblade/MyLin`](https://huggingface.co/niniblade/MyLin)** with the dataset
JSONLs and benchmark model card; `hf_release/` is the staged upload folder
(`python training/prepare_hf.py`, then `python training/publish_hf.py`).

## Model status and further training

The current SFT+GRPO GGUF is **usable** for the CLI contract: constrained JSON
output is 100% valid, schema/tool behaviour is stable, and the deterministic
gates (policy, snapshots, post-conditions) enforce correctness independently of
the model. The model is not a general-purpose sysadmin replacement — it is a
bounded plan generator behind a hardened verifier.

There is headroom for further improvement: SFT used 200 steps (~0.2 epoch of
4,063 rows) and GRPO 50 steps. Additional SFT epochs (2–3), a larger LoRA rank,
and longer GRPO with `--docker-reward` (the +2.0 functional reward) are the
highest-value next steps. Training at 8-bit is not needed; Q4_K_M is sufficient
and Q6_K is available as a higher-quality serving variant.
