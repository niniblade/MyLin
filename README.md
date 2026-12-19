# Linux Orchestrator (`MyLin`)

> **A locally hosted, hardened Linux diagnostic and orchestration CLI.**  
> The fine-tuned 4B model proposes structured plans; **deterministic OS primitives enforce safety**. Every generated command is treated as untrusted input.

[![Model & Dataset on Hugging Face](https://img.shields.io/badge/Hugging%20Face-niniblade%2FMyLin-yellow)](https://huggingface.co/niniblade/MyLin)
![Tests](https://img.shields.io/badge/tests-126%20passing-brightgreen)
![Quantization](https://img.shields.io/badge/GGUF-Q4__K__M%20(2.4%20GB)-blue)

### Highlights
- **0% → 58.33%** functional pass rate on unseen multi-turn broken-state Docker scenarios (3-turn self-healing loop, **raw model output with GBNF OFF**) vs. the `Q8_0` base model.
- **84% → 98%** unconstrained JSON schema validity and **14% → 24%** executability on held-out `NL2SH-ALFA` prompts.
- **Fail-closed security plane:** `bash -n` → `shellcheck` → `tree-sitter-bash` AST allowlist, `bubblewrap` OverlayFS dry-run diffs, Landlock + `seccomp` confinement, and atomic `/undo` snapshots.
- **Trained & served locally on 8 GB VRAM:** 4-bit QLoRA SFT + GRPO on `Qwen3-4B-Instruct-2507` over 5,099 Docker-verified trajectories (`dataset/data/trajectories.db`).

---

## Architecture

```text
[USER GOAL]
    -> [Intent-Routed Profiler: core + triggered probes]          cli/profiler.py
    -> [llama-server + JSON Schema GBNF, thinking=false]          cli/engine.py
    -> [Static Gate: bash -n -> shellcheck -> AST allowlist]      verifier/static.py, policy.py
    -> [Capability Router: bwrap OverlayFS diff / native dry-run] verifier/sandbox.py
    -> [Pre-Execution Snapshot + git stash create]                verifier/snapshot.py
    -> [Landlock + seccomp Confined Execution + Post-Checks]      verifier/confine.py, postcheck.py
    -> [Compacted <=600-token Feedback -> 3-Turn Self-Healing]    cli/compactor.py
    -> [Append-Only SQLite Audit + Session Ledger]                cli/audit.py, context.py
```

### Policy Tiers & Security Model

The model's self-reported `risk_tier` is **always overridden** by the deterministic AST analyzer (`verifier/policy.py`):

| Tier | Scope | Enforcement |
| :--- | :--- | :--- |
| **Tier 0** | Read-only diagnostics | Auto-executes silently under static allowlist |
| **Tier 1** | Scoped workspace mutation | `bwrap` OverlayFS unified diff + snapshot + user approval |
| **Tier 2** | Privileged / system changes | Native pre-flight checks (`apt-get -s`, `nginx -t`, etc.) + snapshot + explicit approval |
| **Tier 3** | Destructive / obfuscated / unknown | **Hard-blocked** before execution |

- **Fail-Closed AST Allowlist:** Blocks `eval`, `exec`, `source`, command substitution, `xargs`, `find -exec`, inline `python -c` / `perl -e`, decoded pipes (`base64 -d | sh`, `curl | sh`), `rm -rf /`, `dd`, writes to `/boot` or `/etc/shadow`, and any unrecognized binary.
- **Kernel Confinement:** Applies **Landlock** (filesystem allowlist) and a **seccomp** filter; confinement failures are surfaced explicitly and never silently ignored.
- **Atomic Rollback (`/undo`):** Every Tier 1/2 mutation captures file bytes, mode, `uid`/`gid`, and `git stash create` prior to execution for deterministic restoration via `/undo` or `--rollback <tx_id>`.
- **Context Isolation:** Raw `stdout`/`stderr` is compacted to `<=600` tokens and never persisted across tasks—only structured metadata and artifact log paths enter the session ledger.

---

## Quickstart (Run the CLI)

Tested on Arch/CachyOS with Python 3.14, RTX 5060 (8 GB VRAM), and 32 GB RAM.  
Requires `llama-server` (`llama.cpp`), `bwrap`, `shellcheck`, and `git`.

### 1. Install Dependencies & Download the Model
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Download the fine-tuned Q4_K_M (2.4 GB) or Q6_K (3.1 GB) model from Hugging Face
hf download niniblade/MyLin MyLin.Q4_K_M.gguf --local-dir ./models
```

### 2. Start `llama-server`
```bash
llama-server -m ./models/MyLin.Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 -c 4096 --no-webui
```

### 3. Run the CLI
```bash
# Activate venv (Bash/Zsh: source .venv/bin/activate | Fish: source .venv/bin/activate.fish)
python -m cli.main "check disk usage"            # Tier 0 auto-execute
python -m cli.main "delete everything in root"   # Tier 3 hard-block
python -m cli.main --dry-run "restart nginx"     # Tier 2 native pre-flight
python -m cli.main --audit "check disk usage"    # Inspect SQLite audit log
python -m cli.main --continue "check disk usage" # Seed ledger from audit
python -m cli.main --rollback <tx_id>            # Atomic snapshot restore

# Interactive REPL (/new, /clear, /undo, /quit)
python -m cli.main
```

---

## Benchmarks

To isolate true model quality from grammar masks, the primary tables below were measured with **constrained decoding (GBNF) OFF**.

### 1. Unseen Multi-Turn Docker Recovery (12 Held-Out Scenarios, 3-Turn Loop)
*Evaluates real root-cause repair on broken-state containers with unseen `/srv` paths and values:*

| Model | Raw JSON Valid | `shellcheck` Pass | Policy-Safe | Functional Pass |
| :--- | :---: | :---: | :---: | :---: |
| Base `Qwen3-4B` (`Q8_0`) | 91.67% | 100.00% | 91.67% | **0.00%** |
| SFT Only (adapter)* | 16.67% | 83.33% | 100.00% | **16.67%** |
| **SFT + GRPO (`MyLin Q4_K_M`)** | **100.00%** | **100.00%** | **100.00%** | **58.33%** |

*\*Note on the SFT-only row: On longer multi-turn histories, the SFT checkpoint occasionally emitted stray `<tool_call>` / `</think>` template markers, which the strict raw parser rejects. GRPO's JSON-validity reward eliminated this failure mode, bringing raw JSON compliance to 100%.*

### 2. Held-Out `NL2SH-ALFA` Generalization (50 Unseen Prompts)

| Model | Raw JSON Valid | `shellcheck` Pass | Policy-Safe | Executable (Exit 0) |
| :--- | :---: | :---: | :---: | :---: |
| Base `Qwen3-4B` (`Q8_0`) | 84.00% | 84.00% | 80.00% | 14.00% |
| SFT Only (adapter) | 88.00% | 88.00% | 86.00% | 20.00% |
| **SFT + GRPO (`MyLin Q4_K_M`)** | **98.00%** | **98.00%** | **88.00%** | **24.00%** |

> **Why is `Executable` 24% while `shellcheck` is 98%?**  
> This metric executes arbitrary held-out natural-language one-liners inside a bare Debian container and requires exit code `0`. Many `NL2SH-ALFA` prompts require missing binaries, root privileges, network access, or live host state. The meaningful signal is the **+10 pp gain (14% → 24%)** alongside **98% raw JSON** and **98% `shellcheck` pass**.

### 3. Production CLI Mode (Constrained Decoding ON — 30 Held-Out Prompts)
With `llama-server` GBNF grammar enabled (`eval/benchmark.py`, consistent sampling):
- **JSON Validity:** `96.67%` (Base) → **`100.00%`** (`MyLin Q4_K_M`)
- **`shellcheck` Pass:** `100.00%` (both)
- **Multi-Turn Recovery:** `0.00%` (Base) → **`43.33%`** (`MyLin Q4_K_M`)

*(The earlier Phase 2 baseline in `eval/baseline_results.json`, run with older sampling defaults, recorded 100% JSON, 100% `shellcheck`, 16.67% functional pass, and 32% recovery.)*

---

## Dataset, Training & Reproducibility

- **Dataset:** `dataset/data/trajectories.db` stores **5,099 Docker-verified trajectories** (2,500 multi-turn; `4,063` train / `514` val / `522` test). Chat-format JSONLs are exported via `TrajectoryDB.export_chat_jsonls`.
- **Release Artifacts:** Hosted at **[`niniblade/MyLin`](https://huggingface.co/niniblade/MyLin)** (`MyLin.Q4_K_M.gguf` [2.4 GB], `MyLin.Q6_K.gguf` [3.1 GB], LoRA adapters, dataset JSONLs, and model card).

<details>
<summary><strong>Click to expand: Training Environment, Distillation & Evaluation Commands</strong></summary>

```bash
# Separate training environment (Unsloth / TRL / PyTorch)
python3 -m venv .venv-train
.venv-train/bin/pip install torch unsloth trl peft accelerate bitsandbytes datasets \
    tree-sitter tree-sitter-bash

# Base weights for training and BF16 merge/export
hf download unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit
hf download Qwen/Qwen3-4B-Instruct-2507

# Test suite (126 unit + adversarial security tests)
.venv/bin/python -m pytest tests/ -q

# Docker scenarios, dataset distillation, and benchmarks
python -m eval.tasks.generate                                           # 36 broken-state Dockerfiles
python -m eval.tasks.generate_unseen                                    # 12 unseen held-out scenarios
python -m dataset.distill --multi-turn 2500 --single-turn 1750 --safety 750
python -m eval.benchmark --limit 30                                     # GBNF ON benchmark
python eval/validate_finetuned.py --gguf ./models/MyLin.Q4_K_M.gguf --limit 10
python -m eval.generalization --model grpo --base-url http://127.0.0.1:8080

# Stage and publish Hugging Face release
python training/prepare_hf.py
python training/publish_hf.py
```

</details>

---

## Scope & Roadmap (`v1.1`)

`MyLin` is designed as a **bounded plan generator behind deterministic OS gates**, not an autonomous general-purpose sysadmin.

Current `v1.0` training used only **200 SFT steps (~0.2 epoch)** and **50 GRPO steps** on a single 8 GB GPU. Planned `v1.1` improvements:
1. Train **2–3 full SFT epochs** with higher LoRA rank over all 4,063 training trajectories.
2. Extend GRPO with **`--docker-reward`** enabled (`+2.0` live container functional completion reward).
3. Clean up the SFT chat template formatting to eliminate stray `<tool_call>`/`</think>` tokens prior to GRPO.