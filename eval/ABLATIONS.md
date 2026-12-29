# v1.0 → v1.1 / v1.2 Fine-Tuning Ablations

All numbers use **constrained decoding OFF** (raw model quality), the identical
24 unseen broken-state Docker scenarios (`/srv` + `/opt` paths never used in
training, 3-turn self-healing loop) and 50 unseen NL2SH-ALFA test prompts.

| Candidate | Docker functional | Docker raw JSON | Docker policy-safe | NL2SH executable | NL2SH raw JSON |
|---|---|---|---|---|---|
| **v1.0 (released, 200 steps, r=16, 38 scenarios)** | **66.67%** | **100%** | 95.83% | **24%** | **100%** |
| v1.1 (2 epochs, r=32, same 38 scenarios) | 41.67% | 100% | 100% | 22% | 100% |
| v1.2 SFT-only GGUF (158 scenarios, 400 steps) | 4.17% | 8.33% | 95.83% | 12% | 52% |
| v1.2 + fix-priming + GRPO (`--docker-reward`) | 66.67% | 91.67% | **100%** | 0% | 94% |

**Verdict: HOLD — v1.0 remains the released model.**

## Root causes

1. **v1.1 overfitting.** The v1.0 corpus held only **38 unique scenario IDs**
   across 4,063 rows (~55 near-duplicate trajectories per scenario). Two full
   epochs at r=32 (2,698 packed steps, final loss 0.083) memorized those paths
   and values; unseen `/srv` functional pass fell 66.67% → 41.67%.
2. **GRPO's Docker reward was inert in v1.0/v1.1.** `rewards/reward_docker/mean`
   was `0` on every logged step because single-turn completions from a
   multi-turn-trained model emit an inspect command (`ls -la`), which never
   satisfies a container healthcheck. The +2.0 reward supplied no gradient.
3. **v1.2 data diversity helped, but fix-priming caused mode collapse.**
   Generating 120 new Docker-verified scenarios (158 total unique scenarios,
   7,019 rows) and priming 120 SFT steps on 776 single-turn fix rows made
   `reward_docker` fire (up to 2.0) and recovered Docker functional pass to
   66.67% with 100% policy-safe — but the model collapsed to one memorized
   patch template (`"Root cause identified for gen-pac-001; applying scoped
   patch"`), ignoring the user goal on NL2SH prompts (**24% → 0% executable**).
4. **Plain SFT-adapter GGUF export is degenerate.** Both the v1.0 SFT-only and
   v1.2 SFT-only standalone GGUF merges produce empty output in llama-server,
   while adapters that underwent GRPO export cleanly. The v1.2 SFT-only row
   therefore reflects this export bug, not necessarily the adapter's quality;
   SFT-only checkpoints must be evaluated in-process until the export path is
   fixed.

## What to try next

- Preserve v1.0's general instruction-following by **mixing** diverse fix rows
  with the full multi-turn/safety corpus during GRPO (not fix-only priming), so
  the policy can learn patch commands without mode collapse.
- Use a **larger, balanced scenario pool** (≥200 unique scenarios, evenly
  represented) and short, low-LR training (≤400 steps, r=16), validated on a
  held-out scenario split after every checkpoint.
- Fix the plain-SFT-adapter GGUF export path before comparing SFT checkpoints.
