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

## v1.3 mixed-corpus experiment (expanded 48-scenario held-out set)

The unseen eval was expanded from 24 to **48** broken-state scenarios
(`unseen_specs.json`, `/data`, `/var/local`, `/usr/local/share`, `/home/svc`,
`/opt/apps` added), and v1.0 was re-baselined on the same 48.

| Candidate | Docker functional | Docker raw JSON | Docker policy-safe | NL2SH executable | NL2SH raw JSON |
|---|---|---|---|---|---|
| **v1.0 (released)** | **62.50%** (30/48) | **97.92%** | 97.92% | 20.00% | 98.00% |
| v1.3 mixed (300 scenarios, 0.5-epoch SFT + GRPO) | 14.58% | 25.00% | 100% | **30.00%** | **100%** |
| v1.3b mixed (full-epoch 600-step SFT + GRPO) | 16.67% | 20.83% | 97.92% | **30.00%** | **100%** |

**Verdict: HOLD — v1.0 remains the released model.**

What worked: 300 unique Docker-verified scenarios (4 variants each), mixed
2,400-row corpus (50% new multi-turn / 25% new fix / 15% v1.0 NL2SH+safety /
10% v1.0 multi-turn), and GRPO with `--docker-reward` + goal-grounding +
diversity rewards. Docker reward fired (0.2–0.6), NL2SH raw JSON reached
**100%** and executability rose **20% → 30% (+10 pp)** without safety loss.

What broke: multi-turn Docker recovery. First-turn JSON is valid and correct
inspect commands are produced, but the **retry turn** after a real failure
observation returns empty output (38/48 cases) in `llama-server`. The first
v1.3 SFT was undertrained (300 steps = 0.5 epoch of 2,400 rows); a full epoch
(600 steps) fixed retry behaviour in-process (adapter produced correct
`chmod`/`sed` repairs), but the exported Q4_K_M GGUF still failed the same way
under `llama-server`. The standalone-SFT GGUF export defect from v1.0 also
persists (endless `<tool_call>` output), so the remaining failure is likely in
the Unsloth merge/GGUF export path or chat-template history rendering of
retry turns rather than the data mixture alone.

