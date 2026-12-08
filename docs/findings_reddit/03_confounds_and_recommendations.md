# 03 — Verdict, confounds, and how to make the comparison fair

## Verdict

The Reddit full-run (`DiscourseQuality_53Dims_reddit_data`) and the Reddit ablation (`DiscourseQuality_ablation_reddit`) **cannot be compared as a controlled pair**. They differ on the intended variables (number/composition of targets, loss) *and* on at least seven unintended variables that all affect predictive performance:

1. Effective batch size (16 vs 8)
2. Optimiser steps (~14,524 vs 29,048)
3. Mixed precision (AMP fp16 vs fp32)
4. Padding (dynamic vs fixed 512)
5. PLE layer-2 architecture (shared-expert vs per-target routing)
6. Held-out test evaluation (absent vs present)
7. Reported metric (best validation vs final-checkpoint test)

A comparison between them measures **all of these at once**, not the effect of task count or architecture.

## Red flag that confirms the confound

Using the *same* Plain architecture with *unweighted* MSE:

- Full 53-dim run → best **validation** R² = **0.0303** (best step only 200).
- Ablation 32-dim run → **test** R² = **0.5827** (best step 28,500).

Going from 53 to 32 outputs does not plausibly turn R² from 0.03 into 0.58. The most likely drivers are the training-length / optimiser / precision / padding differences (and the fact that the full run's best checkpoint is at step 200, i.e. it barely trained before the validation criterion picked a checkpoint). This alone shows the numbers are not on the same scale.

## Why each confound matters (short)

| Confound | Why it can change results |
|---|---|
| Effective batch 16 vs 8 | Changes gradient noise and optimal LR; with the same LR, the two regimes can converge to different minima. |
| 14,524 vs 29,048 steps | The ablation performs 2× the weight updates. Total optimisation is not comparable, so the cosine schedule is also stretched/compressed differently. |
| AMP fp16 vs fp32 | AMP changes numerical precision and can change convergence/instability; it is a different training regime. It also frees memory, which is what makes larger batch/grad_accum practical. |
| Dynamic vs fixed padding | Dynamic padding removes padding tokens from attention, changing *what the model attends to* and effective compute. Fixed 512 feeds many pad positions. |
| Different PLE layer-2 | Different inductive bias and ~2× head parameters at 32D. "PLE" does not mean the same model in the two repos. |
| Test eval absent vs present | Full-run numbers are validation metrics; ablation numbers are test metrics. Validation is used for checkpoint selection, so it is optimistically biased and not comparable to test. |
| Best-val vs final-checkpoint test | Selecting the best validation checkpoint and then reporting the final checkpoint test metric mixes two selection rules. |

## What you can still say today (defensible statements)

- Within the ablation repo, Plain vs PLE at a **fixed** task count and with identical harness is a reasonably clean architecture comparison (same data, loss, padding, precision, steps, seed). Caveats: single seed; test-vs-final-checkpoint ambiguity; nested task sets.
- Within the full-run repo, the four heads are comparable to each other (same harness; only head and loss vary).
- The cross-repo claim "the ablation is better than the full run" is **not supportable** with the current artifacts.

## What to fix — a fair comparison protocol

The clean way to compare "full run" vs "ablation" is to **change one thing at a time**. Recommended order:

### Step 1 — Pick one evaluation convention and apply it everywhere
- Decide: evaluate the **held-out test set** from the **best-validation** checkpoint, or from the **final** checkpoint. Write it down and use it for every run.
- Make `main.py` evaluate test exactly like the ablation script does (load `best_model.pt`, compute per-dim MSE and R² against training means).
- Because the current full-run `main.py` never touches test, you cannot compare its numbers to any test number until you re-evaluate its saved checkpoints.

### Step 2 — Freeze the training harness
Bring the full 53-dim run onto **exactly** the ablation harness:
- `batch_size = 8`, `grad_accum = 1` → effective batch 8
- fixed padding to 512 (or dynamic in *both*)
- no AMP (or AMP in *both*)
- cosine over the same number of optimiser steps
- same seed, same clip, same intervals
- same PLE implementation (choose one; see Step 4)
- same loss (run the full set under **unweighted** MSE; keep a separate weighted experiment if you want it)

If you want the *total budget* to be equal, fix the number of optimiser steps (say 29,048) for every run rather than fixing epochs. With different subset sizes the per-step cost differs, but the number of updates and the schedule become comparable.

### Step 3 — Then vary only the task count
Run Plain and PLE at 2, 4, 8, 16, 32, and **53** with the frozen harness. Only now can you plot "performance vs task count" and read the PLE-vs-Plain gap.

### Step 4 — Unify or intentionally separate the PLE implementations
You have two PLE variants. For the thesis you must decide which is "your PLE" (the one faithful to the Progressive Layered Extraction paper, page 10) and use it in **both** the ablation and the full run. If you want to study the layer-2 design itself, make that a separate controlled ablation.

### Step 5 — Multi-seed
At least 3 seeds per configuration; report mean ± std. The current single-seed Wilcoxon tests in `paired_stats.csv` are exploratory only.

### Step 6 — Fix metadata hygiene
- The ablation logs `epochs: 1` and `smoke_test: True` to W&B while actually running 4 epochs and `SMOKE_TEST = False`. Fix the config dicts so W&B is trustworthy.
- Log the exact CLI invocation / a `config.json` per run.
- Remove or archive the stale `launch_artemis.sh` reference and reconcile the README with the code that actually produced the published caches (`main.py`, not the standalone scripts).

## Minimal decision matrix

| If your goal is… | Do this |
|---|---|
| Compare PLE vs Plain | Use the ablation repo as-is (already controlled), add seeds and fix the test-checkpoint convention. |
| Compare task counts (2→53) | Re-run 53D under the *exact* ablation harness; keep loss/padding/precision/batch/steps identical. |
| Compare weighted vs unweighted loss | Use the full-run `main.py` harness and vary only `--model`; keep everything else fixed. |
| Compare architectures across both datasets | Apply the same frozen harness to Reddit **and** Bluesky; the blue-sky ablation has the same confound class. |

## Quick re-run checklist

```
[ ] One loss for the main comparison (recommend unweighted MSE)
[ ] One PLE implementation in both repos
[ ] effective batch identical (8 or 16, not both)
[ ] identical number of optimiser steps (or identical schedule in steps)
[ ] identical padding mode
[ ] identical precision (AMP on both or off both)
[ ] test evaluation implemented in BOTH repos, from the SAME checkpoint rule
[ ] report the same metric (test MSE / test R²) everywhere
[ ] >= 3 seeds per configuration
[ ] W&B config matches reality
[ ] README/launch script match the code that produced the caches
```
