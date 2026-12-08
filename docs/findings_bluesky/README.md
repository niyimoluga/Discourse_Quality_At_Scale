# Findings on the Bluesky data — index

Read-only audit of the two Bluesky experiments in `Thesis_projects/`, done to the same standard as `Findings_on_reddit_data/`:

| # | Repository | What it is |
|---|---|---|
| A | `DiscourseQuality_56Dims_bluesky_data` | Full 56-dimension run over **5 labellers**. Task A = one independent model per labeller; Task C = one shared encoder + PLE. |
| B | `DiscourseQuality_ablation_blusky` | Dimension-count ablation, fixing the labeller to **mistral3.2**: Plain vs PLE at 2, 4, 8, 16, 32 dimensions (10 runs). |

## Files in this folder

1. **`01_experiments_overview.md`** — what each Bluesky experiment does.
2. **`02_parameter_hyperparameter_comparison.md`** — the side-by-side parameter/hyperparameter table with evidence.
3. **`parameter_comparison.csv`** — machine-readable comparison.
4. **`03_confounds_and_recommendations.md`** — verdict, red flags, and a fair-comparison protocol.

## Bottom line (short version)

**The Bluesky pair is *less* comparable than the Reddit pair, not more.** There is a fundamental design mismatch on top of several smaller confounds:

1. **The two repos do not even ablate the same "task" axis.**
   - Full Task C treats **each labeller as a task**: 5 towers, each producing 56 dimension outputs.
   - The Bluesky ablation treats **each dimension as a task** for a single labeller: N towers, each producing 1 output.
   - So the ablation is *not* an ablation of the full Task C model — it is a different multi-task decomposition that happens to share the word "PLE".

2. **The target labeller is fixed to `mistral3.2` in the ablation** but all five labellers are trained in the full run.

3. **Loss differs.** Full Task C uses a *weighted, per-labeller masked mean* MSE; the ablation uses an *unweighted, scaled masked* MSE.

4. **The ablation Plain model has no gradient clipping**, while full Task A clips at 1.0 and the ablation PLE clips at 5.0. This is a plain-vs-PLE asymmetry inside the ablation itself.

5. **The ablation scripts set no random seed at all** (no `torch.manual_seed`), while the full scripts seed 42 + `cudnn.deterministic`. The README claims an 8D failure was fixed by "changing only the random seed", which is inconsistent with a script that has no seed.

6. **Validation cadence differs hugely.** Full runs validate every 500 steps; the ablation validates once per epoch (~22,473 steps). Checkpoint selection for the ablation has 4 candidates in total.

7. **The ablation subsets are deliberately the *hardest* dimensions** (ranked by ascending Mistral Task A R²), so the ablation's mean R² is not directly comparable to the full run's mean over all 56 dimensions.

**Red flag:** the full Task A Plain model predicts **56** dimensions for `mistral3.2` with mean R² = **0.261**, but the ablation Plain model — the same architecture family, on **fewer** dimensions — collapses at 32D to R² = **−0.003**. Fewer targets cannot cause that; the harness differences (no clipping, no seed, coarse validation) can.

A positive note (unlike Reddit): both Bluesky repos use **batch 16, dynamic padding, AMP fp16, and the same number of optimiser steps**, so those are *not* confounds here.
