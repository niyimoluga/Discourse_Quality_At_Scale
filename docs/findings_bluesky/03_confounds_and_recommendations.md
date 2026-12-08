# 03 — Verdict, red flags, and how to make the comparison fair

## Verdict

The Bluesky full run (`DiscourseQuality_56Dims_bluesky_data`) and the Bluesky ablation (`DiscourseQuality_ablation_blusky`) **are not two variants of one experiment**. They differ on the intended variables and on several unintended ones, and — more fundamentally — they **ablate different axes**:

- Full Task C: **task = labeller** (5 tasks), each tower emits all 56 dimensions.
- Bluesky ablation: **task = dimension** (N tasks) for a single labeller, each tower emits 1 output.

So the ablation is **not an ablation of the full Task C model**. Comparing them directly measures the difference between two problem formulations, not the effect of PLE.

## Red flags

### 1. Same architecture, fewer targets, worse result
- Full **Task A** Plain model, `mistral3.2`, **56** dimensions: mean R² = **0.2610**.
- Ablation **Plain**, `mistral3.2`, **32** dimensions: mean R² = **−0.0034**.

A model that handles 56 targets well cannot "collapse" simply because it has 32. The likely causes are in the harness, not the task count:

- **No gradient clipping** in `ablation_plain.py` (full Task A clips at 1.0; the ablation PLE clips at 5.0).
- **No random seed** in either ablation script.
- **Validation only once per epoch**, so `best_model.pt` is chosen from just 4 checkpoints.

### 2. The ablation is internally asymmetric
Plain gets no `clip_grad_norm_`; PLE gets 5.0. Any Plain-vs-PLE gap inside the ablation is therefore partly a clipping-schedule difference.

### 3. Seed claim contradicts the code
The README states the first 8D PLE run collapsed and was fixed by "changing only the random seed". `ablation_plain.py` and `ablation_ple.py` contain **no seeding call at all**, so the runs are not reproducible and the stated explanation cannot be verified.

### 4. Hardest-first subsets bias the ablation numbers downward
`generate_bluesky_manifest.py` sorts dimensions by **ascending** Mistral Task A R² and takes the hardest first. Even the 32D subset is the 16 hardest H/D pairs. Its mean R² is therefore not comparable to the full run's mean over all 56 dimensions, which includes the easy dimensions.

### 5. Loss and normalisation differ
Full Task C uses a **weighted per-labeller masked mean** (`err.sum()/mask.sum()`, task weights, ÷5). The ablation PLE uses `F.mse_loss(logits*mask, labels*mask)`, which keeps masked entries in the denominator (scaling the loss) and applies no task weights.

### 6. Task C provenance is ambiguous
Four Task C scripts exist (`...ple.py`, `..._update.py`, `..._update1a.py`, `..._update1b.py`) with different LR, clipping, weights and dtype. The artifacts do not record which produced `FINAL_MASTER_TABLE.csv`, though the README recommends `update1b`.

### 7. Documentation mismatches
- README says Task A uses mean pooling; the code uses the `[CLS]` token.
- README's 16D "adds" list omits `D5+`.

## What is genuinely comparable

- **Within the full repo:** Task A vs Task C per labeller (same data, split, batch, dynamic padding, AMP, steps, seed; differ in head, PLE, loss weights, LR, clipping).
- **Within the ablation repo:** Plain vs PLE at a fixed task count (same data, split, batch, dynamic padding, AMP, steps; differ in head, PLE, LR, and **clipping**).

Everything **across** the two repos is confounded.

## Fair-comparison protocol

### Decide the question first
| Goal | Correct comparison | What to change |
|---|---|---|
| Does PLE beat Plain as **dimensions** grow (one labeller)? | Ablation repo | Add grad clip to Plain; add seed 42; validate every 500 steps; report both unweighted and weighted loss |
| Does PLE beat Plain as **labellers** grow? | Full repo, Tasks A vs C | Already closer; fix Clip(A)=1.0 vs Clip(C)=5.0, and LR 2e-5 vs 1e-5 if you want head-only comparison |
| Does the full model scale from 56→2 dims? | Needs a **new** run | Run the full Task C formulation (labeller tasks, 5 towers × 56) on the nested dimension subsets, or run the ablation formulation (dimension tasks) on all 5 labellers. Only then are the axes equal |

### Freeze the harness
Whichever axis you choose, hold these constant for every run:
- batch size 16, dynamic padding, AMP fp16 + GradScaler
- identical number of optimiser steps and scheduler `T_max`
- seed 42 + `cudnn.deterministic=True`
- **identical gradient clipping** for Plain and PLE (or none for both)
- identical loss definition and normalisation (masked mean, same task weighting)
- **identical validation interval** (e.g. every 500 steps) and checkpoint rule
- identical test set (author split) and identical R² implementation
- same dimension selection rule for full and ablation (all dims, or the same nested subsets)

### Then vary one thing
Only after the harness is frozen should you vary the dimension count (or the labeller count). Plot performance vs task count for both architectures.

### Multi-seed
At least 3 seeds per configuration. This is especially important here because the README already documents an MoE routing collapse.

## Quick checklist

```
[ ] Pick one task axis (dimension MTL or labeller MTL) and use it everywhere
[ ] Fix the ablation Plain clipping bug (or remove clipping from PLE too)
[ ] Add seed_everything(42) + cudnn.deterministic to the ablation scripts
[ ] Use the same validation cadence (every 500 steps) in both repos
[ ] Use the same loss definition / weighting in both repos
[ ] Report both weighted and unweighted loss results
[ ] Ensure dimension selection is consistent between full and ablation
[ ] Pin the Task C script version and archive its config.json
[ ] Reconcile README claims (mean pooling, seed, 16D list) with code
[ ] >= 3 seeds per configuration; report mean +/- std
```

## Minimal statement you can defend today

> On Bluesky, the full experiment shows a **negative-transfer / seesaw** effect of a unified PLE model across labellers. The dimension-count ablation is a **separate** study on `mistral3.2` showing that a Plain head is unstable at 32 dimensions while PLE is stable — but, as implemented, the two studies cannot be aligned because they use different task definitions, losses, clipping and seeding. The reported "Plain collapse" is more consistent with a missing-gradient-clipping / non-determinism artefact than with a fundamental dimension-count limit.
