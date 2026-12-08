# 02 — Parameter & hyperparameter comparison (Bluesky full-run vs Bluesky ablation)

Legend: **SAME** = identical; **DIFF (design)** = intentionally different, part of the research question; **DIFF (confound)** = unintentionally different, breaks causal comparison.

Sources:
- Full run: `DiscourseQuality_56Dims_bluesky_data/codes/phase4_train_task_a_update.py`, `phase5_train_task_c_ple_update1b.py`, `phase2_split.py`, `phase6_aggregate_task_c.py`, `FINAL_MASTER_TABLE.csv`.
- Ablation: `DiscourseQuality_ablation_blusky/codes/ablation_plain.py`, `ablation_ple.py`, `dimension_manifest.py`, `aggregate_ablation_results.py`.

---

## 1. Data, input and split

| Parameter | Full 56-D run | Ablation | Status |
|---|---|---|---|
| Dataset | `idealab-cs2/bluesky-discourse-quality` (gated) | same | SAME |
| Language filter | English (`lang=="en"`) | same | SAME |
| Input template | `[THREAD ROOT] ... [PARENT] ... [TARGET POST] ...` | same | SAME |
| Tokenizer / backbone | `microsoft/deberta-v3-large` | same | SAME |
| `max_length` | 512 | 512 | SAME |
| Split file | `splits_author_temporal.parquet` | same file | SAME |
| Primary split | author-DID 80/10/10 (train 359,570 / val 46,989 / test 45,399) | same `split_author` | SAME |
| Temporal split | built and evaluated | not used | DIFF (scope) |
| Split seed | 42 | inherited from split file | SAME |
| Labellers | all 5 | `mistral3.2` only | **DIFF (design)** |
| Output targets | 56 dims × 5 labellers = 280 columns | N dims × 1 labeller | **DIFF (design)** |
| Dimension selection | all 56 | nested, **hardest-first** by Mistral Task A R² | DIFF (design) |
| Reported R² | sklearn `r2_score` on test predictions (test-mean reference) | sklearn `r2_score` on test predictions | SAME |

> Because the ablation subsets are the **hardest** dimensions, its mean R² is *not* comparable to the full run's mean over all 56 (which includes easy dimensions). Even at 32D the ablation set is 16 of the hardest pairs.

## 2. Model architecture

| Component | Full 56-D run | Ablation | Status |
|---|---|---|---|
| Plain head shape | `1024→512→256→56` + Sigmoid | `1024→512→256→N` + Sigmoid | SAME shape |
| Plain pooling | `[CLS]` | `[CLS]` | SAME |
| PLE pooling | masked mean | masked mean | SAME |
| **What is a "task"?** | **labeller** (5) | **dimension** (N) | **DIFF (confound)** |
| PLE expert layout | 4 shared + 2 task experts **per labeller**, per layer | layer 1: 4 H + 4 D + 4 shared; layer 2: per-dimension expert + 2 projections | **DIFF (confound)** |
| PLE routing | task gate (own + shared); shared gate (all + shared), 2 layers | H/D/shared gates; then 3-way per-dimension task gate | **DIFF (confound)** |
| PLE towers | 5 × `256→64→56` | N × `256→64→1` | **DIFF (confound)** |
| PLE head params (analytic) | **≈4.76 M** | **3.61 M @2D … 10.05 M @32D** | **DIFF (confound)** |
| Plain head params | ≈0.67 M | ≈0.66 M | SAME |
| Encoder dtype | `update1b` forces `torch.float32` | relies on library default | DIFF (environment) |

## 3. Optimisation

| Parameter | Full 56-D run | Ablation | Status |
|---|---|---|---|
| Optimizer | AdamW | AdamW | SAME |
| Weight decay | 0.01 | 0.01 | SAME |
| LR — Plain | 2e-5 | 2e-5 | SAME |
| LR — PLE | 1e-5 | 1e-5 | SAME |
| Batch size | 16 | 16 | SAME |
| Epochs | 4 | 4 | SAME |
| Scheduler | CosineAnnealingLR | CosineAnnealingLR | SAME |
| Scheduler `T_max` | `len(train_loader)*epochs` | same formula | SAME |
| Total optimiser steps | ≈89,900 | ≈89,900 (same train set) | **SAME** (positive) |
| AMP | fp16 + GradScaler | fp16 + GradScaler | SAME |
| Padding | dynamic (`padding="longest"`) | dynamic (`padding="longest"`) | SAME |
| **Gradient clipping — Plain** | **1.0** | **none** | **DIFF (confound)** |
| **Gradient clipping — PLE** | **5.0** | **5.0** | SAME |
| **Random seed** | **42 + `cudnn.deterministic=True`** | **not set anywhere** | **DIFF (confound)** |

> The ablation is internally asymmetric: Plain is **not** clipped, PLE **is** clipped at 5.0. This alone could explain the reported Plain collapse at 32D.

## 4. Loss

| Parameter | Full 56-D run | Ablation | Status |
|---|---|---|---|
| Plain loss | `F.mse_loss(logits*mask, labels*mask)` | same | SAME |
| PLE loss | per-labeller `err.sum()/mask.sum()` | `F.mse_loss(logits*mask, labels*mask)` | **DIFF (confound)** |
| Task weighting | weighted (`qwen .5, mistral .8, gemma 1.5, gptoss 1.5, granite 1.0`, ÷5) | unweighted | **DIFF (confound)** |
| NaN handling | masked; masked entries excluded from denominator | masked; masked entries contribute 0 and stay in denominator | DIFF |

## 5. Validation, logging and evaluation

| Parameter | Full 56-D run | Ablation | Status |
|---|---|---|---|
| Log interval | every 50 steps | every 50 steps | SAME |
| **Validation interval** | **every 500 steps** | **once per epoch (~22,473 steps)** | **DIFF (confound)** |
| Best-checkpoint criterion | lowest validation loss | lowest validation loss | SAME |
| Test predictions | from `best_model.pt` | from `best_model.pt` | SAME |
| Test sets | author + temporal | author only | DIFF (scope) |
| Aggregation R² | sklearn `r2_score`, per dimension, averaged | sklearn `r2_score`, per dimension, averaged | SAME |
| Checkpoint candidates for selection | ~180 per run | **4 per run** | DIFF (consequence) |

## 6. Reproducibility / metadata

| Item | Full 56-D run | Ablation | Status |
|---|---|---|---|
| Config saved | `config.json` per run | `config.json` via W&B `vars(args)` | SAME |
| **Seed** | 42 | **absent** | **DIFF (confound)** |
| `cudnn.deterministic` | True | not set | DIFF |
| DataLoader workers | 4 | 4 | SAME |
| `persistent_workers` | True (Task C) | not used | minor DIFF |
| `set_sharing_strategy("file_system")` | Task C only | not used | minor DIFF |
| W&B project | `56-dims-regression` | `56-dims-ablation` | not a confound |
| Path style | relative (run from `codes/`) | absolute `/home/larry/56_Dims/codes/...` | environment |
| README vs code — Plain pooling | README says "mean pooling"; **code uses `[CLS]`** | code uses `[CLS]` | doc error |
| Task C variant ambiguity | 4 variants exist; artifacts do not say which produced the table | n/a | provenance gap |

---

## 7. One-screen summary

```
                              Full 56-D        Bluesky ablation     Fair?
what is a task?               labeller (5)     dimension (N)        NO  <-- different axis
target labeller(s)            all 5            mistral3.2 only      by design
# output targets              280              2..32                by design
dimension choice              all 56           hardest-first        by design (biases R²)
PLE expert layout             4 shared+2/lab   H/D/shared + per-dim NO
PLE head params               ~4.76M           3.61M..10.05M        NO
PLE loss                      weighted, mean   unweighted, scaled   NO
grad clip (Plain)             1.0              none                 NO
grad clip (PLE)               5.0              5.0                  SAME
random seed                   42               none                 NO
validation cadence            500 steps        1 epoch (~22k steps) NO
batch / padding / AMP / steps 16 / dynamic / fp16 / ~89.9k  == same  SAME
```

Everything marked `NO` differs. Only the last row is genuinely shared — a welcome contrast with the Reddit pair, but not enough to rescue the comparison.
