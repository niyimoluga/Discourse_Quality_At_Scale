# 02 — Parameter & hyperparameter comparison (Reddit full-run vs Reddit ablation)

Legend: **SAME** = identical in both; **DIFF (by design)** = intentionally changed to answer the ablation question; **DIFF (confound)** = changed unintentionally, so it breaks any causal comparison.

Sources:
- Full run: `DiscourseQuality_53Dims_reddit_data/main.py` + archived `thesis_cache_*.csv`.
- Ablation: `DiscourseQuality_ablation_reddit/53_plain_dimension_ablation.py`, `53_ple_dimension_ablation.py`, `dimension_manifest.py`, `thesis_cache_*.csv`, supervisor report.

---

## 1. Data, input and split

| Parameter | Full 53-D run | Ablation | Status |
|---|---|---|---|
| Dataset | `lanretto/reddit-political-discourse-quality` | same | SAME |
| Input template | `[TITLE] {t} [PARENT] {p} [COMMENT] {c}` | same | SAME |
| Tokenizer / backbone | `microsoft/deberta-v3-large` | same | SAME |
| `max_length` | 512 | 512 | SAME |
| Truncation | yes | yes | SAME |
| Split procedure | `train_test_split(0.1)` then `(0.1111)`, seed 42 | identical calls | SAME |
| Split sizes | ~80/10/10 | ~80/10/10 | SAME |
| R² reference | per-dim **training** label mean | per-dim **training** label mean | SAME |
| `stds` columns | used by weighted loss | present in PLE batch, **not used** | DIFF (design) |

## 2. Targets

| Parameter | Full 53-D run | Ablation | Status |
|---|---|---|---|
| # output dimensions | 53 (30 H + 23 D) | 2, 4, 8, 16, 32 (50/50 H/D) | DIFF (design) |
| Dimension set | all 53 | nested, rank-matched subsets | DIFF (design) |
| Shared anchor targets | n/a | D9 and E2 in every subset | — |
| Loss type | weighted **or** unweighted | unweighted only | DIFF (design) |

## 3. Model architecture

| Component | Full 53-D run (`main.py`) | Ablation | Status |
|---|---|---|---|
| Plain head | `[CLS]→1024→512→256→D→Sigmoid` | identical | SAME |
| PLE pooling | masked mean | masked mean | SAME |
| PLE layer 1 | 4 H + 4 D + 4 shared experts (1024→256), 3 gates | identical | SAME |
| **PLE layer 2** | 4 H + 4 D + 4 shared experts (256→256), gates query L1 outputs | **per-target** task expert + category projection + shared projection + 3-way task gate | **DIFF (confound)** |
| PLE tower | `256→64→1→Sigmoid`, H stream vs D stream | `256→64→1→Sigmoid` after task gate | DIFF (confound, tied to layer 2) |
| PLE head params (analytic) | **≈4.85 M** (L1 3.18 M, L2 0.80 M, towers 0.88 M) | 2D ≈3.61 M · 8D ≈4.89 M · **32D ≈10.05 M** | **DIFF (confound)** |
| Plain head params | ≈0.67 M at 53 outputs | same formula, D outputs | SAME (head shape) |

> The two PLE implementations are **not the same model**. At 32 tasks the ablation PLE head is ~2× the parameter count of the full-run PLE head, and layer 2 routes completely differently. So "PLE in the ablation" ≠ "PLE in the full run".

## 4. Optimisation

| Parameter | Full 53-D run | Ablation | Status |
|---|---|---|---|
| Optimizer | AdamW | AdamW | SAME |
| Learning rate | 2e-5 | 2e-5 | SAME |
| Weight decay | 0.01 | 0.01 | SAME |
| Scheduler | CosineAnnealingLR | CosineAnnealingLR | SAME |
| Epochs | 4 | 4 | SAME |
| Per-device batch size | 8 | 8 | SAME |
| **Gradient accumulation** | **2** | **none (1)** | **DIFF (confound)** |
| **Effective batch size** | **16** | **8** | **DIFF (confound)** |
| **Optimizer steps** | **~14,524** | **29,048** | **DIFF (confound)** |
| Scheduler `T_max` | `optimizer_steps` ≈ 14,524 | `total_steps` = 29,048 | DIFF (follows above) |
| Gradient clipping | max-norm 1.0 | max-norm 1.0 | SAME |
| **Mixed precision** | **AMP fp16 + GradScaler** | **none (fp32)** | **DIFF (confound)** |
| **Padding** | **dynamic** (per-batch) | **fixed to 512** | **DIFF (confound)** |
| `drop_last` / shuffling | shuffle train, no drop_last | same | SAME |

## 5. Logging, validation and evaluation

| Parameter | Full 53-D run | Ablation | Status |
|---|---|---|---|
| Log interval | every 10 optimizer steps | every 10 steps | SAME (unit) |
| Validation interval | every 100 optimizer steps | every 100 steps | SAME (unit) |
| Checkpoint interval | every 200 optimizer steps | every 200 steps | SAME (unit) |
| Best-checkpoint criterion | lowest `eval/loss` | lowest `eval/loss` | SAME |
| `eval/loss` definition | mean of per-batch loss | mean of per-batch loss | SAME |
| `eval/true_avg_mse_OVERALL` | per-dimension mean MSE | per-dimension mean MSE | SAME |
| **Held-out test evaluation** | **absent from `main.py`** | **present** (loads `best_model.pt`) | **DIFF (confound)** |
| Reported metric in paper | best **validation** | final-checkpoint **test** | **DIFF (confound)** |
| W&B entity/project | same | same | SAME |
| W&B logged `epochs` | real value | **logs `1` (wrong; actual 4)** | DIFF (metadata) |
| W&B logged `smoke_test` | n/a | **logs `True` (wrong; actual `False`)** | DIFF (metadata) |

## 6. Reproducibility / environment

| Item | Full 53-D run | Ablation | Status |
|---|---|---|---|
| Seed | 42 | 42 | SAME |
| `cudnn.deterministic` | True | True | SAME |
| `PYTHONHASHSEED` set | no | yes | minor DIFF |
| CUDA seeding | `torch.cuda.manual_seed_all` | `torch.cuda.manual_seed` | minor DIFF |
| Device selection | `--gpu` arg | hard `cuda:0` | minor DIFF |
| `num_workers` / `pin_memory` | 0 / False | 0 / False | SAME |
| W&B / checkpoint paths | host-specific `/data/nfs/larry/...` | host-specific `/data/nfs/larry/...` | SAME (host-specific) |

## 7. Archive / artifact mismatch (why we are confident about the as-run config)

| Evidence | Full 53-D run | Ablation |
|---|---|---|
| Cache columns include `train/avg_step_sec` | **yes** → only `main.py` writes this | no |
| Cache columns include `test/*` | **no** | **yes** |
| Last logged step | **14,520** → implies `grad_accum = 2` | **29,048** → implies `grad_accum = 1` |
| Run names in cache | `deberta_plain_unweighted_discourse`, `deberta_plain_weighted_discourse`, `deberta_unweighted_discourse`, `deberta_weighted_discourse` → `main.py` `MODEL_META` | `plain_{2,4,8,16,32}D`, `ple_{2,4,8,16,32}D` |
| Standalone `53_*_with_ple.py` | no `avg_step_sec`, no `test/*`; **deleted** `53_plain_*.py`; a now-deleted `launch_artemis.sh` launched these | n/a |

**Padding evidence (inference, not logged):** `main.py`'s published cache shows ~0.17 s/step (plain) and ~0.28 s/step (PLE) at batch 8. The README's Key Finding #6 states "AMP fp16 + dynamic padding reduced training time from ~26 hours to ~53 minutes per run". Fixed 512-padding at batch 8 for DeBERTa-v3-large would be several times slower, so the published full runs used `--dynamic_padding`. The ablation hard-codes `padding="max_length"`. *Confirm from the W&B run config (`padding` field) if you have access; it is not recoverable from the repo.*

---

## 8. One-screen summary of the confounds

```
                         Full 53-D      Ablation        Fair?
# targets                53             2..32           by design
loss                     weighted+unw.  unweighted      by design
PLE layer-2 design       shared experts per-target       NO  <-- architecture changed
PLE head params          ~4.85 M        up to ~10.05 M   NO
grad accumulation        2              1                NO
effective batch          16             8                NO
optimizer steps          ~14,524        29,048           NO
mixed precision          AMP fp16       fp32             NO
padding                  dynamic        fixed 512        NO
test evaluation          no             yes              NO
reported metric          best val       final test       NO
```

Everything marked `NO` must be held constant before you can attribute any result to the number of tasks or to PLE-vs-Plain.
