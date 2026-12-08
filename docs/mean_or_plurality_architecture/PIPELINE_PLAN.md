# Pipeline plan — consensus (soft-distribution) + per-labeller comparison

Two regimes share one harness:
- **Regime P (comparison):** per-labeller Task A — 5 models × 56 outputs (existing scripts).
- **Regime C (primary):** consensus — **one classifier**, distributional head, 56 expected scores.

Nothing in Regime P is rewritten; Regime C is added alongside it.

---

## 1. Process flow

```
[0] data prep (once, CPU)
    make_reddit_splits.py  -> reddit_splits.parquet
    (bluesky: existing splits_author_temporal.parquet)

[1] tokenisation (once, CPU)   -- shared by BOTH regimes
    pretokenize.py --platform {bluesky,reddit} --split {...}
        -> tokenized_cache/{platform}_{split}/   (comment_id, split, input_ids, attention_mask)

[2] targets (once, CPU)
    Regime P: labels read directly from parquet  ({var}__{labeller})
    Regime C: build_consensus_targets.py
        -> consensus_targets_{platform}_{split}.npz   (soft 5-bin p, mean, plurality, n_models)

[3] baselines (CPU)
    base_baselines.py --target per_labeller     (existing)
    base_baselines.py --target consensus        (Mean of aggregate, BoW+Ridge, TF-IDF+Ridge)

[4] training (GPU)
    Regime P: train_dense_fp32.py --platform .. --split .. --labeller {5}
    Regime C: train_consensus.py --platform .. --split .. --head soft     --lambda {0,0.5,1.0}
              train_consensus.py --platform .. --split .. --head twopart --lambda {0,0.5,1.0}

[5] lambda selection (CPU, Reddit only)
    select_lambda.py  -> lambda_selection.csv   (pre-registered rule)

[6] aggregation (CPU)
    aggregate_dense.py     (Regime P)
    aggregate_consensus.py (Regime C: R2/MSE/MAE/Pearson vs mean + KL/argmax/QWK)
    aggregate_consensus.py --bridge   (C expectation vs each labeller column, vs Regime P)
```

---

## 2. Script responsibilities

### Unchanged / additive
| script | role | change |
|---|---|---|
| `common.py` | constants, templates, tokeniser helpers | **add** `build_soft_target()`, `grid`, `HEAD_GRID` |
| `make_reddit_splits.py` | English filter + `split_stratified`, `split_subreddit_grouped` | none |
| `pretokenize.py` | input cache per `(platform, split)` | none (regime-agnostic) |
| `base_baselines.py` | Mean/BoW/TFIDF per labeller | **add** `--target {per_labeller,consensus}` |
| `train_dense_fp32.py` | per-labeller Task A | none |
| `aggregate_dense.py` | per-labeller metrics + cross-platform | none |
| `launch_queue.sh` | shared-GPU queue | **add** `MODE=consensus` |

### New
| script | purpose | inputs | outputs |
|---|---|---|---|
| `build_consensus_targets.py` | 5-bin soft target per (example, variable) | raw parquet, splits | `consensus_targets_{platform}_{split}.npz` (arrays: `p` (N,56,5) float16, `mean`, `plurality`, `n_models`) |
| `train_consensus.py` | one classifier; distributional head; 56 expected scores | token cache, target npz | run dir (see §4), W&B, CSV, predictions/distributions |
| `select_lambda.py` | apply the pre-registered λ rule to Reddit val logs | λ-run CSVs | `lambda_selection.csv` + chosen λ |
| `aggregate_consensus.py` | primary/secondary metrics + per-labeller bridge | consensus + per-labeller test outputs | `master_consensus_*.csv`, `per_dimension_*.csv`, `bridge_*.csv` |

`train_consensus.py` flags:
```
--platform {bluesky,reddit} --split {author,stratified,subreddit_grouped}
--head {soft,twopart,scalar}      # soft = flat 5-way (primary), twopart = presence+intensity, scalar = fallback
--lambda FLOAT                    # weight on MSE(expectation); default 0.0
--epochs 4 --batch_size 8 --lr 2e-5 --wd 0.01
--tf32 / --no_tf32  --no_wandb  --seed 42
```

Head behaviour:
- `soft`: `Linear(256→56×5)` → softmax per variable → `ŝ = Σ grid·y`.
- `twopart`: presence logit (56) + intensity logits (56×4) → `P(0)=1−p̂`, `P(v_k)=p̂·q̂_k`; mask intensity loss where presence target = 0.
- `scalar`: `Linear(256→56)` + sigmoid, MSE to mean (Design A fallback).

Loss:
```
soft   : L = soft_CE(p, y) + λ·MSE(ŝ, mean)
twopart: L = BCE(p̂, presence) + soft_CE(q̂, intensity) + λ·MSE(ŝ, mean)
scalar : L = MSE(ŝ, mean)
```

---

## 3. Run matrix + compute (TF32, 1 job/L40S)

| regime | platform | split | variants | runs | h/run | serial h |
|---|---|---|---:|---:|---:|---:|
| C | reddit | stratified | soft λ={0,.5,1}, twopart λ=0 | 4 | 2.25 | 9.0 |
| C | bluesky | author | soft λ=chosen, twopart λ=0 | 2 | 8.84 | 17.7 |
| P | reddit | stratified | 5 labellers | 5 | 2.25 | 11.3 |
| P | bluesky | author | 5 labellers | 5 | 8.84 | 44.2 |

- λ is swept on **Reddit only**; Bluesky runs the single chosen λ.
- Total ≈ **82 h serial** → ~41 h on 2 free L40S, ~20 h on 4.
- Précis: Regime P is the existing plan; Regime C adds ~27 h serial.

---

## 4. Artifacts, logging, W&B (explicit)

Everything large goes to **`/data/nfs/larry/runs_time/56_dims_reditts/`** (big disk).

```
56_dims_reditts/
  tokenized_cache/{platform}_{split}/            # pretokenize.py
  consensus_targets_{platform}_{split}.npz       # build_consensus_targets.py
  logs/                                          # launcher stdout
  baseline_results_{platform}_{split}.csv
  lambda_selection.csv
  {run_name}/                                    # one per training run
    config.json
    best_model.pt                                # lowest val loss
    checkpoint_epoch_{1..4}.pt
    thesis_cache_{run_name}.csv                  # step-level logs
    test_predictions_{platform}_{split}.csv      # Regime P: {var}_true/{var}_pred
    test_pred_consensus_{platform}_{split}.csv   # Regime C: {var}_pred (56 expected scores) + {var}_true(mean)
    test_dist_consensus_{platform}_{split}.npz   # Regime C: (N,56,5) predicted distributions
    train.log
```

Run names:
- Regime P: `{platform}_{split}_dense_{labeller}_fp32`
- Regime C: `{platform}_{split}_consensus_{head}_lam{λ}_fp32`

### CSV schema
- **Regime P** (unchanged): `step, epoch, train/loss, train/lr, train/grad_norm,
  train/true_avg_mse_OVERALL, train/true_avg_mse_{var}..., eval/loss,
  eval/true_avg_mse_OVERALL, eval/r2_OVERALL, eval/true_avg_mse_{var}, eval/r2_{var}`.
- **Regime C** (added keys): `train/ce, train/mse_expect, train/loss, train/lr,
  train/grad_norm, train/true_avg_mse_OVERALL, train/true_avg_mse_{var}..., eval/ce,
  eval/kl, eval/mean_mse_OVERALL, eval/r2_OVERALL, eval/argmax_acc_OVERALL,
  eval/r2_{var}, eval/mse_{var}, eval/kl_{var}`.

### W&B
- project `56-dims-regression` (entity as configured); one run per training job, name = `run_name`.
- log the same keys as the CSV, plus the λ/head config; `--no_wandb` to disable.

### Checkpoints
- `best_model.pt` = lowest validation loss; `checkpoint_epoch_{1..4}.pt` each epoch.
- Saved under the run dir on NFS (never in the repo).

---

## 5. λ selection protocol (Reddit-only sweep)

1. Train soft with λ ∈ {0.0, 0.5, 1.0} on Reddit stratified.
2. `select_lambda.py` applies: default **λ=0**; adopt λ=0.5/1.0 only if mean val R² improves by
   >0.005 **and** val KL worsens by ≤5 %; ties → λ=0.
3. Write `lambda_selection.csv`; use the chosen λ for the Bluesky consensus run.
4. Report all three in the appendix.

---

## 6. Metrics

- **Primary (Regime C):** per-variable R²/MSE/MAE/Pearson of `ŝ_v` vs the empirical mean.
- **Secondary:** KL / soft-CE of `y_v` vs `p_v`; argmax accuracy vs plurality; ordinal QWK.
- **Bridge (`--bridge`):** `R²(ŝ_v, L_v)` for each labeller `L` vs the dedicated Regime-P model
  on the same `L_v`; plus per-variable scatter of R² vs agreement (sd/α).
- Reminder: aggregate R² is not comparable to per-labeller R² (variance shrinks); report separately.

---

## 7. Confirmations (resolved)

- [x] soft distribution → expectation = 56 predictions
- [x] flat 5-way primary; two-part ablation
- [x] λ ∈ {0,0.5,1.0}, default 0; sweep Reddit-only
- [x] per-labeller kept as comparison (bridge), on **both** platforms
- [x] `build_consensus_targets.py` **persists** the soft targets to `.npz`
- [x] GPUs are shared / sometimes only 1 free → the launcher runs with however many slots exist

## 8. Code (implemented)

**New folder:** `run_script_predict_ground_truth_no_labellers/`

| file | role |
|---|---|
| `common.py` | constants + `soft_from_scores`, `GRID` |
| `build_consensus_targets.py` | `consensus_targets_{platform}_{split}.npz` (+ per-var summary CSV) |
| `train_consensus.py` | one classifier, `--head {soft,twopart,scalar}`, `--lam` |
| `select_lambda.py` | applies the λ rule → `lambda_selection.csv` |
| `aggregate_consensus.py` | metrics + `--bridge` |
| `base_baselines_consensus.py` | Mean / BoW / TF-IDF vs the mean |
| `launch_consensus.sh` | shared-GPU queue |

**Unchanged:** `run_scripts_5labellers/` (per-labeller Regime P). Only additive changes were made
elsewhere; Regime P scripts are untouched.

## 9. CSV / logging notes

- Schema matches the lab's exactly: `step, epoch, train/loss, train/lr, train/grad_norm,
  train/true_avg_mse_OVERALL, train/true_avg_mse_{56}, eval/loss, eval/true_avg_mse_OVERALL,
  eval/r2_OVERALL, (eval/true_avg_mse_{v}, eval/r2_{v})×56`, plus distributional keys
  `train/ce, train/mse_expect, eval/ce, eval/kl, eval/argmax_acc_OVERALL`.
- Variable names contain **U+2212** (`D3−`). The `D3âˆ’` seen in the terminal is Latin-1 mojibake;
  files are written and must be read as **UTF-8**.
- Artefacts on `/data/nfs/larry/runs_time/56_dims_reditts/{run_name}/`: `config.json`,
  `best_model.pt`, `checkpoint_epoch_{1..4}.pt`, `thesis_cache_{run_name}.csv`,
  `test_pred_consensus_*.csv`, `test_dist_consensus_*.npz`, `train.log`.
- W&B project `56-dims-regression`, run `{platform}_{split}_consensus_{head}_lam{λ}_fp32`.

## 10. Run matrix (unchanged)

Regime C: Reddit λ-sweep + twopart (4 runs), Bluesky chosen λ + twopart (2 runs).
Regime P: 5 labellers × 2 platforms. ≈82 h serial; scales with free GPUs.
