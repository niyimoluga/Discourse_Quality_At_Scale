# run_script_predict_ground_truth_no_labellers

**One classifier** that predicts the aggregated ground truth: 56 variables, no per-labeller
outputs. The target is a **soft 5-bin distribution** per variable; the reported prediction is
its **expectation** (56 scores). Disagreement is preserved during training.

Companion folder: `run_scripts_5labellers/` (the per-labeller Task A models used as the
comparison / bridge). The tokenised caches are shared.

## Files

| file | role |
|---|---|
| `common.py` | constants + soft-target helper (`soft_from_scores`), GRID |
| `build_consensus_targets.py` | soft targets → `consensus_targets_{platform}_{split}.npz` |
| `train_consensus.py` | trainer (`--head soft\|twopart\|scalar`, `--lam`) |
| `select_lambda.py` | applies the pre-registered λ rule (Reddit sweep) |
| `aggregate_consensus.py` | R²/MSE/MAE/Pearson vs mean + KL/argmax/QWK + `--bridge` |
| `base_baselines_consensus.py` | Mean / BoW+Ridge / TF-IDF+Ridge vs the mean |
| `launch_consensus.sh` | shared-GPU queue |
| `plot_consensus.py` | analysis figures (see `ANALYSIS_PLOTS.md`); needs `uv pip install matplotlib` |

## Plots

```bash
uv pip install matplotlib   # callisto venv lacks it
python plot_consensus.py --platform reddit  --split stratified --head soft --lam 0.0
python plot_consensus.py --platform bluesky --split author     --head soft --lam 0.0
python plot_consensus.py --figs cross
```
Default output dir: `/home/larry/56_dims_reditts/plots_regime_c` (override with `--out`).
Figures: learning curves, vs baselines, λ sweep, seed sensitivity, per-dim R², R² vs rarity/entropy,
soft reliability, entropy preservation, presence calibration, cross-platform, train-vs-eval, family means.

## Prerequisites

The input caches must exist (built by the other folder, reused here):

```bash
export RUN_ROOT=/data/nfs/larry/runs_time/56_dims_reditts
export CACHE_ROOT=$RUN_ROOT/tokenized_cache
export REDDIT_PARQUET=$(find /data/nfs/larry/hf_cache/hub -name 'reddit-political-discourse-quality-v2.parquet' | head -1)
export BLUESKY_PARQUET=$(find /data/nfs/larry/hf_cache/hub -name 'bluesky-discourse-quality.parquet' | head -1)
export BLUESKY_SPLITS=/path/to/bluesky/codes/splits_author_temporal.parquet
export BLUESKY_LANG=/path/to/bluesky/codes/phase1_language_flags.parquet
export REDDIT_SPLITS=reddit_splits.parquet   # from run_scripts_5labellers/make_reddit_splits.py
```

## Order of operations

```bash
# 1. soft targets (CPU)
python build_consensus_targets.py --platform reddit  --split stratified --parquet "$REDDIT_PARQUET"  --splits "$REDDIT_SPLITS"
python build_consensus_targets.py --platform bluesky --split author     --parquet "$BLUESKY_PARQUET" --splits "$BLUESKY_SPLITS"

# 2. baselines (CPU)
python base_baselines_consensus.py --platform reddit  --split stratified --parquet "$REDDIT_PARQUET"  --splits "$REDDIT_SPLITS"

# 3. lambda sweep on Reddit (GPU) — soft 0/0.5/1.0 + twopart
MODE=reddit ./launch_consensus.sh

# 4. pick lambda
python select_lambda.py

# 5. Bluesky with the chosen lambda
LAM=0.5 MODE=bluesky ./launch_consensus.sh
#   (or single job: CUDA_VISIBLE_DEVICES=0 python train_consensus.py --platform bluesky --split author --head soft --lam 0.5)

# 6. aggregate + bridge
python aggregate_consensus.py --platform reddit  --split stratified --head soft --lam 0.5
python aggregate_consensus.py --platform bluesky --split author     --head soft --lam 0.5
python aggregate_consensus.py --platform bluesky --split author     --head soft --lam 0.5 --bridge
```

## Heads / loss

- `soft` (primary): `256 → 56×5` → softmax per variable → `ŝ = Σ grid·y`.
- `twopart`: presence (56) + intensity (56×4); `P(0)=1−p̂`, `P(v_k)=p̂·q̂_k`; intensity loss masked when all-zero.
- `scalar` (fallback): `256 → 56` + sigmoid, MSE to the mean.
- Loss: `soft CE + λ·MSE(expectation)` (twopart: BCE + soft CE). Default **λ = 0**.

## Outputs (per run), on `/data/nfs/larry/runs_time/56_dims_reditts/{run_name}/`

```
config.json
best_model.pt                    # lowest validation MSE (mean over variables)
checkpoint_epoch_{1..4}.pt
thesis_cache_{run_name}.csv      # full lab schema + distributional keys
test_pred_consensus_{platform}_{split}.csv   # {v}_true (mean) / {v}_pred (expectation)
test_dist_consensus_{platform}_{split}.npz   # predicted + target distributions (N,56,5)
```

- **CSV columns** match the lab schema exactly:
  `step, epoch, train/loss, train/lr, train/grad_norm, train/true_avg_mse_OVERALL, train/true_avg_mse_{56},`
  then `eval/loss, eval/true_avg_mse_OVERALL, eval/r2_OVERALL, (eval/true_avg_mse_{v}, eval/r2_{v})×56`,
  plus `train/ce, train/mse_expect, eval/ce, eval/kl, eval/argmax_acc_OVERALL`.
- Variable names contain **U+2212** (`D3−`). Read the CSVs as **UTF-8**; the `D3âˆ’` you saw is
  just Latin-1 mojibake and not in the file.
- **W&B**: project `56-dims-regression`, run `{platform}_{split}_consensus_{head}_lam{λ}_fp32`.
  Disable with `--no_wandb`.

## Notes

- `common.py` mirrors `run_scripts_5labellers/common.py`; keep `VAR_IDS`/`LABELLERS` in sync.
- λ is chosen on Reddit only and reused for Bluesky (`select_lambda.py` writes `lambda_selection.csv`).
- Aggregate R² is **not** comparable to per-labeller R² (target variance differs); use the bridge.
- Caches are shared with the per-labeller pipeline; don't rebuild them here.
