# 14 — Script contract & design (agree before coding)

Locked: fp32 storage, **TF32 on**, batch 8, 4 epochs, AdamW 2e-5 / wd 0.01, cosine,
clip 1.0, seed 42 + cudnn.deterministic, log 50 / eval 500, best_model.pt by val loss,
Task A masked MSE. Identical training loop for both platforms.

## Component map

| Script | Purpose | Runs on |
|---|---|---|
| `make_reddit_splits.py` | English filter, build `(subreddit, year)` stratified + subreddit-grouped splits, exclude reserved holdout → `reddit_splits.parquet` | CPU |
| `base_baselines.py` | Mean / BoW+Ridge / TF-IDF+Ridge (per labeller, per split) → `baseline_results_{platform}_{split}.csv` | CPU |
| `pretokenize.py` | Build the tokenised input cache for one `(platform, split)` | CPU (fast) |
| `train_dense_fp32.py` | Train the Dense Task A model for one `(platform, split, labeller)` | GPU |
| `aggregate_dense.py` | Test metrics (sklearn R²/MSE/MAE/Pearson), per-dim + mean, cross-platform tables | CPU |

## Why one training script (not phase3/phase4)

`--platform {bluesky,reddit}` switches only:
- which dataset/split parquet is read,
- which template/truncation is used,
- output naming.

Everything else (model, head, loss, optimizer, scheduler, AMP-off, clip, seed, cadence,
checkpoints, W&B, CSV) is shared code → the "identical except template and split" claim
is enforced by construction, not by copy-paste discipline.

## Pre-tokenisation cache

One cache per `(platform, split)`; **shared by all 5 labellers**.

| platform | split | cache dir | labellers |
|---|---|---|---|
| bluesky | author | `.../tokenized_cache/bluesky_author/` | 5 |
| reddit | stratified | `.../tokenized_cache/reddit_stratified/` | 5 |
| reddit | subreddit_grouped | `.../tokenized_cache/reddit_subreddit_grouped/` | 5 |

Cache contents (a `datasets.Dataset` saved with `save_to_disk`):
- `row_id` (int) — index into the raw parquet, used to align labels,
- `input_ids` (list[int]) — variable length, no padding,
- `attention_mask` (list[int]).

No labels in the cache. At train time, labels are read from the raw parquet by `row_id`
for the requested labeller (`{var}__{labeller}`). **The training script asserts that the
cache's `row_id` matches the label frame's index** to prevent silent misalignment.

Why disk cache: shared across labellers, survives crashes, ~1–2 min to build.

## Splits

- **Bluesky**: existing author-DID split (`splits_author_temporal.parquet`, `split_author`).
- **Reddit primary**: `(subreddit, year)` stratified 80/10/10 on the 71,220 English rows.
- **Reddit robustness**: subreddit-grouped 80/10/10, greedy bin-packed by comment count.
- Reserved 2,570-comment / 19-subreddit holdout excluded from all.

## Run outputs (per labeller)

In `BASE_DIR = /data/nfs/larry/runs_time/56_dims_reditts/`:

```
{platform}_{split}_task_A_{labeller}_fp32/
├── config.json                 # vars(args) + precision flags + git commit
├── best_model.pt               # lowest validation loss
├── checkpoint_epoch_{1..4}.pt
├── thesis_cache_{run_name}.csv # step-level train/eval logs (same schema as existing)
├── test_predictions_{platform}_{split}.csv   # {var}_true/{var}_pred for the 56 dims
└── train.log                   # stdout/stderr (optional)
```

W&B: keep the existing entity/project (`...universty-of-technology-graz` / `56-dims-regression`),
run name `{platform}_{split}_dense_{labeller}_fp32`, config = same as `config.json`.

Large files live on NFS (`/data/nfs/larry/runs_time/...`), not in the repo — matches your
current convention.

## Aggregation

`aggregate_dense.py` reads `test_predictions_*.csv` and computes, per dimension then
averaged (identical to the Bluesky pipeline):
- R² via `sklearn.r2_score`
- MSE, MAE, Pearson r

Outputs:
- `master_{platform}_{split}.csv` (per labeller),
- `cross_platform_master.csv` (Reddit stratified vs Bluesky author, per labeller + per dimension),
- `per_dimension_test_metrics.csv`.

## Answers locked

1. **One unified `train_dense_fp32.py`**, differentiated at the terminal. ✅
2. **Pre-tokenise both platforms** (Bluesky and Reddit). ✅
3. → see clarification below.
4. → see clarification below.
5. Do **not** include the old fp16 results in the aggregation. ✅
6. GPUs are **shared at work** → assume 1 job/GPU and a variable number of free slots; jobs queue as slots free.
7. Cache on NFS at `/data/nfs/larry/runs_time/56_dims_reditts/tokenized_cache/`. ✅

## Clarification — "runs", "stratified", "grouped"

A **run** = one `(platform, split, labeller)` training job.

| platform | split | labellers | runs |
|---|---|---|---:|
| Bluesky | `author` | 5 | **5** |
| Reddit | `stratified` (primary) | 5 | **5** |
| Reddit | `subreddit_grouped` (robustness) | 5 | **5** |

So "10 runs" meant Reddit × 2 splits × 5 labellers. If time is tight you can do the 5 stratified Reddit runs first and add the grouped ones later — they are independent jobs.

- **`stratified`** = comment-level 80/10/10 on the 71,220 English rows, stratified by `(subreddit, year)` so train/val/test share community + time composition. Unseen *comments*, same communities → closest match to Bluesky's author split. **This is the cross-platform-comparable split.**
- **`subreddit_grouped`** = whole subreddits go to one split; test = **unseen communities**. Harder; tests cross-community generalization. This is the robustness check only.

## Clarification — Bluesky temporal test (question 4)

The temporal split is **not** a separate training run. In the old Task A, the model trains **once** on the author split and is then evaluated on two test sets (author-test and temporal-test), producing two prediction CSVs.

Unifying the script does not remove this — it would simply be an option, e.g. `--test_sets author,temporal`.

**Recommendation:** for the fp32 rerun, evaluate **author-test only** (one test set per platform, matches Reddit). Add the temporal test later only if you want a Bluesky robustness check.

## Shared-GPU scheduling

- **1 job per GPU** (L40S ~45–49 GB; peak reserved ~34–37 GB).
- `slots = number of free GPUs` at launch time.
- The launcher checks `nvidia-smi`, skips busy GPUs, and runs the job queue as slots free.
- With 2 free slots: Bluesky → 3 waves ≈ 26.5 h; Reddit → 3 waves ≈ 6.7 h. More free slots → proportionally less.

## Two remaining decisions

1. **Reddit**: `stratified` only (5 runs), or `stratified` **+** `subreddit_grouped` (10 runs)?
2. **Bluesky temporal test**: author only (recommended), or author **+** temporal?

Answer those two and I'll generate all five scripts.
