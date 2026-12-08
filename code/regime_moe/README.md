# Regime MoE — mixture-of-experts heads on the consensus ground truth

Goal: add **MMoE / CGC / PLE** heads on top of DeBERTa for the **consensus soft-distribution**
target, and compare them to the flat soft head from Regime C.

- **Target (unchanged from Regime C):** 56 variables, each a **soft 5-bin distribution** over
  `[0.0, 0.25, 0.5, 0.75, 1.0]`; per-variable softmax; loss = soft CE (λ_MSE = 0 was optimal).
- **Tasks (for the MoE routing):** the **5 codebook families** —
  reasoning · conflict/identity · epistemic · interaction · democratic preconditions.
- **Harness (identical to Regime C):** DeBERTa-v3-large, fp32 + TF32, batch 8, AdamW 2e-5 /
  wd 0.01, cosine, clip 1.0, 4 epochs, seed 42, soft-CE target, same splits, same artifacts
  (CSV + W&B + `best_model.pt` / `checkpoint_epoch_*` on NFS).

## Run matrix (simple)

| run | head | platform | compare against |
|---|---|---|---|
| **M1** | PLE (2 extraction layers, 5 tasks) | Bluesky author | flat soft = **0.659** |
| **M2** | PLE (2 extraction layers, 5 tasks) | Reddit stratified | flat soft = **0.618** |
| **C1** | MMoE (control) | Bluesky author | PLE / flat soft |
| **C2** | CGC (1 layer, control) | Bluesky author | PLE / flat soft |

M1 and M2 are the **same model on different data** (Bluesky vs Reddit) — not a repeat.
C1/C2 are the MoE-family controls (run on Bluesky; add Reddit versions only if useful).

**4 core runs.** Optional extras: MMoE/CGC on Reddit, or PLE with hostility/deliberation (2 tasks).

## Seeds protocol
- Default **1 seed (42)** per run — fast first pass.
- If a head is **erratic or fails woefully**, run seeds **42 / 123 / 2024** and report **mean ± std**
  (exactly what we did for Regime C's twopart vs soft). No wasted compute otherwise.

## Metrics & plots
Same as Regime C (R² / MSE / MAE / Pearson / KL / QWK_mode / QWK_rounded) **plus** the MoE-specific
extras:
- **gate entropy** over training (collapse detector),
- **expert utilization** per family (interpretability).

## Design notes
- Add a **load-balancing auxiliary loss** (GShard/Switch/ST-MoE-style) — MoE heads collapse otherwise
  (we hit this before on the Reddit 8D PLE run).
- **Base-rate init** for gate biases (Regime C's two-part lesson: init sensitivity is real).
- Keep experts small: width 256, 4 shared + 2–4 task-specific per layer, 1–2 layers.
- Data caution: PLE is data-hungry; expect better results on **Bluesky (360k)** than **Reddit (57k)**.

See `MOE_EXPLAINED.md` for the MMoE/CGC/PLE primer.

## Usage

Reuses the tokenised caches + consensus targets from Regime C (no re-prep):

```bash
cd ~/56_dims_reditts/codes/regime_MoE
source ~/56_dims_reditts/.venv/bin/activate
uv pip install matplotlib            # for plots (if not already)
export RUN_ROOT=/data/nfs/larry/runs_time/56_dims_reditts
export CACHE_ROOT=$RUN_ROOT/tokenized_cache
export HF_HOME=/data/nfs/larry/hf_cache
export PYTHON=$(which python)

# fast sanity (1 epoch, small subset)
CUDA_VISIBLE_DEVICES=0 python train_moe.py --platform reddit --split stratified --head ple --tasks families \
  --cache_dir "$CACHE_ROOT/reddit_stratified" --limit 2000 --epochs 1 --no_wandb --log_steps 10 --eval_steps 50

# full runs (M1 PLE/Bluesky, M2 PLE/Reddit, C1 MMoE/Bluesky, C2 CGC/Bluesky)
CUDA_VISIBLE_DEVICES=0 python train_moe.py --platform bluesky --split author     --head ple  --tasks families
CUDA_VISIBLE_DEVICES=1 python train_moe.py --platform reddit  --split stratified --head ple  --tasks families
CUDA_VISIBLE_DEVICES=2 python train_moe.py --platform bluesky --split author     --head mmoe --tasks families
CUDA_VISIBLE_DEVICES=3 python train_moe.py --platform bluesky --split author     --head cgc  --tasks families
```

Key flags: `--head {mmoe,cgc,ple}` · `--tasks families|custom --task_map j.json` ·
`--n_shared --n_task --n_experts --n_layers --hidden` · `--balance_weight` · `--lam` (expectation MSE;
0.0 recommended, as Regime C) · `--seed`.

Outputs per run in `{platform}_{split}_moe_{head}_{tasks}_fp32[ _s{seed} ]/`:
`config.json`, `best_model.pt`, `checkpoint_epoch_*.pt`, `thesis_cache_{run}.csv`,
`test_pred_consensus_{platform}_{split}.csv`, `test_dist_consensus_{platform}_{split}.npz`,
`gate_utilization.csv`.

> **Plotting/aggregation:** the test files keep the Regime C names, but the run folder differs
> (`..._moe_...`), so pass `--run_dir` to the Regime C scripts (no code duplication):
> ```bash
> python ../run_script_predict_ground_truth_no_labellers/aggregate_consensus.py \
>   --platform bluesky --split author --run_dir "$RUN_ROOT/bluesky_author_moe_ple_families_fp32" \
>   --out_tag moe_ple
> python ../run_script_predict_ground_truth_no_labellers/plot_consensus.py \
>   --platform bluesky --split author --run_dir "$RUN_ROOT/bluesky_author_moe_ple_families_fp32" \
>   --figs learning baselines perdim rarity reliability entropy presence family traineval
> ```
> MoE-specific figures (expert specialisation + gate entropy):
> ```bash
> python plot_gate_utilization.py --run_dir "$RUN_ROOT/bluesky_author_moe_ple_families_fp32"
> ```
> (`--run_dir` is per-run; the cross-platform figure is for the Regime C runs only.)

## MoE-specific extras to read in the logs
- `train/balance`, `eval/balance` — load-balancing loss (should stay small; rising = collapse risk).
- `eval/gate_entropy` — mean gate entropy (near `log(n_experts)` is healthy; low = collapse).
- `gate_utilization.csv` — mean gate weight per expert; plot per task to see specialisation.

## Summary figures, speaker notes, and slides

```bash
uv pip install matplotlib python-pptx
python plot_moe_summary.py            # cross-regime figures + SPEAKER_NOTES.md
python make_moe_pptx.py               # -> <OUT>/Regime_MoE_summary.pptx
```

`plot_moe_summary.py` includes **Regime C (Flat Soft, Two-Part)** and **Regime MoE (MMoE/CGC/PLE)**
by default (`--only_moe` to restrict). It writes:
- `01_seed_stability.png` — per-seed points + median, collapsed seeds in red (the key slide)
- `02_architecture_bars.png` — median R² with all-seed sd
- `03_summary_table.png/.csv` — aggregated table (median, mean±sd, converged count)
- `per_seed_r2.csv`, `SPEAKER_NOTES.md`

`make_moe_pptx.py` builds a `.pptx` from the same data with **speaker notes on every slide**
(title · setup · results table · seed stability · architecture bars · failure modes · recommendation · caveats).
Edit `DEFAULT_RUNS` in `plot_moe_summary.py` (or pass `--config`) if your run-dir layout changes.
