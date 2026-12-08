# Regime C — recommended plots & analyses

Data available on NFS (`/data/nfs/larry/runs_time/56_dims_reditts/`):
- `consensus_targets_{platform}_{split}.npz` — `p` (N,56,5), `mean`, `plurality`, `n_models`
- `..._summary.csv` — per-var mean, zero_rate, mean_entropy, mean_n_models
- `test_pred_consensus_{platform}_{split}.csv` — `{v}_true` (mean), `{v}_pred` (expectation)
- `test_dist_consensus_{platform}_{split}.npz` — `pred_dist`, `target_dist` (N,56,5)
- `thesis_cache_*.csv` — step logs (train loss, eval R², KL, per-var metrics)
- `baseline_consensus_*.csv`, `per_dimension_consensus_*.csv`, `cross_platform_consensus.csv`

All scripts should **read CSV as UTF-8** (var names contain U+2212 `D3−`).

---

## A. Thesis "core figures" (pick ~8)

| # | Figure | axes / content | inputs |
|---|---|---|---|
| 1 | **Learning curves** | val R² and val KL vs step; soft λ∈{0,.5,1} (Reddit) + soft vs twopart (both) | `thesis_cache_*.csv` |
| 2 | **Model vs baselines** | grouped bars R², QWK, MAE (Mean/BoW/TF-IDF vs soft/twopart) | `baseline_consensus_*`, `master_consensus_*` |
| 3 | **λ sweep** | R² and KL vs λ (line + points); mark λ=0 | `lambda_selection.csv` |
| 4 | **Seed sensitivity** | per-dim R² strip/box, soft vs twopart over seeds 42/123/… — the reliability finding | `per_dimension_consensus_*_s{seed}.csv` |
| 5 | **Per-dimension R² (sorted)** | bar of 56 vars, coloured by zero-rate; annotate easiest/hardest | `per_dimension_consensus_*` |
| 6 | **Learnability vs rarity/disagreement** | scatter R² vs target `zero_rate`; scatter R² vs `mean_entropy` (Spearman ρ) | `per_dimension_*` + `..._summary.csv` |
| 7 | **Soft reliability diagram** | predicted bin prob (x) vs mean target bin prob (y), pooled over 56×5, diagonal ref; ECE inset | `test_dist_*` |
| 8 | **Disagreement preservation** | scatter/hexbin predicted entropy vs target entropy (Pearson ρ); identity line | `test_dist_*` |
| 9 | **Cross-platform** | paired per-dim R² scatter (Reddit vs Bluesky) + identity; ΔR² bar | `per_dimension_*` both platforms |
| 10 | **Presence calibration** | predicted presence rate vs target presence rate per variable (scatter) | `test_dist_*` |

---

## B. Training dynamics
- Train vs eval MSE (overfitting) per run.
- Loss decomposition: `train/ce` and `train/mse_expect` vs step.
- Generalization gap (`eval/loss − train/loss`) vs step.
- Pre-clip gradient norm vs step (stability; the twopart collapse should show here if reproduced).
- LR schedule (cosine) overlay.

## C. Overall performance
- Metric table + bar chart: R², MSE, MAE, Pearson, KL, argmax-acc, QWK (soft λ variants, twopart, baselines).
- **Bootstrap 95% CIs** on mean R² (resample test examples; per platform/head).
- ΔR² vs the strongest baseline (TF-IDF).

## D. Per-dimension analysis
- Sorted per-dim R², MSE, MAE, Pearson (table + bar).
- **R² vs zero-rate** and **R² vs mean entropy** (see core #6) with Spearman ρ and a fitted trend.
- R² vs mean (base rate).
- Per-dimension heatmap (metric × variable) — full matrix.
- Top/bottom 10 easiest/hardest variables.
- Group means by codebook family (reasoning / conflict / epistemic / interaction / democratic preconditions).
- **Stratified R²**: all rows vs rows with `mean>0` vs rows with `mean=0` (zero-inflation effect).

## E. Distributional / calibration (the novel part)
- **Soft reliability diagram** (core #7): pool all (example, variable, bin) predicted probs into bins; y = average target prob; report ECE.
- **Per-variable ECE** bar/heatmap → which constructs are miscalibrated.
- **Per-variable KL** (sorted) from `pred_dist` vs `target_dist`.
- **Predicted vs target distribution** overlays for ~6 representative variables (rare/zero-heavy, mid, frequent).
- **Predicted vs target entropy** (core #8) + per-variable correlation.
- **Presence-rate calibration** (core #10) and, conditional on presence, intensity-distribution calibration.
- Argmax accuracy and QWK per variable (note argmax-acc is inflated by zero-inflation; QWK is the honest ordinal metric).

## F. Cross-platform (descriptive)
- Paired per-dim R² scatter + identity line; label large-Δ outliers.
- ΔR² (Reddit − Bluesky) sorted bar with mean line.
- Bland–Altman: ΔR² vs mean R² per dimension.
- Zero-rate / entropy vs R² scatter coloured by platform.
- Metric bar chart (R², QWK, KL, MAE).
- **Caveat banner**: platforms differ in split/template/length/domain and consensus R² is variance-sensitive → descriptive only.

## G. Error / qualitative analysis
- Residual-vs-predicted (heteroscedasticity, systematic bias).
- Worst-N test examples: true mean vs predicted, target distribution, text snippet.
- Per-family error breakdown.
- High-disagreement examples where the model predicts the majority vs the mean.

## H. Reliability (ablation story)
- **Seed sensitivity** (core #4): per-dim R² across seeds, soft vs twopart.
- `--pres_init base` vs default for twopart (does the fix remove the spread?).
- Optionally: multi-seed mean ± std table.

---

## Practical notes
- Prefer **QWK/MAE** over argmax-accuracy for ordinal quality; report both but flag the zero-inflation inflation.
- Always report the **consensus vs per-labeller** caveat; never mix the two R² regimes.
- For many per-dimension tests, apply **FDR/Bonferroni** if you report p-values.
- Suggested output dir: `/data/nfs/larry/runs_time/56_dims_reditts/analysis/figs/`.
- One script (`plot_consensus.py`) can generate A–H from the artifacts above; each figure a function, `--platform`, `--split`, `--head`, `--lam`, `--out`.

## Minimal set if time is short
1 (learning curves), 2 (vs baselines), 4 (seed sensitivity), 5 (per-dim R²), 6 (R² vs zero-rate/entropy),
7 (soft reliability), 8 (entropy preservation), 9 (cross-platform). That covers model quality, the
distributional claim, learnability, and the reliability ablation.
