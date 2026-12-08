# Results log — consensus (Regime C)

Running record of what has been produced, with interpretations. Update as runs land.

## Environment
- Data/targets/caches live on shared NFS: `/data/nfs/larry/runs_time/56_dims_reditts/`.
- Two servers used (artemis, callisto); both see the NFS. callisto uses a `uv` venv (Python 3.12,
  torch 2.15 + CUDA 13.2, transformers 5.24.1). `wandb login` required per server (logged in as
  `niyimoluga85` on `api.forge.coreweave.com`).
- Launcher GPU-selection bug fixed: `nvidia-smi … | awk -F', ' …` (was returning `1,` with a
  trailing comma). Both launchers patched; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` added.

## 1. Soft targets built
- `consensus_targets_reddit_stratified.npz` (71,220 rows)
- `consensus_targets_bluesky_author.npz` (451,958 rows)
- `mean_n_models ≈ 4.96–5.00` → missingness negligible; no imputation needed.
- Zero-rates and mean entropy vary widely by construct (e.g. Reddit `I9` zero-rate 0.81 / entropy 0.11;
  `I3+` zero-rate 0.04 / entropy 0.81). Expected for rare vs common behaviours.

## 2. Baselines — consensus vs per-labeller (important)

| platform | baseline | per-labeller mean R² | **consensus** mean R² |
|---|---|---:|---:|
| Bluesky | Mean | ≈ 0.00 | −0.0003 |
| Bluesky | BoW+Ridge | 0.001–0.115 | **0.3002** |
| Bluesky | TF-IDF+Ridge | 0.081–0.191 | **0.2994** |
| Reddit | Mean | ≈ 0.00 | −0.0002 |
| Reddit | BoW+Ridge (l2-normalised) | n/a (raw counts gave −1.4) | **0.2489** |
| Reddit | TF-IDF+Ridge | 0.049–0.184 | **0.2606** |

**Caveat (pre-registered):** the consensus R² is **not comparable** to the per-labeller R².
Averaging 5 labellers shrinks target variance, so lexical baselines jump from ~0.05–0.19 to
~0.25–0.30 **for free**. Report the two regimes separately; use the per-labeller bridge for
like-for-like comparison.

**Reddit BoW fix:** raw counts on long Reddit docs + `Ridge(alpha=1)` gave R² ≈ −1.4; l2-normalising
the BoW matrix restores it to ~0.25. (Apply the same one-liner to the per-labeller baseline for parity
if BoW is reported there.)

## 3. Sanity run (mini, `--limit 1000`, batch 4, 1 epoch, soft λ=0)
```
train 828 | val 90 | test 82 | 207 steps
step  50 | val R2 -9.76 | KL 0.8780 | argmax 0.646
step 100 | val R2 -5.07 | KL 0.6647 | argmax 0.761
step 150 | val R2 -3.30 | KL 0.5867 | argmax 0.813
step 200 | val R2 -2.99 | KL 0.5740 | argmax 0.813
```
Interpretation: loop is correct — loss finite, **KL falls**, **argmax accuracy rises**. Negative R² is
expected with 828 training rows / 1 epoch; not a bug. Test predictions + distributions saved.

## 4. Reddit consensus — final results

λ sweep on validation (soft head):

| λ | val R² | val KL | selected |
|---:|---:|---:|:--:|
| **0.0** | **0.6113** | **0.2423** | ✅ |
| 0.5 | 0.6058 | 0.2434 | |
| 1.0 | 0.6036 | 0.2441 | |

λ = 0 wins on both R² and KL — exactly as the proper-scoring-rule argument predicted.

Test metrics (Reddit stratified, best checkpoint, 7,122 test rows):

| head | Mean R² | MSE | MAE | Pearson | KL | argmax acc | QWK |
|---|---:|---:|---:|---:|---:|---:|---:|
| **soft λ=0.0** | **0.6150** | **0.0086** | **0.0609** | **0.7818** | **0.2418** | 0.8848 | **0.7506** |
| twopart λ=0.0 | −0.0617 | 0.0289 | 0.1301 | −0.0036 | 0.4143 | 0.8369 | 0.2627 |

Interpretation:
- **Soft head ≫ lexical baselines** (consensus TF-IDF 0.261, BoW 0.249) → the classifier adds real signal.
- Val R² (0.611) ≈ test R² (0.615) → no overfitting; generalises.
- **Two-part head collapsed** (R² < 0). The factorised presence×intensity parameterisation is a
  harder optimisation here; the flat 5-way is clearly superior. Treat as a clean negative ablation.
  (Diagnostic worth noting: argmax accuracy 0.84 is inflated by zero-inflation — argmax on the
  combined distribution is dominated by P(0); the flat head's QWK 0.75 vs 0.26 is the real gap.)
- Caveat stands: consensus R² is not comparable to per-labeller R² (variance shrinkage).

## 5. Aggregation filename fix
`aggregate_consensus.py` previously wrote `master_consensus_{platform}_{split}.csv` regardless of
head/λ, so the twopart run overwrote the soft result. Now tagged: `..._{head}_lam{lam}.csv`, and a
`--cross` mode builds `cross_platform_consensus.csv`. Re-run soft to regenerate its tagged files.

## 6. Bluesky consensus — final results

Test metrics (Bluesky author, best checkpoint, 45,399 test rows):

| head | Mean R² | MSE | MAE | Pearson | KL | argmax acc | QWK |
|---|---:|---:|---:|---:|---:|---:|---:|
| **soft λ=0.0** | **0.6591** | **0.0063** | **0.0524** | **0.8100** | **0.2184** | 0.8937 | **0.7945** |
| twopart λ=0.0 | 0.6356 | 0.0067 | 0.0540 | 0.7943 | 0.2227 | 0.8908 | 0.7821 |

## 7. Head ablation: flat soft is seed-invariant, two-part is not

Multi-seed (Reddit stratified, λ=0.0):

| head | seeds | mean R² | std | spread |
|---|---|---:|---:|---:|
| **soft (flat 5-way)** | 42, 2024 | **0.6179** | **0.0029** | 0.6150 / 0.6208 |
| twopart | 42, 123 | 0.2558 | 0.3175 | −0.0617 / 0.5733 |

Bluesky (seed 42): soft 0.6591, twopart 0.6356 — competitive.

**Conclusion:** the flat 5-way head is **higher-performing and seed-invariant** (±0.003); the
two-part presence×intensity head is **highly initialisation-sensitive** (~0.64 R² swing).
Report two-part as mean ± std over seeds; flat head is the robust primary.

Notes:_ seed 7's run predates the `_s{seed}` suffix and lives at `ms/..._fp32`; seed 2024 at
`ms/..._fp32_s2024`. `train_consensus.py --pres_init base` initialises presence bias to base rates
to test whether the twopart sensitivity can be removed.

## 8. Cross-platform (consensus, soft λ=0.0) — descriptive

| metric | Bluesky author | Reddit stratified | Δ (Reddit − Bluesky) |
|---|---:|---:|---:|
| Mean R² | 0.6591 | 0.6150 | −0.0441 |
| Mean MSE | 0.0063 | 0.0086 | +0.0023 |
| Mean MAE | 0.0524 | 0.0609 | +0.0085 |
| Mean Pearson | 0.8100 | 0.7818 | −0.0282 |
| KL | 0.2184 | 0.2418 | +0.0234 |
| QWK | 0.7945 | 0.7506 | −0.0439 |

Bluesky is slightly better on every metric. **Do not read this as “Reddit is harder”**: the two
platforms differ in split, template, text length, label domain, and target variance, and consensus
R² is variance-sensitive. The fair comparison is the per-labeller **bridge**.

### Next
1. Re-copy the tagged `aggregate_consensus.py`; regenerate Reddit + Bluesky **tagged** files for soft & twopart.
2. `aggregate_consensus.py --cross` → `cross_platform_consensus.csv`.
3. Run Regime P (5 labellers × 2 platforms) → `--bridge` on both.
4. Optional: Reddit twopart diagnostic re-run (seed/epochs).
