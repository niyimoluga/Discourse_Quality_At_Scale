# Regime MoE — final results log

## Aggregated thesis table

| Platform | Architecture | seeds | all-seed R² (mean ± sd) | median R² | converged (val R²>0.5) |
|---|---|---:|---|---:|---|
| Reddit | Flat Soft (Regime C) | 2 | 0.6179 ± 0.0029 | 0.6179 | 0.6179 ± 0.0029 (2/2) |
| Reddit | Two-Part (Regime C) | 2 | 0.2558 ± 0.3175 | 0.2558 | 0.5733 (1/2) |
| Reddit | MMoE (1-layer) | 3 | 0.4218 ± 0.3007 | 0.6343 | 0.6344 ± 0.0001 (2/3) |
| Reddit | CGC (1-layer) | 3 | 0.5055 ± 0.1894 | 0.6383 | 0.6394 ± 0.0011 (2/3) |
| Reddit | PLE (2-layer) | 1 | 0.6053 | 0.6053 | — |
| Bluesky | Flat Soft (Regime C) | 3 | 0.6605 ± 0.0010 | 0.6612 | 0.6605 ± 0.0010 (3/3) |
| Bluesky | Two-Part (Regime C) | 3 | 0.6357 ± 0.0001 | 0.6356 | 0.6357 ± 0.0001 (3/3) |
| Bluesky | MMoE (1-layer) | 3 | 0.6692 ± 0.0041 | 0.6716 | 0.6692 ± 0.0041 (3/3) |
| Bluesky | CGC (1-layer) | 3 | 0.6715 ± 0.0059 | 0.6752 | 0.6715 ± 0.0059 (3/3) |
| Bluesky | PLE (2-layer) | 1 | 0.6593 | 0.6593 | — |

Per-seed values:
- Reddit CGC: 0.2376 / 0.6383 / 0.6405 · Reddit MMoE: 0.6345 / 0.6343 / −0.0035
- Reddit flat: 0.6150 / 0.6208 · Reddit Two-Part: −0.0617 / 0.5733 · Reddit PLE: 0.6053
- Bluesky CGC: 0.6761 / 0.6632 / 0.6752 · Bluesky MMoE: 0.6716 / 0.6634 / 0.6726
- Bluesky flat: **0.6591 / 0.6612 / 0.6613** · Bluesky Two-Part: 0.6356 / 0.6356 / 0.6358 · Bluesky PLE: 0.6593

## The final story (two platforms, opposite regimes)

1. **Large corpus (Bluesky, 360k): MoE is stable and better.**
   CGC **0.6715 ± 0.006** (median 0.6752), MMoE **0.6692 ± 0.004** (median 0.6716) — both beat flat
   soft (**0.6605 ± 0.0010**, 3 seeds) with **no collapses in 3/3 seeds**. Gain ≈ **+0.009 to +0.011 R²**.
2. **Small corpus (Reddit, 57k): MoE has a higher median but is unstable.**
   CGC median 0.6383, MMoE median 0.6343 (vs flat 0.6179) — but **1/3 seeds collapses** each
   (CGC 0.2376, MMoE −0.0035). Flat soft is seed-invariant (0.6179 ± 0.0029).
3. **PLE adds nothing** on either platform (0.6053 Reddit, 0.6593 Bluesky ≈ flat).
4. **Two named failure modes** (see below), both absent from the flat head.

**Design recommendation:** on small corpora prefer the flat head or a gated MoE with
validation-based multi-seed selection (or a frozen-backbone warmup); on large corpora MoE is safe
and better; progressive PLE is not worth its depth here.

## Failure signatures
| run | signature | evidence |
|---|---|---|
| CGC s42 (Reddit, 0.2376) | **shared-expert abandonment** — task gates stop using the 4 shared experts (shared ≈0.0285, private ≈0.2215) | `gate_utilization.csv` |
| MMoE s2024 (Reddit, −0.0035) | **backbone collapse to mean predictor** — val R² ≈ −0.003 from step 500, diverges to −0.69; Pearson ≈ 0; gate entropy healthy (~1.99) → not a gate collapse | cache + gate entropy |
| (Regime C) twopart s42 (Reddit, −0.0617) | same backbone-collapse signature | Regime C log |

## Caveats before the write-up
- **Bluesky flat soft and PLE are single-seed** (0.6591 / 0.6593). The "MoE > flat" claim on Bluesky
  should be backed by **2 more flat-soft seeds** (and ideally PLE) for symmetry. On Reddit, flat soft
  has 2 seeds (add seed 7 for 3).
- Reddit all-seed mean±sd is dominated by the collapse → **report the median** as the headline and the
  spread as the finding. Define the convergence criterion (val R² > 0.5) a priori.
- The "gradient scrambling" mechanism is a **hypothesis** — support it with a representation-collapse
  diagnostic (pooled-[CLS] variance/effective-rank over training) and/or a frozen-backbone-warmup
  intervention.
- Consensus-regime R² only — not comparable to per-labeller R².

## Next
1. **Bluesky flat-soft seeds 123/2024** (+ PLE if time) → close the last asymmetry.
2. Reddit flat-soft seed 7.
3. (Optional) `--freeze_backbone_steps` intervention → show collapses are preventable.
4. Seed-stability figure + final aggregated table for the supervisor.

## Artifacts
- `/data/nfs/larry/runs_time/56_dims_reditts/plots_regime_moe/`
  (`00_moe_summary_table_final.*`, `00_moe_aggregated_summary.*`, `gate_plots_*/`).
