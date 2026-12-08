# Speaker notes — Regime C + Regime MoE

**Framing.** One classifier predicts the consensus discourse quality (56 variables) as a
soft 5-bin distribution; we compare the flat head against two-part and MoE heads.

## Slide 1 — Setup
- Target: 56 variables, soft distribution over {0, .25, .5, .75, 1}; per-variable softmax.
- Regime C: Flat Soft (primary) and Two-Part (ablation). Regime MoE: MMoE / CGC / PLE, tasks = 5 codebook families.
- Same harness everywhere (DeBERTa-v3-large, fp32+TF32, batch 8, 4 epochs).

## Slide 2 — Aggregated results (median, all-seed sd, convergence)
- **Reddit:**
  - Flat Soft: 0.618 (median; all-seed 0.618±0.003; 2/2 converged)
  - Two-Part: 0.256 (median; all-seed 0.256±0.318; 1/2 converged)
  - MMoE: 0.634 (median; all-seed 0.422±0.301; 2/3 converged)
  - CGC: 0.638 (median; all-seed 0.505±0.189; 2/3 converged)
  - PLE: 0.605 (median; all-seed 0.605±0.000; 1/1 converged)
- **Bluesky:**
  - Flat Soft: 0.659 (median; all-seed 0.659±0.000; 1/1 converged)
  - Two-Part: 0.636 (median; all-seed 0.636±0.000; 1/1 converged)
  - MMoE: 0.672 (median; all-seed 0.669±0.004; 3/3 converged)
  - CGC: 0.675 (median; all-seed 0.671±0.006; 3/3 converged)
  - PLE: 0.659 (median; all-seed 0.659±0.000; 1/1 converged)

## Slide 3 — The two-regime story
- **Bluesky (360k):** gated MoE is *stable* (3/3 seeds) and above the flat head — safe to use.
- **Reddit (57k):** gated MoE raises the *median* but **1/3 seeds collapses**; the flat head is
  seed-invariant (±0.003). So on small corpora, pair MoE with multi-seed selection.
- **PLE (2-layer progressive):** no gain on either platform.

## Slide 4 — Failure modes (the novel bit)
- **CGC collapse:** task gates abandon the shared experts (shared ≈0.03, private ≈0.22).
- **MMoE collapse:** the DeBERTa backbone collapses to the mean predictor (Pearson ≈ 0) while
  gate entropy stays healthy → not a routing collapse; a head-init/optimisation issue.
- Same signature as the Regime C **Two-Part** collapse — nonlinear capacity between [CLS] and
  the outputs destabilises the encoder on small data.

## Slide 5 — Recommendation
- Small corpora: flat head, or MoE + validation-based multi-seed selection (or frozen-backbone warmup).
- Large corpora: MoE is safe and better; CGC/MMoE both fine.
- Progressive PLE not justified at this scale.

## Caveats to state
- **Bluesky Flat Soft and PLE are single-seed** (0.6591 / 0.6593); the MoE>flat margin on Bluesky
  is provisional pending multi-seed flat baselines (planned).
- Convergence criterion = final test R² > 0.5 (stated a priori). Report median and all-seed sd;
  do not headline the converged subset alone.
- Consensus-regime R² only — not comparable to per-labeller R².
- The 'gradient scrambling' mechanism is a hypothesis; a representation-collapse diagnostic and a
  frozen-backbone-warmup intervention would confirm it.
