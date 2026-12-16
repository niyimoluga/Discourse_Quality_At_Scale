# Research questions

**Overarching question**

> Can a single transformer-based model predict discourse quality across many dimensions and
> multiple LLM annotators *at scale* — and how should the **target**, **architecture**, and
> **evaluation** be designed to make it a reliable measurement instrument?

The thesis studies this on two paired corpora (Reddit v2, 57k English rows; Bluesky, 360k English
rows) that share a 56-variable codebook and five LLM labellers. Four focused questions follow.

---

## RQ1 — Target representation (aggregation vs disagreement)

**How should multi-labeller annotations be aggregated into a learnable target — one consensus
score, or a distribution that preserves disagreement — and does a soft-distribution target improve
prediction and calibration?**

- **Motivation.** The codebook author wants one score per variable; the dataset cards warn that the
  pooled mean is "convenience only, not a measurement" and that disagreement is the signal.
- **Approach.** Regime C: model each variable as a **soft 5-bin distribution** over `{0,.25,.5,.75,1}`
  (the labeller histogram); report its **expectation** as the single score. Compare against a scalar
  mean target. Measure point accuracy (R²/MSE/MAE/Pearson), distributional fit (KL), ordinal
  agreement (QWK), and **calibration** (soft reliability / ECE).
- **Evidence.** The soft target matches the mean in point accuracy while adding calibration
  (**ECE ≈ 0.0036**) and preserving disagreement (predicted entropy tracks target entropy).
- **Gap.** A direct scalar-vs-soft ablation under the identical harness would sharpen the claim.

## RQ2 — Architecture and negative transfer

**Do mixture-of-experts heads (MMoE / CGC / PLE) mitigate negative transfer among the 56
correlated/opposed discourse dimensions relative to a flat shared head?**

- **Motivation.** Dimensions share lexical/structural signal but some are conceptually opposed
  (`A3+` vs `A3−`); PLE is explicitly motivated by the seesaw effect.
- **Approach.** Regime MoE with tasks = the **5 codebook families** (reasoning, conflict, epistemic,
  interaction, democratic); compare MMoE, CGC, PLE against the flat head, identical harness.
- **Evidence.** Single-layer gated MoE gives a **modest, consistent gain on the large corpus**
  (CGC +0.017, MMoE +0.013 over flat); **2-layer PLE adds nothing**; gate analysis shows mild
  specialisation without collapse in the healthy runs.
- **Gap.** Whether the gain is *negative-transfer mitigation* specifically (vs extra capacity) would
  need a per-dimension transfer analysis and gate ablations.

## RQ3 — Scale and robustness

**How do predictive performance and stability depend on corpus size and random seed — is the MoE
advantage reliable on smaller data?**

- **Motivation.** The corpora differ ~6× in size, and MoE is data-hungry.
- **Approach.** 3 seeds per architecture per platform (Reddit 57k, Bluesky 360k); report **median**
  and **all-seed mean ± sd** with a pre-registered convergence criterion (final R² > 0.5).
- **Evidence.** Large corpus: MoE is **stable** (3/3 seeds, ±0.004–0.006). Small corpus: MoE has a
  **higher median but 1/3 seeds collapses**, whereas the flat head is **seed-invariant (±0.003)**.
  Two failure modes: shared-expert abandonment (CGC) and backbone collapse to the mean predictor
  (MMoE), the latter matching the Regime C two-part collapse.
- **Gap.** Baselines are now 3-seed on both platforms (symmetric 5×3×2 matrix); a
  frozen-backbone warmup and a representation-collapse diagnostic would turn the mechanism from
  hypothesis to evidence.

## RQ4 — Learnability structure

**Which dimensions and codebook families are learnable, and how does learnability relate to label
properties (rarity/zero-inflation, inter-model agreement)?**

- **Motivation.** The "at scale" payoff is a map of *where* discourse quality is measurable.
- **Approach.** Per-dimension R² against target **zero-rate** and **target entropy** (Spearman),
  family means, and per-variable calibration.
- **Evidence.** Strong negative association with zero-inflation / disagreement; deliberation
  dimensions are generally easier than hostility; families differ systematically.
- **Gap.** Relate the per-dimension agreement to the codebook's ordinal α and to the labeller
  identity (which labeller is easiest to emulate).

## RQ5 (optional) — Cross-platform transfer

**Do models trained on one platform transfer to the other, and are cross-platform differences
attributable to label agreement or to the data regime?**

- **Motivation.** The two datasets share the codebook and labellers by design.
- **Status.** Currently only a descriptive comparison (confounded by split, template, text length,
  and label domain). A train-on-A/test-on-B experiment would make the question causal.

---

## Mapping to code and artifacts

| RQ | Code | Results |
|---|---|---|
| RQ1 | `code/regime_c/` (`build_consensus_targets.py`, `train_consensus.py`, `aggregate_consensus.py`, `plot_consensus.py`) | `results/03_summary_table.*`, reliability/entropy figures |
| RQ2 | `code/regime_moe/` (`train_moe.py`, `plot_gate_utilization.py`) | `results/00_moe_*`, gate plots |
| RQ3 | both (`--seed`), `plot_moe_summary.py` | `results/01_seed_stability.png`, `per_seed_r2.csv` |
| RQ4 | `plot_consensus.py` (`06_r2_vs_rarity_entropy`, `12_family_r2`), `aggregate_consensus.py` | per-dimension CSVs |
| RQ5 | — | descriptive only (`results/03_summary_table.csv`) |

## Known limitations to state
- LLM labels are **silver**, not human-validated; inter-model agreement is modest (α ≈ 0.25–0.29).
- Consensus R² is **not comparable** to per-labeller R² (averaging shrinks target variance).
- Gated MoE is initialisation-sensitive on small corpora.
- Single-seed baselines on Bluesky (flat, PLE) remain a provisional comparison.
