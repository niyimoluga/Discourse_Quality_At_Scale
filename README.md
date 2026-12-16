# Discourse Quality at Scale

Predicting **56 discourse-quality dimensions** from political social-media comments
(Reddit and Bluesky) with DeBERTa-v3-large, using a **consensus soft-distribution target**
and comparing flat, two-part, and mixture-of-experts heads.

This repository accompanies an MSc thesis project (Complex Social & Computational Systems Lab,
University of Graz). It contains the code, analysis, and results for two experimental regimes:

| Regime | Question | Code |
|---|---|---|
| **C — Consensus** | Can one classifier predict the aggregated discourse quality (one score per variable) while preserving rater disagreement? | [`code/regime_c/`](code/regime_c) |
| **MoE — Mixture-of-Experts** | Do MMoE / CGC / PLE heads beat a flat head on the same target? | [`code/regime_moe/`](code/regime_moe) |

Design rationale and discussion documents are under [`docs/`](docs); the thesis research
questions are listed in [`docs/research_questions.md`](docs/research_questions.md).

---

## Data

Two datasets from the same lab, sharing an identical **56-variable codebook** and **five LLM
labellers** (`qwen3.5`, `gemma4`, `mistral3.2`, `gptoss`, `granite4.2`, one pass each, 0–4 scale
rescaled to 0–1):

| | Reddit v2 | Bluesky |
|---|---|---|
| Records | 72,619 (71,220 English) | 467,125 (451,958 English) |
| Context | title, OP, parent, comment (+ subreddit) | thread root, parent, target post |
| Split | `(subreddit, year)` stratified 80/10/10 | author-DID 80/10/10 |

Raw data is **gated** and not included. The targets are LLM-generated ("silver") labels; the
dataset cards explicitly warn that no single model's column, nor the pooled mean, is ground truth.

---

## Method

**Target.** Each variable is modelled as a **soft 5-bin distribution** over `{0, .25, .5, .75, 1}`
(the histogram of the five labeller scores). The reported prediction is the **expectation**
(one score per variable); the distribution preserves disagreement. Loss = soft cross-entropy
(+ optional λ·MSE on the expectation; λ = 0 was optimal).

**Regime C heads.** *Flat Soft* (3-layer MLP → 56×5 logits) and *Two-Part* (presence × intensity).

**Regime MoE heads.** Tasks = the 5 codebook families (reasoning, conflict, epistemic,
interaction, democratic); experts + gates as in MMoE / CGC / PLE (Tang et al., RecSys 2020).

**Harness (identical everywhere).** DeBERTa-v3-large, fp32 + TF32, batch 8, AdamW (2e-5, wd 0.01),
cosine schedule, grad clip 1.0, 4 epochs; logs to CSV + W&B; checkpoints on NFS.

---

## Headline results

Consensus-regime test R² (mean over 56 variables; convergence = final R² > 0.5).

| Corpus | Architecture | seeds | all-seed R² (mean ± sd) | median |
|---|---|---:|---|---:|
| Reddit | Flat Soft | 3 | 0.6185 ± 0.0025 | 0.6196 |
| Reddit | Two-Part | 3 | 0.3604 ± 0.2985 | 0.5695 |
| Reddit | MMoE (1-layer) | 3 | 0.4218 ± 0.3007 | 0.6343 |
| Reddit | CGC (1-layer) | 3 | 0.5055 ± 0.1894 | 0.6383 |
| Reddit | PLE (2-layer) | 3 | 0.3923 ± 0.2817 | 0.5773 |
| Bluesky | Flat Soft | 3 | 0.6605 ± 0.0010 | 0.6612 |
| Bluesky | Two-Part | 3 | 0.6357 ± 0.0001 | 0.6356 |
| Bluesky | MMoE (1-layer) | 3 | 0.6692 ± 0.0041 | 0.6716 |
| Bluesky | CGC (1-layer) | 3 | 0.6715 ± 0.0059 | 0.6752 |
| Bluesky | PLE (2-layer) | 3 | 0.6594 ± 0.0007 | 0.6593 |

Fully symmetric **5 architectures × 3 seeds × 2 platforms = 30 runs**.

**Findings.**
1. Single-layer gated MoE beats the flat head on the **large corpus** (Bluesky CGC **+0.011**,
   MMoE **+0.009** over 0.6605) and has a higher median on the small one; 2-layer PLE adds no gain.
2. **Large corpus (Bluesky): 15/15 runs converged** — every architecture is stable across seeds
   (sd 0.0001–0.006).
3. **Small corpus (Reddit): only the flat head is 3/3 stable** (±0.0025); every complex head
   (Two-Part, MMoE, CGC, PLE) collapses on 1 of 3 seeds, so the all-seed mean is dominated by the
   collapse while the median stays high.
4. Two failure modes: **shared-expert abandonment** (CGC) and **backbone collapse to the mean
   predictor** (MMoE / PLE / Two-Part).

> **Reporting.** Lead with the **median** and the **all-seed sd**; the converged-subset row is
> supporting detail. Bluesky MoE gains (+0.009 to +0.011) are clean; Reddit is a peak-vs-robustness
> trade-off.

Full tables, per-seed numbers, failure-mode analysis, and speaker notes:
[`code/regime_moe/RESULTS_LOG.md`](code/regime_moe/RESULTS_LOG.md),
[`results/`](results).

---

## Repository layout

```
code/
  regime_c/     # consensus pipeline: splits, pre-tokenisation, baselines, train, aggregate, plots
  regime_moe/   # MMoE / CGC / PLE heads, gate-utilisation + summary plots, PPTX builder
docs/
  56Dims_dataset_cards_review.md
  mean_or_plurality_architecture/   # design discussion (soft target, λ protocol, pipeline plan)
  findings_reddit/                  # reddit v1 (53-dim) audit + parameter comparisons
  findings_bluesky/                 # bluesky audit
results/
  00_moe_summary_table_final.png, 01_seed_stability.png, ...  # tables + figures
  Regime_MoE_summary.pptx           # slide deck (with speaker notes)
  per_seed_r2.csv, SPEAKER_NOTES.md
```

---

## Reproduce

```bash
# environment
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install torch transformers datasets pandas pyarrow scikit-learn scipy wandb \
               sentencepiece protobuf matplotlib python-pptx

export RUN_ROOT=<your_run_dir>          # checkpoints + caches (large files)
export CACHE_ROOT=$RUN_ROOT/tokenized_cache

# Regime C
cd code/regime_c
python make_reddit_splits.py --parquet <reddit_v2.parquet>
python pretokenize.py --platform reddit --split stratified --parquet <...> --splits reddit_splits.parquet
python base_baselines_consensus.py --platform reddit --split stratified --parquet <...> --splits reddit_splits.parquet
python build_consensus_targets.py --platform reddit --split stratified --parquet <...> --splits reddit_splits.parquet
python train_consensus.py --platform reddit --split stratified --head soft --lam 0.0
python aggregate_consensus.py --platform reddit --split stratified --head soft --lam 0.0

# Regime MoE
cd ../regime_moe
python train_moe.py --platform bluesky --split author --head cgc --tasks families
python plot_moe_summary.py
python make_moe_pptx.py
```

The code folders are self-contained (`common.py` in each); keep `VAR_IDS`/`LABELLERS` in sync.
Large artifacts (checkpoints, tokenised caches, W&B runs) are git-ignored.

---

## Limitations

- LLM labels are **silver**, not human-validated; inter-model agreement is modest (α ≈ 0.25–0.29).
- Consensus R² is **not comparable** to per-labeller R² (averaging shrinks target variance).
- Gated MoE is **initialisation-sensitive** on small corpora; use multi-seed selection or a
  frozen-backbone warmup.
- Single-seed baselines on Bluesky (flat, PLE) — planned follow-up.

## Author

Lanre Moluga · [@niyimoluga](https://github.com/niyimoluga)
