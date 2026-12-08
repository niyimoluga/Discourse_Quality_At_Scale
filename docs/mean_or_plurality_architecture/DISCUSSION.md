# Mean-or-plurality architecture — discussion

Purpose: decide whether to change the classifier's ground truth from **5 labeller scores per
variable (280 targets)** to **one aggregated score per variable (56 targets)**, and if so, by
which rule. This is a design meeting document for the supervisor and the codebook author.

---

## 1. Current vs proposed

| | Current (per-labeller) | Proposed (aggregate) |
|---|---|---|
| Targets | 56 variables × 5 labellers = **280** | 56 variables = **56** |
| Ground truth | each labeller's score | one consensus score per variable |
| Model | 5 models (Task A) / 5 towers (Task C) | **1 model, 56 outputs** |
| The disagreement | modelled explicitly | discarded |
| Motivation | labeller emulation / negative transfer | tractable single ground truth |

## 2. The example (variable D1a)

Scores: `qwen=0.0, gemma=0.75, mistral=0.75, gptoss=0.0, granite=0.75`

- **mean** = 0.45
- **plurality / mode** = 0.75 (3 of 5)
- `sd` = 0.367, `n_models` = 5

The distribution is **bimodal**: two labellers say 0, three say 0.75.

- mean 0.45 is a value **no labeller gave** — a synthetic midpoint;
- plurality 0.75 keeps the majority but **hides** that 2/5 said 0.

For this variable, the disagreement is arguably the measurement, not the consensus.

## 3. The dataset-card warning (must be addressed in the meeting)

Both cards explicitly say **not** to treat the pooled mean as truth:

> "no single model's column, **and not the pooled mean**, should be read as a ground-truth
> measure of discourse quality."

> `{var_id}__mean` — "Mean of the available model scores (0–1). **Convenience only** — see
> Reliability."

> "Use the five per-model columns for analysis… so `__mean` is a quick convenience, **not a
> measurement**."

The cards also note mean ordinal α ≈ 0.25 (Bluesky) / 0.29 (Reddit) and that **no variable
reaches the usual 0.67 floor**. So a consensus target is weakest exactly where the construct
is least agreed. The meeting should either (a) accept this with a stated rationale, or (b)
adopt an aggregation that preserves disagreement (see §4).

## 4. Aggregation options

| Rule | Output | Pros | Cons |
|---|---|---|---|
| **Mean** | continuous 0–1 | uses all 5; already in the data | mean of an **ordinal** scale is debatable; hides bimodality; card says convenience only |
| **Median** | one of 5 grid values | ordinal-robust; less outlier-sensitive | still collapses disagreement |
| **Plurality / mode** | grid value | "what most labellers say"; interpretable | **ties** with 5 raters (e.g. 2-2-1); can be a minority; loses intensity |
| **Soft label distribution** | 5-way vector (histogram) | **preserves disagreement**; one target per variable; expected value = mean | needs a distributional loss; slightly more code |
| **Reliability / α-weighted** | continuous | down-weights noisy variables | weights are themselves estimates |
| **Rank-normalised pooling** | continuous | fixes per-labeller scale differences (card's suggestion: rank-normalise within model before pooling) | changes the scale; needs justification |

Note: with 5 labellers a plurality tie is real (2-2-1), so a tie-break rule is required —
and whatever it is, it must be fixed and documented.

## 5. Methodological considerations

1. **Validity under low agreement.** α ≈ 0.25–0.29; a consensus target is weakly defined.
2. **Metric inflation.** Averaging shrinks target variance, so **R² rises for free** and is
   **not comparable** to the per-labeller R². Report it as a different regime.
3. **Zero-inflation changes.** `mean = 0` ⇔ all five are 0; plurality can be 0 with non-zero
   labellers. Base rates and "majority" baselines shift.
4. **Loss / head.** Mean → sigmoid+MSE (current). Plurality → softmax + cross-entropy, and
   ideally **ordinal** CE (it is a 0–4 scale). Soft distribution → soft-CE / KL.
5. **Multi-task motivation disappears.** Collapsing to 56 targets removes the labeller-MTL
   rationale for PLE; PLE becomes a **dimension**-MTL model (as in the Reddit ablation).
6. **NaN / `n_models < 5`.** Define aggregation over available models; document it.
7. **Exactness.** `__mean` is float32-rounded — **recompute** from the 5 per-model columns.
8. **Cross-platform consistency.** Use the identical rule for Bluesky and Reddit.
9. **Ethics / framing.** Cards say "preliminary, do not cite"; the thesis must be explicit
   that a consensus is a modelling choice, not human-validated truth.

## 6. Pipeline consequences (our current scripts)

- Targets 280 → 56; 5 models → **1 model**; compute drops ≈5×.
- `train_dense_fp32.py`: change the head/labels/loss; the rest (fp32, TF32, optim, cadence)
  is unchanged.
- `aggregate_dense.py`: metrics change (regression vs classification vs ordinal vs soft).
- `pretokenize.py`: **unchanged** (inputs identical).
- Ablations: the dimension-count ablation becomes the natural axis; the labeller axis
  disappears.
- Baselines: recompute against the aggregate target.

## 7. Meeting agenda / questions

1. **Why aggregate?** Tractability (280→56), a "true" discourse-quality score, or a
   codebook-author request?
2. Given the card warning, is a consensus target **theoretically defensible** for this
   construct?
3. **Which rule** (mean / median / plurality / soft distribution / weighted)? Does the
   codebook's ordinal semantics imply one?
4. Would the codebook author prefer aggregating the **presence test** (binary) separately
   from the intensity, given the two-step scoring design?
5. Do we keep the **per-labeller experiment** as a comparison condition, or replace it?
6. How should **disagreement (α / sd)** be reported alongside the aggregate results?
7. Which **loss** and **metrics** (MSE vs CE vs ordinal vs distributional)?
8. How do we handle **ties** and **`n_models < 5`**?
9. Does this change the thesis question ("discourse quality at scale")?

## 8. Recommendation

- **Do not delete** the per-labeller experiment; add a **consensus** condition and report both.
- If a single number is required, prefer **median** or a **soft label distribution** over a
  naive mean/plurality — the soft distribution keeps the disagreement while giving one
  target per variable.
- Frame the contribution as **"labeller emulation vs consensus modelling"**, which is
  defensible and interesting even under low α.
- Get the codebook author's ruling on the aggregation rule before writing any code.

## 9. Open decisions

- [ ] purpose of the change (a/b/c above)
- [ ] aggregation rule + tie-break + NaN policy
- [ ] keep per-labeller as a baseline condition?
- [ ] loss / metric family
- [ ] report disagreement alongside
