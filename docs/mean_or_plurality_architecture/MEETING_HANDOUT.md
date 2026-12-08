# Meeting handout — aggregated ground truth for the Dense classifier

## The problem, in one variable
D1a labeller scores: `qwen 0.0 · gemma 0.75 · mistral 0.75 · gptoss 0.0 · granite 0.75`
- **mean** = 0.45 — a value **no labeller gave**
- **plurality** = 0.75 — the majority, but hides that 2/5 said 0
- the dataset cards call `__mean` "convenience only, **not a measurement**"

Choosing mean *or* plurality both throw away the very thing the 5-labeller release measured:
**disagreement**.

## The proposal: make the target a distribution
Target = the 5-bin histogram over the score grid `{0, .25, .5, .75, 1}`:
```
p_D1a = [0.4, 0.0, 0.0, 0.6, 0.0]
mean    = Σ p·grid = 0.45      (expectation)
plurality = argmax  = 0.75
disagreement = entropy(p)      (reported, not discarded)
```
Mean and plurality become **derived** quantities — no need to choose, and no tie problem.

## One classifier, two possible output shapes

| | **Design A** (fallback) | **Design B** (recommended) |
|---|---|---|
| head | `Linear(256→56)` + sigmoid | `Linear(256→56×5)` + per-variable softmax |
| target | scalar mean | 5-bin soft distribution |
| loss | MSE to mean | soft cross-entropy (+ λ·MSE on the expectation) |
| prediction | 56 scores | 56 scores (**expectation**) + optional argmax + distribution |
| disagreement | discarded in training | **kept in the target** |
| output units | 56 | 280 logits → **56 predictions** |

Both satisfy "one classifier, one prediction per variable"; Design B just carries the
disagreement through training.

## How it is evaluated
- **Primary:** per-variable R² / MSE / MAE / Pearson of the predicted expectation vs the mean.
- **Secondary:** KL / soft-CE vs the target distribution; argmax accuracy (plurality); ordinal QWK.
- **Fair bridge to the 5-labeller models:** predict each labeller's column with the single
  consensus model and compare R² with the dedicated per-labeller model on the same column.
- **Caveat:** aggregate R² is not comparable to per-labeller R² (averaging shrinks target
  variance → R² rises for free). Report as a separate regime.

## Proposed pipeline
`DeBERTa → [CLS] → 512 → 256 → (56×5) → softmax → 56 expected scores`
Loss: soft CE + λ·MSE(expectation). Metrics and checkpoints unchanged from the current setup.

## Five decisions to sign off
1. Aggregation target = **soft distribution** (expectation reported as the score)? ✅/✗
2. Structure: **flat 5-way** primary, or **two-part presence+intensity** head (or both as an ablation)?
3. Loss: soft CE **+ λ·MSE(expectation)**; sweep λ ∈ {0, 0.5, 1.0} on val, **default λ=0** (strictly proper scoring) unless val R² improves >0.005 without hurting val KL (>+5%). Acceptable?
4. Keep the **per-labeller model** as the comparison condition (bridge metric)?
5. Confirm the supervisor accepts **56×5 logits → 56 predictions** as "one output per variable".

*Full detail: `FOLLOWUP_DESIGN.md` in this folder.*
