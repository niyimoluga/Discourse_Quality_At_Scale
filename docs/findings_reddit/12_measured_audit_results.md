# 12 — Measured audit results (Reddit v2 + Bluesky, 50k sample each)

Script: `audit_truncation.py`, run on Artemis against the real parquet files.
Tokenizer: `microsoft/deberta-v3-large`. `max_length = 512`. Specials included.

## Reddit v2 (50,000-row sample)

| field | p50 | p90 | p95 | p99 | max | % > 512 | budget | % over budget |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `[SUBREDDIT]` | 5 | 7 | 7 | 9 | 11 | 0.0 | 24 | **0.0 %** |
| `[ORIGINAL POST]` | 19 | 193 | 363 | 1,087 | **12,327** | 3.21 | 88 | **18.86 %** |
| `[PARENT COMMENT]` | 24 | 172 | 300 | 835 | **12,326** | 2.23 | 120 | **14.64 %** |
| `[TARGET COMMENT]` | 39 | 191 | 312 | 717 | 7,287 | 1.93 | 240 | **7.33 %** |

Budget check:
- overhead (labels + `[CLS]/[SEP]`) = **24 tokens**
- content budgets 24 + 88 + 120 + 240 = **472** → worst case 472 + 24 = **496 ≤ 512** (16-token margin)
- **`assembled_max = 482`**, **`pct_assembled_over_512 = 0.0 %`** ✅

## Bluesky (50,000-row sample)

| field | p50 | p90 | p95 | p99 | max | % > 512 |
|---|---:|---:|---:|---:|---:|---:|
| full input | 133 | 200 | 217 | 260 | 1,050 | **0.118 %** |
| target alone | 53 | — | 77 | 100 | 450 | 0.0 % |

Truncation under standard 512 right-truncation:
- rows over 512: **0.118 %**
- target partially cut: **0.118 %**
- **target fully cut: 0.06 %** (30 of 50,000)

---

## What it means

### 1. The Reddit per-field budget design is validated ✅
`pct_assembled_over_512 = 0.0 %` and the worst case is 496, so **no assembled Reddit sequence ever exceeds 512** and the target is never dropped. This is exactly what the design intended. Add the `assert len(ids) <= 512` and you're done.

### 2. Reddit is a far more truncation-heavy regime than Bluesky
- Bluesky full input: p99 ≈ 260, max 1,050 → essentially fits.
- Reddit: `[ORIGINAL POST]` and `[PARENT COMMENT]` have **max ≈ 12,300 tokens**, and `[TARGET COMMENT]` reaches 7,287.
- Under the locked budgets, **~19 % of OPs** and **~15 % of parents** are head/tail-truncated; **7.3 % of targets** are truncated.
- Worst: **1.9 % of targets alone exceed 512 tokens** — those can never be fully represented at 512, regardless of budget.

This is a fundamental consequence of the teacher seeing 32k tokens while the student sees 512. It is not a bug; it just has to be documented, and it weakens (but does not invalidate) the "richer context" claim.

### 3. Correction to the earlier Bluesky claim
The lab's `09_context_availability.json` (char/4 approximation) said `pct_exceed_512 = 0.0 %`. The **exact tokenizer** says **0.118 % over, and 0.06 % of targets fully cut**. So "never cuts anything" was too strong — it is *rare but nonzero*. For those ~0.06 % of rows the model predicts with no target text; negligible for metrics, but should be stated.

### 4. The budget run was still a placeholder
`budget_calc.py` was run with `--sec_per_step 0.45` (my placeholder), so **the wall-clock numbers are not measured yet**. Also `--train_size 56976` is an estimate (80 % of 71,220) until the real `(subreddit, year)` split exists. Run the smoke test to get real `s/step`, then re-run.

---

## Recommendations

1. **Reddit budgets: keep 24/88/120/240** (validated). If you want to favour the target, a slightly better split given the distributions is `16 / 80 / 112 / 264` (subreddit rarely > 11; target p95 = 312), still = 472 content. Marginal gain — only change if you care about that 7.3 %.
2. **Add `assert len(ids) <= 512`** in the Reddit dataset builder.
3. **Handle the >512-target rows explicitly.** ~1.9 % of Reddit targets can't fit. Decide: accept (document) or drop those rows from train/eval. Do not let them silently contribute a head+tail fragment unlabelled.
4. **Bluesky: keep standard right truncation.** 0.06 % fully cut is negligible; optionally exclude those rows from evaluation so they don't add noise. Document the rate.
5. **Record the truncation rates** in the Phase-1 report: Reddit `op 18.9 % / parent 14.6 % / target 7.3 %`; Bluesky `0.118 %`.
6. **Smoke test → real `s/step` → re-run `budget_calc.py`.**
7. The SentencePiece "byte fallback" warning is harmless (DeBERTa-v3 tokenizer), but stay aware the fast tokenizer may map a few unknown bytes differently than the slow one.
