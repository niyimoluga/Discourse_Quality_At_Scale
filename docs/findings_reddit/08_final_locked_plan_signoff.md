# 08 — Final locked plan: sign-off + remaining fixes

## Sign-off

| Decision | Verdict |
|---|---|
| Per-field token budgets (Option A) | ✅ Approved — correct choice over left truncation |
| Middle (head+tail) truncation per field | ✅ Approved |
| Dual splits (comment-level primary, subreddit-grouped robustness) | ✅ Approved |
| Locked Dense hyperparameters (backbone, head, loss, optim, AMP, clip, seed, cadence) | ✅ Approved — exact Task A mirror |
| English filter (`lang == "en"`, 71,220 rows) | ✅ Approved (confirm provenance of `lang`) |
| Metrics R² / MSE / Pearson | ✅ (add MAE) |

Two things are **not yet correct** and one scientific claim still needs re-framing.

---

## 🔴 Fix 1 — the budgets don't fit in 512 (this is a real bug)

`32 + 96 + 128 + 256 = 512` leaves **zero** room for the field labels and separators, which themselves tokenize:

```
[SUBREDDIT]:  [ORIGINAL POST]:  [PARENT COMMENT]:  [TARGET COMMENT]:  + [CLS]/[SEP] + newlines
≈ 20–30 tokens
```

So the assembled sequence lands at ~535–545 tokens, and the final `tokenizer(..., max_length=512)` step will truncate again — by default **from the right, cutting the target** you worked to protect.

**Fix (pick one):**
- **Size content budgets to leave overhead room.** Measure the exact overhead in Phase 1, then set `content = 512 − overhead − margin`. In the same proportions:
  `[SUBREDDIT] 24 · [ORIGINAL POST] 88 · [PARENT COMMENT] 120 · [TARGET COMMENT] 240` = **472** content + ~30 overhead ≈ 502.
- **Or keep 32/96/128/256, but assemble first, then tokenize the full string with `max_length=512` and `truncation_side="left"` as a guard.** The guard then only ever drops a few subreddit/OP tokens, never the target.

Do the first (compute budgets) **and** keep the second as a safety net. Add `assert len(ids) <= 512` in the dataset.

Also: strip the per-field special tokens and add a single `[CLS]` … `[SEP]` around the assembled string; don't concatenate raw tokenizer outputs that each carry their own specials.

## ⚠️ Fix 2 — define the comment-level stratification precisely

"Stratified by target scores" is not directly implementable: there are **280 continuous target columns**, and `train_test_split(stratify=...)` needs one categorical key. Also, stratifying on the labels is unusual and can make the split optimistic. Options:

- **Recommended:** stratify on metadata that mirrors the sampling — `(subreddit, year)` (the data was built as `subreddit × year × half × post_tercile`). This keeps community/time composition stable across splits and matches the Bluesky comment-level grain.
- Or bin an aggregate (e.g., mean score across the 5 labellers) into quantiles and stratify on that — but state it and treat it as exploratory.

Also state the residual leakage you cannot control:
- **Author** is unavailable in v2 → author leakage is uncontrolled in the comment-level split. Put it in the limitations.
- **Thread leakage**: replies from the same submission/thread can land in train and test. Consider grouping by `(subreddit, op_title)` as a proxy thread key, or document it.

Both splits must exclude the reserved **2,570-comment / 19-subreddit holdout**, verify no subreddit overlaps the grouped split, and report per-split score distributions.

## ⚠️ Fix 3 — Phase 4 still can't answer "richer context helps" cross-platform

The comment-level split removes the community-shift confound — good. But Reddit vs Bluesky still differ on platform, text length, template, label domain, and the teacher-vs-student context gap (teacher 32k vs student 512). A Reddit↑/Bluesky↓ result still cannot be attributed to Subreddit+OP.

**Keep the cross-platform table as descriptive.** For the causal claim, run a **within-Reddit template ablation** (with vs without `[SUBREDDIT]` + `[ORIGINAL POST]`, everything else identical). And test "α → learnability" **within each platform** (per-variable α vs per-variable R²), not from mean α.

Terminology: 0.29 vs 0.25 is **inter-model** agreement, not human.

## Minor

- **MAE**: the Bluesky aggregation reports `Mean_R2, Mean_MAE, Mean_Pearson`; add MAE so the tables are directly comparable.
- **Aggregation must match Bluesky**: `sklearn.r2_score` per dimension on the test predictions, then averaged. Training-log R² (training-mean reference) is a different number — don't mix them.
- **Canonical output path**: you've written both `~/56_dims_reditts/runs_time/` and `/data/nfs/larry/runs_time/…`. Pick one and set `BASE_DIR` once.
- **Pre-tokenise once** and reuse across the 5 labellers (inputs identical, only labels differ).
- **`lang` provenance**: released column or your own detector? If detector-based, save `reddit_language_flags.parquet` and pin the detector.
- Phase 1 missingness should include `subreddit_description` empty rate (overall + by year), `op_body == ""`, and `parent_text == op_title(+op_body)`.

## Bottom line

The plan is ready to implement once Fix 1 (budget arithmetic) is in and Fix 2 (stratification key) is specified. Fix 3 is a framing change, not a blocker. With those, this is a faithful, defensible Task A mirror with a genuinely interesting cross-platform story.
