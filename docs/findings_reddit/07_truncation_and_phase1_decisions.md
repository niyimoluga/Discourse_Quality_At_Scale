# 07 — Response to the Phase 1 / truncation decisions

## Approved as-is

1. **Unicode minus (U+2212).** Correct. Copy the Bluesky `VAR_IDS` verbatim and freeze it as a constant. Add an assert that all `56 × 5` `{var}__{labeller}` columns exist.
2. **Conditional subreddit description.** Good. Minor note: the teacher always saw the separator, so `[SUBREDDIT]: r/{subreddit}` (no dash) is a tiny formatting deviation from the teacher — harmless, but document it.
3. **Raw `op_body` (`""` / `[deleted]`).** Good — closest to the teacher input. Same tiny note: the teacher's template was `{op_title}: {op_body}`; dropping the colon when `op_body==""` is a deviation. Fine, just be consistent.
4. **Keep `parent_text` duplication verbatim.** Correct reasoning: match the teacher prompt. And note it interacts with truncation (see below) — if you left-truncate, the duplication in the *front* is what gets removed anyway.

## Open items (updated)

### A. `truncation_side="left"` is a valid safety net but has two real costs

**Cost 1 — it deletes exactly the "rich context" you want to study.**
Left truncation drops from the start, i.e. the `[SUBREDDIT]` line first, then `[ORIGINAL POST]`, then `[PARENT COMMENT]`. So for the longest inputs the model loses the subreddit and OP entirely — which undermines the Phase 4 question "did richer context (Subreddit + OP) help?". It also means the model no longer sees the teacher's prompt structure on those rows.

**Cost 2 — if the target itself is long, you keep only its tail.**
`[TARGET COMMENT]` is last, so with left truncation and a very long comment you keep the *end* of the comment and drop its beginning (often the claim/premise). That is an arbitrary choice, not obviously the right one.

**Better options (pick one):**
- **(Recommended) Per-field token budgets.** Reserve the 512 tokens across fields, e.g. subreddit ≤ 32, OP ≤ 96, parent ≤ 128, target ≤ 256. Truncate each field internally (head+tail) only if it overflows. Every field survives, the target gets the largest share, and the "context" is present on every row. Slightly more code; tokenise fields separately (or use offsets).
- **Order change + right truncation.** Put `[TARGET COMMENT]` first, then parent, OP, subreddit, and keep `truncation_side="right"`. Preserves the target's *beginning*; drops context from the end. Simpler, but changes the teacher's field order.
- **Keep `truncation_side="left"`** only if you accept the context loss — and then for targets that alone exceed the budget, apply head+tail (e.g. 256 head + 256 tail) rather than pure left truncation.

**Regardless of choice, Phase 1 must quantify:**
- `%` of rows truncated at 512,
- the median tokens dropped,
- `%` of rows where the target alone > 256 / > 512,
- `%` of rows that lose the subreddit and/or OP under the chosen policy.

Also remember: the teacher saw up to **32,768** tokens; the student sees 512. Do **not** present the student as seeing the "richer context" unless the context survives truncation. This gap is a Phase 4 confound and belongs in the limitations.

### B. English filter — resolved (update)

A language label is available on the scoped data. Breakdown:

| lang | rows |
|---|---:|
| `en` | 71,220 |
| `unknown` | 428 |
| `fr` | 127 |
| `af` | 86 |
| `de` | 82 |
| `nl` | 71 |
| `no` | 56 |
| `da` | 54 |
| `es` | 49 |
| `it` | 43 |
| other | ~403 |

**Decision:** keep `lang == "en"` → **71,220 rows** (≈98.1% of ~72,619). Drop `unknown` and all non-English rows **before** the split. This mirrors the Bluesky pipeline, which excluded untagged posts.

To lock down:
- Record the **provenance** of `lang`: is it a released column, or your own detector output? If detector-based, version-pin it and save a `reddit_language_flags.parquet` (as Bluesky did) so it is reproducible.
- Drop `unknown` explicitly (recommended) rather than treating it as English.
- All downstream counts (split, baselines, training) use the **71,220-row** English subset.

## Not addressed — the split

Subreddit-grouped 80/10/10 on the 71,220-row English subset still creates an **unseen-community** test set, whereas Bluesky's author split tests unseen users in the **same** community. That extra domain shift will lower Reddit R² for reasons unrelated to task difficulty and confounds the cross-platform comparison.

- Balance the groups by **comment count** (greedy bin-packing or `GroupShuffleSplit` over subreddit weight), not by subreddit count.
- Verify zero subreddit overlap and report per-split score distributions.
- Consider a **comment-level stratified split** as the primary cross-platform comparable and subreddit-grouped as a labelled robustness check.

## Add to Phase 1

- Apply and record the `lang == "en"` filter (71,220 rows); save the flags parquet if detector-based.
- Exclude the reserved **2,570-comment / 19-subreddit holdout**.
- Assert `comment_id` unique; assert `comment_text` non-null and not `[deleted]`/`[removed]`.
- Missingness: `subreddit_description` empty rate (overall and by year), `op_body == ""` (link posts), and how often `parent_text == op_title(+op_body)`.
- Score-grid check: values ∈ {0, 0.25, 0.5, 0.75, 1}; `__mean` / `__sd` are **not** targets.
- Freeze a codebook hash + `VAR_IDS`.
- Save `reddit_sample_formatted.json` with the exact rendered strings, including at least one empty-description, one empty-`op_body`, one `[deleted]`, and one long (>512 token) example.

## Downstream notes (not Phase 1, but plan for them)

- **Pre-tokenise once** across the five labellers (inputs are identical; only labels differ).
- **Alpha terminology:** 0.29 vs 0.25 is **inter-model** agreement, not human.
- **"Richer context" and "α → learnability"** should be tested *within* Reddit (template ablation; per-variable α vs per-variable R²), not inferred from the cross-platform table.
