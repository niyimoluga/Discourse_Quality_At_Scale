# 06 — Reddit v2 data sample: what the data actually looks like (gotchas)

Based on a 5-row JSON sample of `idealab-cs2/reddit-political-discourse-quality` (v2).

## What the sample confirms ✅

- Schema: **10 context columns + 56 × 8 score columns**, `n_models = 5` on every row.
- The 56 variables are **exactly** the Bluesky `VAR_IDS` (no `I7`), ordered D… / A… / E… / I… / P….
- Scores live on the 0–1 grid {0, 0.25, 0.5, 0.75, 1.0}; `__mean` / `__sd` are float32-rounded.
- `subreddit` is already lowercase (`politicalphilosophy`, `government`, `marxism`); `created_utc` and `comment_len` present.

## Gotchas 🔴

### 1. Unicode minus sign in column names (biggest footgun)
The JSON contains `"D3\u2212__qwen3.5"` — that is `D3−` with **U+2212**, not an ASCII hyphen.
Affected stems: `D3− D4− D5− D6− D7− F7− A3− A5− E1− E4− I1− I3− P5− P6−`.

If `VAR_IDS` uses `D3-`, every `df[f"{v}__{labeller}"]` will KeyError or return empty.
→ Reuse the Bluesky Task A `VAR_IDS` verbatim (it already uses `\u2212`). Freeze it as a constant.

### 2. `subreddit_description` is `""` in all five rows
The template `[SUBREDDIT]: r/{subreddit} - {subreddit_description}` renders as `... r/politicalphilosophy - ` (dangling separator).
→ Quantify the empty rate in Phase 1; render the description conditionally; use the **em dash** `—` the labellers saw.

### 3. `op_body` is `""` (link posts) or `"[deleted]"`
The labellers saw the raw value (empty stayed empty). "Pass empty as a string literal" is a deviation.
→ Decide: raw (matches label source) or sentinel (documented). `"[deleted]"` is already verbatim.

### 4. For top-level replies, `parent_text` duplicates the OP
Row 1: `parent_text = op_title + "\n\n" + op_body`. Rows 2–5: `parent_text = op_title`.
So `[ORIGINAL POST]` and `[PARENT COMMENT]` carry the same text for direct-to-submission replies — wasted tokens and extra truncation.
→ Decide: collapse (parent == OP → `[top-level comment]`) or keep verbatim (matches labellers).

### 5. Truncation is the silent killer
`comment_text` already reaches 1,017 chars (~250 tokens), and Reddit has no 150-char floor.
With `[SUBREDDIT] + [ORIGINAL POST] + [PARENT COMMENT] + [TARGET COMMENT]` at `max_length=512`, the target comment is **last**, and HF's default `truncation_side="right"` cuts the end — long comments lose their tail, and the target can vanish entirely.

The labellers saw up to **32,768** tokens; the classifier sees 512. So the context gap is far larger than on Bluesky (2,048 cap, short posts). This is also a confound for the Phase 4 "richer context" narrative.
→ Decide explicitly: per-field token budgets, put `[TARGET COMMENT]` first, or `truncation_side="left"`. Measure the token-length distribution in Phase 1. Do not let the default decide.

## Small notes

- `\/` in the JSON (`discussion\/debate`) is just JSON escaping; pandas/parquet give `/`.
- Use the five `{var}__{labeller}` columns as targets; never train on `__mean` / `__sd` (convenience columns per the dataset card).
- Column order is stable, but slice by name (with U+2212), not position.

## Phase 1 additions

1. Assert all **56 × 5** `{var}__{labeller}` columns exist (with U+2212).
2. Missingness report for `op_body`, `subreddit_description`, `parent_text`; check `comment_text` for `[deleted]` / `[removed]`.
3. Token-length percentiles for the **full formatted template** (not just `comment_text`), `% > 512`, and `%` where the target field alone exceeds budget.
4. Empty rate of `subreddit_description`, overall and by year (the sample rows are all 2008–2009).
5. Verify the score grid is exactly {0, 0.25, 0.5, 0.75, 1} and no per-model column is missing beyond the ~0.3% gptoss cells.
6. Confirm no `I7`; freeze the `VAR_IDS` constant and a codebook hash.
