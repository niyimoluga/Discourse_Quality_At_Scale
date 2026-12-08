# Review of the two 56-dim dataset cards (Bluesky + Reddit v2)

Inputs read page-by-page (image-only PDFs, no embedded text, rendered to images):
- `56_bluesky_discourse.pdf` — 27 pages, Hugging Face dataset card for `idealab-cs2/bluesky-discourse-quality`.
- `56_reditt_discourse.pdf` — 37 pages, Hugging Face dataset card for `idealab-cs2/reddit-political-discourse-quality` (**v2, November 2026**).

These are the **data-definition documents** behind the modelling repos. They are not the experiment write-ups.

---

## 1. Bluesky dataset card (`56_bluesky_discourse.pdf`)

- **Dataset:** `idealab-cs2/bluesky-discourse-quality` — private, research-only, "preliminary, do not cite", total file size 159 MB.
- **Content:** 467,125 Bluesky replies from a 48-hour firehose window (2025-06-01 → 2025-06-02 UTC). Source dump: `lanretto/bluesky_discourse_dataset` (7.79 M posts from 1.02 M authors).
- **Labels:** **56 discourse-quality variables × 5 open-weight LLMs**, one pass each. Scale: model answers 0–4, stored ÷4 → {0, 0.25, 0.5, 0.75, 1}.
- **Labellers:** `qwen3.5` (Qwen3.5-35B-A3B), `gemma4` (gemma-4-26B-A4B-it), `mistral3.2` (Mistral-Small-3.2-24B-Instruct-2506), `gptoss` (gpt-oss-20b), `granite4.2` (granite-4.2-30b). Thinking disabled, T=1.0, top_k 20, presence_penalty 2.0.
- **Shape:** 454 columns = **6 context** (`comment_id`, `created_utc`, `root_text`, `parent_text`, `comment_text`, `comment_len`) + **448 score** (56 × 8: 5 per-model + `__mean` + `__disagreement` + `__n_models`).
- **Build:** context by self-join (parent + root text looked up from the same dump); selection = reply ∧ parent text present ∧ English ∧ ≥150 chars ∧ root text present; no sampling; de-duplicated → 467,125. Run on 4× NVIDIA H200, vLLM 0.28.0.
- **Prompt:** one system card per variable + one-shot example + post formatted as `[THREAD ROOT] / [PARENT POST] / [TARGET POST]`. Presence test first, then 1–4 intensity.
- **Reliability:** mean ordinal Krippendorff's α = **0.25** (0.07–0.62); best A4 (0.62), worst I9 (0.07); no variable reaches 0.67. Models use the scale differently (means 0.07 gptoss → 0.21 mistral; zeros 58–85%). The roster change (Nemotron → granite) raised α from 0.065 to 0.25 — the card stresses this is **not validation**.
- **Key caution:** silver labels, not gold; `__mean` is a convenience column, not ground truth; analyse each labeller separately.

## 2. Reddit v2 dataset card (`56_reditt_discourse.pdf`)

- **Dataset:** `idealab-cs2/reddit-political-discourse-quality` — private, CC-BY-4.0 + Reddit terms, "preliminary, do not cite", 66.5 MB.
- **Content:** 72,619 Reddit comments from **633 politics-related subreddits** (2007-04-29 → 2025-10-31). Source: stratified sample (subreddit × year × half × post_tercile, cell cap 1,000, deterministic by `md5(comment_id)`).
- **Labels:** **56 discourse-quality variables × 5 different open-weight LLMs**, one pass each — the **same five models, same codebook (v2.0-frozen), same prompt design as Bluesky**.
- **Shape:** 458 columns = **10 context** (`comment_id`, `subreddit`, `created_utc`, `comment_score`, `comment_len`, `subreddit_description`, `op_title`, `op_body`, `parent_text`, `comment_text`) + **448 score** (56 × 8).
- **Prompt:** adds a `[SUBREDDIT]` line; body as `[ORIGINAL POST] / [PARENT COMMENT] / [TARGET COMMENT]`. Context limit raised to **32,768 tokens** (vs 2,048 on Bluesky) because Reddit prompts carry the full post + parent.
- **Reliability:** mean ordinal Krippendorff's α = **0.29** (0.10–0.54) — slightly higher than Bluesky's 0.25, possibly because Reddit comments are longer and all political (the domain the codebook was written for). gptoss failure rate is higher here (0.35 vs 0.23).
- **Reserved holdout:** a 2,570-comment sample across 19 subreddits exists and is **not scored** in this release. Author handles (`comment_author`) were **removed**; per-author work needs a rejoin on `comment_id`.
- **Important v1 → v2 differences** (critical for our existing Reddit repos):
  - v1 (May 2026) = **53 variables**, **one** model (Qwen3.5-35B-A3B, 5 passes at T=0.7); columns `{var_id}` (mean) + `{var_id}_std` (SD over passes); 116 columns; `codebook_v1.json`.
  - v2 = 56 variables (splits E1, I1, P5, P6 into `+`/`−`; **drops I7**), 5 models, 1 pass each; `__sd` is now **between-model disagreement** (not sampling noise); reworded definitions + explicit presence test.
  - Text changed: v1 stored literal `\n` and HTML entities; v2 decoded text. ~29,880 rows differ in `comment_text`. **Join versions on `comment_id`, never on text.**

---

## 3. Direct comparison (the two are deliberately paired)

| | Bluesky | Reddit v2 |
|---|---|---|
| Variables | 56 (codebook v2.0-frozen) | 56 (same codebook) |
| Labellers | same 5 | same 5 |
| Score columns | 5 per-model + mean + disagreement + n_models | 5 per-model + mean + sd + n_models |
| Context columns | 6 | 10 (adds subreddit, score, op fields) |
| Records | 467,125 | 72,619 |
| Window | 48 h (2025-06-01→02) | 2007→2025, 633 subreddits |
| α (mean) | 0.25 | 0.29 |
| Context limit (labeller) | 2,048 | 32,768 |
| Prompt extras | no `[SUBREDDIT]` | `[SUBREDDIT]` line |
| Author field | recoverable from `comment_id` (AT URI) | **removed** |

The card states the two datasets "can be compared directly" — codebook, prompts and models are identical.

## 4. What this means for the planned Reddit project

1. **The planned project is Reddit v2**: 56 variables × 5 labellers, i.e. the Bluesky design ported to Reddit. It is **not** the same dataset as the existing `DiscourseQuality_53Dims_reddit_data` / `DiscourseQuality_ablation_reddit`, which use **v1** (53 variables, single Qwen labeller, mean/std over 5 passes).
2. **Do not reuse the v1 code/columns.** Load `reddit-political-discourse-quality-v2.parquet` and build targets as `{var}__{labeller}` (280 targets).
3. **Split strategy changes.** The Bluesky pipeline relied on an author-DID 80/10/10 split, but Reddit v2 has no author field. Options: (a) temporal 80/10/10, (b) subreddit-grouped split, (c) rejoin authors via `comment_id` from the source/v1. This must be decided before modelling and documented.
4. **Text length.** Reddit text is longer; the labellers used a 32k context, but a DeBERTa-v3-large classifier is capped. Choose and justify a truncation/pooling strategy (the old Reddit and Bluesky code used 512 tokens; pooling differs: CLS for Plain, mean for PLE).
5. **Task axis decision.** From the earlier audit: the Bluesky full run defines tasks = **labellers** (5 towers × 56), while the Bluesky ablation defines tasks = **dimensions** (N towers × 1). For a clean, cross-platform thesis, pick one axis and use it on **both** platforms.
6. **Missing cells.** gptoss fails more on Reddit (0.35); mask NaN targets consistently (Bluesky used `nan_to_num` + masks, but the full and ablation losses were normalised differently — see the Bluesky findings folder).
7. **Reuse the good parts of the Bluesky pipeline**: per-labeller Task A baseline, unified Task C PLE, gate analysis, per-dimension reporting. But apply the fixes from the earlier audits (fixed seed, uniform grad clipping, uniform validation cadence, consistent loss).
8. **Reserved holdout.** A 2,570-comment untouched sample exists; do not train on it.

## 5. Bottom line

- `56_bluesky_discourse.pdf` and `56_reditt_discourse.pdf` are the **dataset cards** for the lab's paired 56-variable, 5-labeller codebook — Bluesky and Reddit v2.
- They define the **new Reddit task** (v2): the same 56×5 design as Bluesky, deliberately cross-comparable.
- The user's existing Reddit repos are on **v1 (53×1)** and are therefore a *different dataset* from the planned work.
- The main open design questions for the new Reddit project are the **split** (no author column) and the **task axis** (labeller vs dimension), plus text truncation because Reddit is longer than Bluesky.

> Note: duplicates of both PDFs also exist in `Thesis_projects/` (identical MD5). The rendered page images used for this review are in `Downloads/_pdf_extract/` (`bluesky_pages/`, `reddit_pages/`).
