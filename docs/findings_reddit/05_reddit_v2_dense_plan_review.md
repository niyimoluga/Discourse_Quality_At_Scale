# Design review — Reddit v2 Dense (Task A mirror) plan

## Overall verdict

The **locked parameter list is now an exact Task A mirror** (model, head, loss, optimizer, batch, epochs, scheduler, AMP, clipping, seed, eval/log cadence, CLS pooling, 512 + dynamic padding, 5 independent models). The three earlier deviations are correctly handled: forced fp32 is declared, the Reddit template is the platform-appropriate one, and the split is chosen with an explicit rationale.

The weaknesses are in **methodology around the split and the cross-platform claim**, plus a set of underspecified-but-important details.

---

## 1. Locked parameters — clean

| Item | Status |
|---|---|
| Backbone + `dtype=torch.float32` | ✅ (explicit; matches Task C's safety fix, effective Task A regime) |
| CLS pooling | ✅ matches Task A code |
| Head `1024→512→GELU→Drop(0.1)→256→GELU→Drop(0.1)→56→Sigmoid` | ✅ exact |
| 5 independent models | ✅ exact (one per labeller) |
| `F.mse_loss(logits*mask, safe_labels*mask)` | ✅ exact Task A formula |
| AdamW 2e-5 / wd 0.01, batch 16, 4 epochs | ✅ exact |
| Cosine `T_max=len(train_loader)*4` | ✅ exact |
| AMP fp16 + GradScaler, clip 1.0 after `unscale_` | ✅ exact |
| Seed 42 + `cudnn.deterministic=True` | ✅ exact (Task A also seeds numpy + `cuda.manual_seed_all`) |
| Log 50 / eval 500 / best by val loss | ✅ exact |

Two small notes:
- `dtype=torch.float32` is the **transformers-v5** keyword. On older transformers it is `torch_dtype=`. Confirm the installed version, or pass it defensively.
- Task A does not seed Python's `random` or set `PYTHONHASHSEED`. For a literal mirror, replicate Task A's `seed_everything` exactly; nothing extra is needed.

## 2. Data & input

Good: English filter, missingness analysis, subreddit normalization, grouped split, saved splits + sample JSON.

Points to resolve:
1. **Language filter (resolved).** A language label is available: `en` 71,220 / `unknown` 428 / `fr` 127 / `af` 86 / `de` 82 / `nl` 71 / `no` 56 / `da` 54 / `es` 49 / `it` 43 (+ others). Keep `lang == "en"` → **71,220 rows**; drop `unknown` and non-English before the split. Record whether `lang` is a released column or your own detector output, and save a flags parquet if detector-based.
2. **Template characters must match the labellers.** The card's template uses an **em dash** `—` in `[SUBREDDIT]: r/{subreddit} — {subreddit_description}`; you wrote a hyphen. Use the same character the labellers saw, or state the deviation.
3. **Missing-field literals change the input vs the label source.** The card's prompt is `[ORIGINAL POST]: {op_title}: {op_body}`; link posts have an empty `op_body`, so the labeller saw an empty tail, not `[empty]`. Passing sentinels is a defensible classifier choice, but it is a deviation — pick one convention and freeze it.
4. **Don't lowercase the subreddit in the template.** Reddit subreddit casing is part of the text the labellers saw. Create a separate `subreddit_norm` for grouping, and keep the original `subreddit` for the prompt.
5. **Reserved holdout.** The card says a 2,570-comment holdout across 19 subreddits exists and is unscored. Confirm it is not in the v2 parquet you split, or exclude it explicitly.

## 3. Split — the biggest methodological issue

Subreddit-grouped 80/10/10 is **not equivalent** to Bluesky's author-DID split:

- Bluesky test = **unseen users**, same global community.
- Reddit test = **unseen subreddits**, i.e. an additional cross-community domain shift.

So Reddit R² will likely be lower partly because the *evaluation is harder*, not because the task is harder. That directly confounds Phase 4's "was Reddit easier to learn?".

Also:
- Group-splitting by subreddit can produce **badly imbalanced** train/val/test sizes, because comment counts per subreddit vary enormously. Use `GroupShuffleSplit` or a greedy bin-packing assignment that balances **comment counts**, not subreddit counts.
- The sampling already stratified by `subreddit × year × half × post_tercile`; preserve that structure when splitting where possible.
- Verify zero subreddit overlap between splits, and report per-split score distributions (mean/SD, α) so the domain shift is quantified.

Recommendation: treat **comment-level stratified random split** (same-distribution, unseen items) as the *primary* cross-platform-comparable split, and **subreddit-grouped** as a labelled robustness check. Or report both and be explicit. Since `comment_author` is unavailable in v2, author leakage cannot be controlled either way — so a comment-level split is not obviously worse than a group split for the comparison, and it matches Bluesky's "same community, unseen items" grain far better.

## 4. Baselines (Phase 2)

Mirror the Bluesky baseline protocol exactly: same split, same NaN masking, per-labeller, per-dimension R² averaged, `sklearn.r2_score`. Save a tidy CSV with `Model, Labeller, Mean_R2, Mean_MAE, Mean_Pearson` (the Bluesky format). Note that TF-IDF was surprisingly strong on Bluesky (0.08–0.19) — expect the same here, which makes the Dense lift the headline.

## 5. Training (Phase 3)

- **Pre-tokenize once.** The input text is identical across the five labellers; only labels differ. Task A re-tokenizes in `Dataset.__getitem__`, so mirroring that would tokenize the corpus **five times**. Cache `input_ids`/`attention_mask` once and attach the five label vectors.
- **Storage.** Each `model.state_dict()` for DeBERTa-large is ~1.7 GB. Task A writes `best_model.pt` + `checkpoint_epoch_{1..4}.pt`. Five labellers → ~42 GB on NFS. Decide whether you need the per-epoch checkpoints; at minimum clear them after each labeller.
- **DataLoader limits.** Add `ulimit -n 65535`, `torch.multiprocessing.set_sharing_strategy("file_system")`, and `persistent_workers=True` (the Bluesky README flags this; only Task C did it).
- **Best-checkpoint metric**: confirm it is the lowest masked `eval/loss` (mean over val batches), exactly as Task A.
- **Naming**: one prediction file per labeller, e.g. `reddit_test_predictions_{labeller}.csv`. The Bluesky name `test_predictions_author.csv` is meaningless here (no author split).
- **Smoke-test one labeller first** (e.g. `mistral3.2`), confirm it beats TF-IDF, then launch the remaining four.
- **Output paths**: `BASE_DIR = /data/nfs/larry/runs_time/56_dims_reditts/task_A_{labeller}/` (code repo in `~/56_dims_reditts`, outputs on NFS).

## 6. Phase 4 — the cross-platform claim does not hold as written

"Did richer context + higher agreement make Reddit easier to learn?" mixes at least six changes between platforms:

| Factor | Bluesky | Reddit v2 |
|---|---|---|
| Split | author-disjoint, same community | (planned) unseen subreddits |
| Template | THREAD ROOT/PARENT/TARGET | SUBREDDIT/OP/PARENT/TARGET |
| Text length vs 512 | shorter (median ~136 tok) | longer, more truncation |
| Label domain | general feed (codebook out-of-domain) | political (in-domain) |
| Score distribution | e.g. gptoss 85% zeros | different base rates |
| Agreement | 0.25 | 0.29 |

So a Reddit↑ or Reddit↓ result cannot be attributed to context or α. To actually test those claims:

1. **"Richer context" → do it within Reddit.** Ablate the template: with vs without `[SUBREDDIT]` + `[ORIGINAL POST]`, everything else fixed. That is the clean experiment.
2. **"Higher agreement → easier to learn" → do it within each platform.** Correlate per-variable α (available in both cards / `inter_model_alpha.csv`) against per-variable R² for each platform, then compare slopes. That is testable; the cross-platform mean-α comparison is not.
3. **Cross-platform table** is still valuable, but present it descriptively and **per-dimension** (same codebook variable, same labeller), with a paired Reddit−Bluesky R² distribution and bootstrap CI. State the split/template confounds explicitly.
4. Report **MSE and MAE alongside R²**; R² is unstable under heavy zero-inflation.

**Terminology correction:** α here is **inter-model** agreement (among the five LLMs), not human inter-annotator agreement. Both cards explicitly say labels are LLM-generated and not human-validated. The thesis should not call it human agreement.

## 7. Minor

- Correcting an earlier note: gptoss "failure" 0.35 vs 0.23 is a **percentage of cells** (it scored 99.65% / 99.77%), not a 35% failure — missingness is negligible.
- W&B entity/project is hard-coded in the source; repoint or set `WANDB_MODE=offline`.
- Freeze a `codebook` hash and the exact `VAR_IDS` list; once frozen, never edit.

## Bottom line

The locked training configuration is correct and faithful. Before running:
1. Decide the split (comment-level vs subreddit-grouped) and be explicit about the cross-platform confound.
2. Record the `lang` field provenance, save the English-only (71,220-row) subset, and confirm `unknown` is dropped.
3. Freeze the exact template string (em dash, empty/`[deleted]` handling, original subreddit casing).
4. Move the "richer context" and "α → learnability" tests to **within-platform** experiments; describe the cross-platform table as descriptive.
5. Pre-tokenize once and manage the ~42 GB checkpoint budget.
