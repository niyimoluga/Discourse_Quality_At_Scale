# 10 — Final locked spec: fp32 Dense (Task A) for Bluesky + Reddit

Status: **approved to implement**, with 4 open decisions listed at the end.

---

## Shared training loop (identical on both platforms)

| Item | Value |
|---|---|
| Backbone | `microsoft/deberta-v3-large` |
| Encoder dtype | `torch.float32` (explicit) |
| Precision | pure fp32 — **no** `autocast`, **no** `GradScaler` |
| TF32 | disabled: `torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False` |
| Pooling | `[CLS]` (`last_hidden_state[:, 0, :]`) |
| Head | `1024→512→GELU→Drop(0.1)→256→GELU→Drop(0.1)→56→Sigmoid` |
| Models | 5 independent models, one per labeller (`qwen3.5, gemma4, mistral3.2, gptoss, granite4.2`) |
| Loss | `F.mse_loss(logits*mask, safe_labels*mask)` (masked entries stay in denominator) |
| Optimizer | AdamW, `lr=2e-5`, `weight_decay=0.01` |
| Batch size | 8 |
| Epochs | 4 |
| Scheduler | `CosineAnnealingLR(T_max = len(train_loader)*epochs)` |
| Gradient clipping | 1.0, applied directly before `optimizer.step()` |
| Seed | 42; `torch.manual_seed`, `np.random.seed`, `torch.cuda.manual_seed_all`, `cudnn.deterministic=True` |
| Logging | every 50 steps |
| Validation | every 500 steps |
| Checkpoint | `best_model.pt` = lowest validation loss |
| Metrics | per-dimension R², MSE, MAE, Pearson r → averaged |
| Aggregation R² | `sklearn.r2_score` per dimension on test predictions (matches Bluesky) |

## Bluesky Task A

| Item | Value |
|---|---|
| Dataset | `idealab-cs2/bluesky-discourse-quality` (English; own language flags) |
| Template | `[THREAD ROOT] {root_text} [PARENT] {parent_text} [TARGET POST] {comment_text}` |
| Truncation | standard 512, right/`longest_first` |
| Split | Author-DID 80/10/10 (`splits_author_temporal.parquet`, `split_author`) |
| Output | `task_A_{labeller}_fp32/` |
| Baselines | reuse existing (precision does not affect baselines) |

## Reddit Task A (v2)

| Item | Value |
|---|---|
| Dataset | `idealab-cs2/reddit-political-discourse-quality` v2, `lang == "en"` → 71,220 rows |
| Template | `[SUBREDDIT]: r/{subreddit}[ — {desc}]` · `[ORIGINAL POST]: {op_title}[: {op_body}]` · `[PARENT COMMENT]: {parent_text}` · `[TARGET COMMENT]: {comment_text}` |
| Empty fields | pass raw (`""` stays empty; `[deleted]` stays `[deleted]`) |
| Truncation | per-field token budgets **24 / 88 / 120 / 240** = 472 content, head+tail per field, then assert ≤ 512 |
| Split (primary) | `(subreddit, year)` stratified 80/10/10 |
| Split (robustness) | subreddit-grouped 80/10/10, greedy bin-packed by comment count |
| Exclusions | reserved 2,570-comment / 19-subreddit holdout |
| Output | `task_A_{labeller}_fp32/` |
| Baselines | Mean / BoW+Ridge / TF-IDF+Ridge on the comment-level split |
| VAR_IDS | exact 56 vars with U+2212 (−), no `I7`, frozen |

---

## Pre-tokenisation design

1. Build the input string **once per platform/split/truncation config**.
2. For Reddit, apply the per-field budgets **at token level**: tokenise each field to its budget (head+tail if over), strip per-field specials, assemble, add a single `[CLS]`…`[SEP]`.
3. Tokenise with `padding=False` (keep variable length) → the collator pads dynamically per batch.
4. **Cache to disk** (e.g. `tokenized_cache/{platform}_{split}_{trunc}.arrow`) so a crash does not re-tokenise and so **all 5 labellers share it**. Store `input_ids` + `attention_mask`; keep the per-labeller labels separate (row-aligned).
5. `assert len(ids) <= 512` for every example.

## Execution steps

1. Patch `phase4_train_task_a_update.py` → `phase4_train_task_a_fp32.py`:
   remove `autocast`/`GradScaler`, add `dtype=torch.float32`, add TF32-disable flags, `--batch_size 8 --epochs 4`, output `_fp32`, pre-tokenise Dataset.
2. **Smoke test** one labeller (Qwen): cap at ~100 steps; check s/step, `nvidia-smi` peak, finite loss/grad, no NaN. (Optionally set `EVAL_STEPS=50` for the smoke run to exercise validation.)
3. If speed/VRAM OK, launch all 5 Bluesky labellers (parallelise across GPUs).
4. Write + run the matching Reddit `phase3_train_dense_fp32.py` for 5 labellers.
5. Run the aggregation scripts → test R²/MSE/MAE/Pearson; build the cross-platform tables.

---

## Open decisions (before coding)

1. **A/B framing.** Old Bluesky was fp16 + batch 16; new is fp32 + batch 8. If you compare old vs new, that is *precision + batch*, not precision. Either add one control cell, or frame it as "new pipeline vs old". Decide.
2. **TF32 off.** True fp32, but on H200 TF32-off is a large speed hit on top of batch-8 doubling — realistically ~4–6× the old wall-clock. Confirm it is worth it (it is defensible for an exact-fp32 claim; it is not needed for cross-platform *consistency*, only for numerical exactness).
3. **Bluesky truncation check.** Confirm the target is never cut: measure the right-truncation rate on Bluesky (should be ~0, but verify).
4. **Wall-clock budget + parallelism.** Get the smoke-test s/step, multiply by ~179,800 (Bluesky) / ~28,500 (Reddit) steps, and decide GPU scheduling.
