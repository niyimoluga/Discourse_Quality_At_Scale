# Reddit v2 Dense config vs Bluesky Task A (Plain) — exact check

Reference = `DiscourseQuality_56Dims_bluesky_data/codes/phase4_train_task_a_update.py` (the script the README runs with `--epochs 4`).
Your locked list = the Reddit v2 "Dense / Task A mirror" plan.

## Verdict

Your **training hyperparameters match Bluesky Task A almost exactly**. Three items differ, all of them *intentional or necessary* platform adaptations rather than mistakes:

1. **Forced float32** — Bluesky Task A does **not** force the encoder dtype; it calls `AutoModel.from_pretrained(BACKBONE)` and relies on the library default. It is **Task C (`update1b`)** that forces `dtype=torch.float32`. Keep your explicit fp32: it reproduces the *effective* Task A regime (Task A completed with `GradScaler`, so its encoder was fp32 in practice) and is required if you run transformers v5.
2. **Input template** — Task A's template is `[THREAD ROOT] <root_text> [PARENT] <parent_text> [TARGET POST] <comment_text>`, with **no subreddit and no OP title/body field**. Your Reddit-specific template includes Subreddit + OP. This is a deliberate deviation; document it.
3. **Split** — Task A used an **author-DID 80/10/10 split** (plus a temporal split). Reddit v2 **removed author handles**, so a strict author split is not possible from the released file. You must choose a split strategy.

## Line-by-line

| Setting | Your locked list | Bluesky Task A (actual) | Match |
|---|---|---|---|
| Backbone | `microsoft/deberta-v3-large` | same | ✅ |
| Encoder dtype | forced float32 | **not forced** (default); Task C forces fp32 | ⚠️ deviation (keep, it is safer) |
| Pooling | CLS | `out.last_hidden_state[:, 0, :]` (CLS) | ✅ |
| Input template | Reddit-specific (Subreddit, OP, Parent, Target) | `[THREAD ROOT] / [PARENT] / [TARGET POST]` | ❌ different string |
| Max length | 512 | 512 | ✅ |
| Padding | dynamic | `padding="longest"` per batch | ✅ |
| Head | 1024→512→256→56 + Sigmoid | `1024→512→GELU→Drop(0.1)→256→GELU→Drop(0.1)→56→Sigmoid` | ✅ **if** you keep GELU + Dropout(0.1) |
| Loss | Unweighted Masked MSE (Task A style) | `F.mse_loss(logits*mask, safe_labels*mask)` | ✅ (confirm it is this formula, **not** Task C's `sum/(mask.sum())`) |
| Optimizer | AdamW | AdamW | ✅ |
| LR | 2e-5 | 2e-5 (CLI default) | ✅ |
| Weight decay | 0.01 | 0.01 (hard-coded) | ✅ |
| Batch size | 16 | 16 (CLI default) | ✅ |
| Epochs | 4 | CLI default is **1**, real run used **4** | ✅ (matches the real run) |
| Scheduler | CosineAnnealingLR | `CosineAnnealingLR(T_max=len(train_loader)*epochs)` | ✅ |
| AMP | fp16 + GradScaler | `torch.cuda.amp` autocast + GradScaler | ✅ (functionally same) |
| Gradient clipping | 1.0 | `clip_grad_norm_(..., 1.0)` after `scaler.unscale_` | ✅ |
| Seed | 42 + `cudnn.deterministic=True` | `seed_everything(42)`: `torch.manual_seed`, `np.random.seed`, `torch.cuda.manual_seed_all`, `cudnn.deterministic=True` | ✅ (Task A does not seed Python `random`) |
| Validation | every 500 steps | `EVAL_STEPS = 500` | ✅ |
| Logging | every 50 steps | `LOG_STEPS = 50` | ✅ |

## Things your list does not specify but that Task A did

- **One model per labeller.** Task A trains a separate Plain model per labeller (five models), each outputting 56 dims. Your `...→56` head implies this, but confirm: it must be 5 independent dense models, not one 280-output model.
- **Variable set.** Use the Bluesky/Reddit-v2 56 `VAR_IDS` exactly (17 reasoning + 12 conflict + 7 epistemic + 8 interaction + 12 democratic preconditions). This already matches the Reddit v2 codebook; do **not** reuse the v1 53-dimension list.
- **Target columns.** `f"{var}__{labeller}"` for the 5 labellers.
- **Best-checkpoint rule.** Task A selects the lowest `eval/loss` and saves `best_model.pt`; final test predictions are produced from that checkpoint.
- **Test outputs.** Task A writes both author-test and temporal-test prediction CSVs; metrics are computed later by an aggregation script (mean per-dimension R² via `sklearn.r2_score`).
- **DataLoader.** `num_workers=4`; dynamic collator; tokenizer `truncation=True, max_length=512`.
- **Paths / infra.** Task A hard-codes `BASE_DIR = /data/nfs/larry/runs_time` and W&B project `56-dims-regression`. Point these at `~/56_dims_reditts`.
- **NaN handling.** Reddit v2 has a higher gptoss failure rate (0.35), so masked MSE is essential and the mask must be applied identically in train and validation.

## Recommended decisions before you launch

1. **Force float32** on the encoder (as you listed) — yes, keep it.
2. **Fix the exact input string.** Either
   - strict-structure mirror: `[THREAD ROOT] {op_title}: {op_body} [PARENT] {parent_text} [TARGET POST] {comment_text}`, or
   - Reddit-v2 labeller-style: `[SUBREDDIT] r/{subreddit} — {subreddit_description} [ORIGINAL POST] {op_title}: {op_body} [PARENT COMMENT] {parent_text} [TARGET COMMENT] {comment_text}`.
   Pick one, write it down, and use it unchanged for every labeller.
3. **Choose the split** (no author column): temporal 80/10/10, subreddit-grouped, or rejoin authors via `comment_id`. This is the biggest non-mirrorable item.
4. **Add the dropout/GELU** to the head so it matches Task A exactly.
5. **Use the exact Task A loss formula** `F.mse_loss(logits * mask, safe_labels * mask)` (masked entries kept in the denominator), not the per-labeller `err.sum()/mask.sum()` used by Task C.

## Bottom line

- Matching to Task A: backbone, CLS pooling, 512 + dynamic padding, head shape (with GELU/Dropout), Task-A masked MSE, AdamW 2e-5 / wd 0.01, batch 16, 4 epochs, cosine, AMP + GradScaler, clip 1.0, seed 42 + deterministic, eval every 500, log every 50.
- Not literally identical: forced float32 (from Task C), Reddit-specific template (Task A had none), and the split (author split unavailable).
- None of the three breaks the comparison as long as they are **declared** and applied consistently across all five labellers.
