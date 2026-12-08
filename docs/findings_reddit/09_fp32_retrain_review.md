# 09 — Review: pure-fp32 retrain (Bluesky Task A + Reddit Task A)

## Verdict

The direction is right: dropping AMP removes the fp16/GradScaler instability, and making the **training loop identical across platforms** is the correct move for a clean cross-platform comparison. But there are three things to fix/decide before launching.

---

## 🔴 1. The "fp16 vs fp32" comparison is confounded — you changed two variables

- Old Bluesky Task A = **fp16 + batch 16**.
- New = **pure fp32 + batch 8**.

Comparing old vs new measures **precision + batch size** together, and batch 16→8 also **doubles the optimizer step count** (and the cosine schedule length). You cannot attribute any difference to fp32.

**Fix (pick one):**
- If you want a precision A/B: run **one** control cell (e.g. one labeller at **fp16 + batch 8**, or **fp32 + batch 16**) so precision is isolated.
- If batch 8 is simply the new canonical (e.g. fp32 memory), then **don't frame the comparison as "fp32 vs fp16"** — frame it as "new pipeline vs old pipeline" and say so in the limitations.

Note: the old Task A is already effectively fp32 (it ran with `GradScaler` and completed, so the encoder was fp32). So expect small differences; most of the change will be the batch/cadence, not precision.

## ⚠️ 2. "Identical except template and split" isn't quite true

The training loop is identical, but the **data processing still differs** in two ways:
- **Truncation/assembly**: Reddit uses per-field budgets (32/96/128/256); Bluesky uses plain `max_length=512` truncation. Decide whether Bluesky stays plain or also gets budgets. Document it as a third difference.
- **Teacher context gap**: Bluesky labellers saw up to 2,048 tokens; Reddit labellers up to 32,768. Both students see 512. This is a real confound for "richer context" and belongs in the limitations.

Also decide what "pure float32" means on the GPU:
- By default, Ampere/Hopper may use **TF32** for matmuls (`torch.backends.cuda.matmul.allow_tf32`), which is *not* full fp32.
- If you want true fp32 numerics, set `allow_tf32 = False` for both matmul and cudnn — **and use the same setting in both platforms**.

## ⏱️ 3. Compute budget — batch 8 + fp32 is roughly 3–4× the old wall-clock

- Batch 16→8 **doubles the optimizer steps**.
- fp32 loses the tensor-core speedup (**~1.5–2× slower per step**).
- Combined ≈ **3–4×**.

Estimated step counts (4 epochs, `T_max = len(train_loader)*4`):
- **Bluesky**: train ≈ 359,570 → ~44,947 batches/epoch → **~179,800 steps** (vs ~89,900 at batch 16).
- **Reddit**: English 71,220 → train ≈ 56,976 → **~28,500 steps**.

So Reddit is cheap; **Bluesky × 5 labellers is the expensive part**. Run a timed smoke test (100 steps) on one labeller to get the real s/step before committing the other four, and decide whether you need `num_workers=4` + **pre-tokenisation** (you now take ~2× the steps, so the on-the-fly tokenizer in `__getitem__` will matter).

---

## Exact code changes for the Bluesky Task A re-run

Reference lines in `phase4_train_task_a_update.py`:

| Original | Change |
|---|---|
| L12 `from torch.cuda.amp import autocast, GradScaler` | delete |
| L82 `AutoModel.from_pretrained(BACKBONE)` | `..., dtype=torch.float32` (or `torch_dtype=` on older transformers) |
| L170 `scaler = GradScaler()` | delete |
| L195 `with autocast():` | remove (run forward normally in fp32) |
| L199 `scaler.scale(loss).backward()` | `loss.backward()` |
| L202 `scaler.unscale_(optimizer)` | delete |
| L203 `clip_grad_norm_(..., 1.0)` | keep, but call directly before `optimizer.step()` |
| L205–206 `scaler.step` / `scaler.update` | replace with `optimizer.step()` |
| L207 `scheduler.step()` | keep |
| `--batch_size` | 8 |
| `--epochs` | 4 (default is 1) |
| output dir | `task_A_{labeller}_fp32` |
| aggregation script | repoint at the `_fp32` dir (or copy predictions) |

Additional keeps:
- Same split file (`splits_author_temporal.parquet`) and same `split_author` column.
- Same loss `F.mse_loss(logits*mask, safe_labels*mask)`.
- Same `seed_everything` (torch + numpy + cuda + `cudnn.deterministic=True`) in **both** scripts, so the seed behaviour is truly identical.
- Same `LOG_STEPS=50`, `EVAL_STEPS=500`, best-by-val-loss, sklearn R² aggregation.

## Reddit Task A
Same fp32 loop; add `Allow_TF32=False` decision; per-field budgets with the overhead-safe numbers (see doc 08); `(subreddit, year)` stratified split; output `task_A_{labeller}_fp32`.

## Minor
- Add **MAE** to the metrics aggregation (Bluesky already reports it).
- Keep the old fp16 artifacts; write new ones to `_fp32` so the comparison is reproducible.
- Pre-tokenise once across the 5 labellers (inputs identical).
- One canonical `BASE_DIR` for both platforms' runs.

## Bottom line

Approve going pure fp32 and unifying the loop. Before launch: (1) decide whether the old-vs-new comparison is "precision" or "pipeline" (and add a control if precision), (2) state TF32 on/off and use it in both, (3) budget for ~3–4× wall-clock on Bluesky and smoke-test one labeller first.
