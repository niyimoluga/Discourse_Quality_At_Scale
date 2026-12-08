# 11 — fp32 / fp16 / bf16 / TF32, truncation audit, and budget

## 1. Precision options — pros and cons

| Option | Storage | Math format | Speed (H200) | Memory | Stability | Needs GradScaler |
|---|---|---|---|---|---|---|
| **fp16 (AMP)** | 16-bit | 10-bit mantissa, 5-bit exp | fastest tensor-core | lowest | **fragile** — overflow/underflow, loss spikes; DeBERTa-v3 is known to be sensitive | yes |
| **bf16** | 16-bit | 8-bit mantissa, 8-bit exp (= fp32 range) | fastest tensor-core | lowest | **very stable** (no scaler needed) | no |
| **fp32 + TF32** | 32-bit | 10-bit mantissa matmul, fp32 elsewhere | fast (tensor cores) | 2× fp16 | stable | no |
| **fp32 (true, TF32 off)** | 32-bit | IEEE fp32 everywhere | **slowest** | 2× fp16 | most exact | no |

**Why your colleague's advice (avoid fp16) is sound:** the Bluesky README documents that DeBERTa-v3 + fp16 + `GradScaler` is a real failure mode (the encoder can load as fp16, and `GradScaler` cannot unscale fp16 gradients). Removing fp16 removes that class of problem.

**The nuance:** "fp32" is two different things depending on TF32:
- **TF32 on** = fp32 storage, tensor-core matmuls at ~10-bit mantissa. ≈ fp16-level matmul speed, no scaler, very stable. This is what most people mean by "fp32 training" on NVIDIA GPUs.
- **TF32 off** = true IEEE fp32. Slowest, most exact.

**PyTorch defaults (important):**
- `torch.backends.cuda.matmul.allow_tf32` → **False** by default (since PyTorch 1.12).
- `torch.backends.cudnn.allow_tf32` → **True** by default.
- So "use the default" is *mixed*: slow matmuls but TF32 convolutions. Don't rely on the default — set both explicitly and use the **same setting in both platforms**.

**Recommendation:**
- If the real goal was *stability*, not a precision benchmark: **TF32 on** (`allow_tf32=True` for matmul and cudnn) recovers most of the speed at negligible quality cost. It is the pragmatic choice here.
- If you want to be able to write "we trained in full fp32": set **TF32 off** and accept ~4–6× the old wall-clock.
- If speed becomes the blocker: **bf16** is the modern default (fp32-like range, no scaler, tensor-core speed) — but that is a third precision, so it must be identical across Bluesky and Reddit, and re-justified to your colleague.

Either way: pick one, write it in both scripts, and record it in the config.

## 2. TF32 "default on" — what that means concretely

If you literally do nothing, matmul TF32 is **off** and cudnn TF32 is **on** in current PyTorch. To make TF32 explicitly on (faster), add near the top of both scripts:

```python
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
# PyTorch 2.x alternative:
# torch.set_float32_matmul_precision("high")   # "highest" == true fp32
```

To force **true fp32**, set both to `False`.

## 3. Bluesky truncation — already answered by the repo

The Bluesky phase-1 artifact `codes/phase1_artifacts/09_context_availability.json` (computed on all 467,125 rows) already says:

| metric | value |
|---|---|
| full input tokens p50 / p95 / p99 (approx) | 136 / 220 / **232** |
| full input chars max | 1,445 (≈ 361 tokens) |
| **% exceeding 512 tokens (approx)** | **0.0 %** |
| % exceeding 384 tokens | 0.0 % |
| % exceeding 256 tokens | 0.023 % |

So the char/4 approximation suggested Bluesky fits in 512. **Correction after the exact tokenizer audit (see doc 12):** the real figures are **0.118 % of rows over 512** and **0.06 % of targets fully cut** — rare but nonzero. Standard right-truncation is still fine for Bluesky; just document the 0.06 %.

### Verify exactly (both platforms)

I wrote a runnable audit: [`audit_truncation.py`](audit_truncation.py).

```bash
huggingface-cli login   # dataset is gated

# Bluesky: reports full-input lengths, target lengths,
# % over 512, % target partially/fully cut
python audit_truncation.py --platform bluesky --sample 50000 --out audit_bluesky.json

# Reddit: reports per-field lengths, % over each budget,
# assembled length with overhead, % assembled over 512
python audit_truncation.py --platform reddit --sample 50000 \
    --budgets 24 88 120 240 --out audit_reddit.json
```

Use `--sample 0` for the full set. What to look for:
- Bluesky: measured `pct_rows_over_512 = 0.118 %`, `pct_target_fully_cut = 0.06 %` → right truncation is safe (rare, document it).
- Reddit: `pct_assembled_over_512` = 0 → the 24/88/120/240 budgets + overhead fit; and `pct_field_over_budget` tells you how often each field is head/tail-truncated.

## 4. Wall-clock and GPU scheduling

**Protocol:**
1. Run the smoke test on one labeller (Qwen), ~100 steps. Record:
   - `s/step` after warmup (the script's log timestamps, or `time` around the loop),
   - peak VRAM: `torch.cuda.max_memory_allocated()/1e9` GB, and `nvidia-smi` during the run.
2. Plug into [`budget_calc.py`](budget_calc.py):

```bash
python budget_calc.py --sec_per_step 0.45 --train_size 359570 --jobs 5 --gpus 4 --jobs_per_gpu 1
```

**Illustrative output** (placeholder `s/step = 0.45`; replace with your measurement):

| run | steps/job | hours/job | total serial | wall @4 slots |
|---|---:|---:|---:|---:|
| Bluesky (train 359,570) | 179,788 | 24.3 h | 121 h | **30.3 h** |
| Reddit (train 56,976) | 28,488 | 3.9 h | 19 h | **4.8 h** |

Scheduling notes:
- `jobs_per_gpu` = `floor(free_VRAM / peak_VRAM)` from the smoke test. With batch 8 + dynamic padding, DeBERTa-large fp32 usually fits 1–2 jobs per 40–140 GB GPU.
- Prefer **one job per GPU** while you are still validating correctness; pack later.
- Budget for validation passes: the estimator already adds 8 % (`--eval_overhead`); raise it if you validate more often.
- Run Bluesky and Reddit jobs in parallel if GPUs allow — Reddit is small and can backfill.
- If `s/step` makes Bluesky >~2 days, revisit TF32 on / bf16 (Section 1).

## 5. Decisions to record

- [ ] TF32: **on** (fast, ≈fp32) or **off** (exact fp32) — and set identically in both scripts.
- [ ] If you keep the old-vs-new Bluesky comparison: frame it as "new pipeline vs old", or add one control cell (batch or precision only).
- [ ] `s/step`, peak VRAM, `jobs_per_gpu`, and the resulting wall-clock — record in the run log.
