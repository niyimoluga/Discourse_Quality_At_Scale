# 13 — Measured smoke-test results + next steps

Real measurements, batch 8, fp32 storage, `mistral3.2`, 20k sample, 100 steps.
`loop_s_per_step` = wall time per step including data loading (use for budgeting).

| run | TF32 | loop s/step | peak alloc | peak reserved | est h/job* |
|---|---|---:|---:|---:|---:|
| Reddit | off | 0.3559 | 25.85 GB | 36.47 GB | 2.82 |
| Reddit | **on** | **0.2627** | 25.85 | 36.47 | 2.08 |
| Bluesky | off | 0.2344 | 27.19 | 34.42 | 11.70 |
| Bluesky | **on** | **0.1639** | 27.19 | 34.42 | 8.18 |

\* the JSON estimate excludes validation overhead; `budget_calc.py` adds 8 % → **Bluesky 8.84 h/job, Reddit 2.25 h/job** (TF32).

## Findings

1. **TF32 is a clean win here.** Speed-up **1.35× (Reddit)** and **1.43× (Bluesky)**, with the loss trajectory essentially identical (e.g. Reddit step 50: 0.1181 vs 0.1177; step 100: 0.0709 vs 0.0711; Bluesky identical to 4 dp). For a *stability* fix (not a precision benchmark), **enable TF32** and just document: "fp32 storage; TF32 tensor-core matmuls enabled." If you want the stricter "true fp32" claim, expect ~1.4× longer and set it off — but the smoke test shows it buys you nothing measurable in quality.
2. **The pipeline is correct.** Reddit `max_assembled_len = 486 ≤ 512` (budgets validated in the real loop); all losses finite and decreasing; no NaN. Bluesky hits 512 on the tail (expected, 0.118 %).
3. **Memory is ~34–36 GB reserved per process.** `jobs_per_gpu = floor(0.9 × GPU_total_GB / 36.5)`. On a 46 GB card (L40S) → 1; on a 141 GB H200 → 3.
4. **Pre-tokenisation is cheap:** 20k Reddit rows in ~14.5 s, 20k Bluesky in ~6.5 s → the full sets in ~1–2 min. Cache once and share across the 5 labellers.
5. **Reddit steps are slower than Bluesky steps** (longer per-field context: 0.26 vs 0.16 s) but Reddit needs 6× fewer steps, so it's the cheap run overall.

## Realistic wall-clock (TF32, wave-aware)

`budget_calc.py` now reports **wave-based** wall clock `ceil(jobs/slots) × h/job`, because 5 jobs on 2 slots is 3 waves, not a fractional 2.5.

| run (TF32) | h/job | 2 GPUs × 1 | 4 GPUs × 1 | 2 GPUs × 2 |
|---|---:|---:|---:|---:|
| **Bluesky** (179,788 steps) | 8.84 | 26.5 h | **17.7 h** | 17.7 h |
| **Reddit** (28,488 steps) | 2.25 | 6.7 h | **4.5 h** | 4.5 h |

Both runs together: ≤ ~22 h on 4 slots, ≤ ~33 h on 2 slots.

## Next steps

1. **Decide TF32.** Recommendation: **ON** (documented). This is the last precision decision.
2. **Tell me the GPU model/count** (`nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv`) so we fix `jobs_per_gpu`. (Optional: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` can shrink the ~10 GB alloc/reserved gap and improve packing.)
3. **Generate the real scripts** (I can do this once TF32 + GPUs are confirmed):
   - shared `pretokenize.py` → disk cache of `input_ids`/`attention_mask` (+ row-aligned labels), keyed by platform/split/truncation;
   - `phase4_train_task_a_fp32.py` (Bluesky: author split, standard truncation, 5 labellers, output `task_A_{labeller}_fp32`);
   - `phase3_train_dense_fp32.py` (Reddit: per-field budgets, `(subreddit, year)` primary + subreddit-grouped robustness, 5 labellers);
   - aggregation (R²/MSE/MAE/Pearson, sklearn) for both.
4. **Build the Reddit splits** (Phase 1) and the reserved-holdout exclusion; then baselines (Phase 2).
5. **Launch:** Reddit first (cheap, validates the harness on the new pipeline), then Bluesky.
6. **Record** in the run log: TF32 on/off, `loop_s_per_step`, peak VRAM, `jobs_per_gpu`, wave count.

## Bottom line

The smoke test says the plan is sound and affordable: with TF32, **Reddit ~4.5 h and Bluesky ~17.7 h on 4 slots**, ~22 h together — well within reason. Nothing in the measurements argues for changing batch/loss/head/optimizer. The only open items are the TF32 decision (recommend ON) and the GPU count.
