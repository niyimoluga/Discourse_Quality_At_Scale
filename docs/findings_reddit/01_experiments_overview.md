# 01 — What each experiment actually does

Both experiments use the **same dataset, same text template, same backbone, same split seed and same 80/10/10 split procedure**. Everything after that diverges.

---

## A. Full run — `DiscourseQuality_53Dims_reddit_data`

### Question
Can DeBERTa-v3-large predict **all 53** discourse-quality dimensions at once, and does a PLE/MoE head or an uncertainty-weighted loss help?

### Targets
- 53 continuous dimensions in `[0, 1]`: **30 Hostility** + **23 Deliberation**.
- Dimension names use the Unicode minus sign `−` (U+2212); the scripts normalise it explicitly.
- Every input also has per-dimension annotator standard deviations (`<dim>_std`), used only by the weighted loss.

### Models (4 combinations)
| Script (in-repo) | Head | Loss |
|---|---|---|
| `main.py --model 53_plain_unweighted` | Plain 3-layer linear | unweighted MSE |
| `main.py --model 53_plain_weighted` | Plain 3-layer linear | uncertainty-weighted MSE |
| `main.py --model 53_unweighted_with_ple` | PLE / MoE | unweighted MSE |
| `main.py --model 53_weighted_with_ple` | PLE / MoE | uncertainty-weighted MSE |

> Note: the repository README describes standalone files `53_plain_weighted.py`, `53_plain_unweighted.py`, `53_unweighted_with_ple.py`, `53_weighted_with_ple.py`. Only the two PLE standalone files still exist; the plain ones were deleted from git (commits `c82b898`, `d42c345`). The **published results came from `main.py`**, not the standalone scripts — the archived `thesis_cache_*.csv` contain the `train/avg_step_sec` column that only `main.py` writes, and contain **no** `test/*` columns, which only `main.py` fails to produce. See file 02 for proof.

**Plain head** (`PlainDeBERTaModel`): `[CLS]` → Linear(1024→512) → GELU → Dropout(0.1) → Linear(512→256) → GELU → Dropout(0.1) → Linear(256→53) → Sigmoid.

**PLE head** (`HierarchicalPLEModel`): masked-mean pooled DeBERTa → **2 stacked `PLEExtractionLayer`s**, each with 4 Hostility experts + 4 Deliberation experts + 4 shared experts (all 1024→256 in layer 1, 256→256 in layer 2) and 3 gates. Layer 2 uses layer-1 outputs as the gate query ("progressive"). Output: 53 per-task towers `256→64→1→Sigmoid`; hostility dimensions read the H stream, deliberation read the D stream.

**Weighted loss**: `weights = 1 / (std² + median_var)`, where `median_var` is the median of non-zero `std²` over the training set. This caps the weight range (~0.5×–2×) and avoids the "megaphone effect".

### As-run configuration (reconstructed from the archived logs)
- `batch_size = 8`, **`grad_accum = 2` → effective batch 16**.
- **Dynamic padding** (inferred — see file 02, item "Padding").
- **AMP fp16 + GradScaler** enabled.
- 4 epochs, LR `2e-5`, AdamW, weight decay `0.01`, cosine schedule over ~14,524 optimizer steps, grad clip 1.0.
- Log every 10 optimizer steps, validate every 100, checkpoint every 200.
- **No held-out test evaluation in `main.py`** — it defines a `test_loader` and never uses it. Reported numbers are *best validation* (`eval/loss`).

### Published results (best eval)
| Method | Head | Loss | Best Eval MSE ↓ | Best R² ↑ | Best step |
|---|---|---|---|---:|---:|
| DeBERTa+PLE | MoE | weighted | 0.0418 | 0.0219 | 300 |
| DeBERTa+PLE | MoE | unweighted | 0.0421 | 0.0159 | 200 |
| DeBERTa+Linear | 3-layer | unweighted | 0.0408 | 0.0303 | 200 |
| **DeBERTa+Linear** | 3-layer | **weighted** | **0.0164** | **0.5628** | 11,200 |

Reference: majority 0.0432, BoW+Ridge 0.0950, TF-IDF+Ridge 0.0333.

---

## B. Ablation — `DiscourseQuality_ablation_reddit`

### Question
How does PLE performance change as the number of predicted dimensions grows, versus a dense shared-regression head?

### Design
Two architectures × five task counts (2, 4, 8, 16, 32) = **10 runs**, one seed (42). Subsets are **nested and balanced 50/50** Hostility/Deliberation; the pair `D9/E2` is present in all five. Subsets are defined in `dimension_manifest.py` and — verified by us — reproduce exactly the lists in the README and the supervisor report.

| Tasks | Dimensions |
|---:|---|
| 2 | D9, E2 |
| 4 | D9, F7−, E2, I3+ |
| 8 | P2, P3, D9, F7−, E3, I9, E2, I3+ |
| 16 | P2, P5, P3, F9, D9, P4, E4−, F7−, E3, A13, I9, E1, E2, D4+, D5+, I3+ |
| 32 | P2, P7, P5, P3, A6, F9, D11, D9, A5−, P4, F13, E4−, D5−, D6−, I8, F7−, E3, D8, A13, I9, E4+, E1, D6+, E2, A3+, D4+, D7+, D5+, A11, D3+, I1, I3+ |

### Models
- **Plain** (`53_plain_dimension_ablation.py`): identical 3-layer head, output size = D. `[CLS]` pooling.
- **PLE** (`53_ple_dimension_ablation.py`): **different from the full-run PLE**. Layer 1 is the same 4/4/4 expert design. Layer 2 is *per-target*: one task expert per target, plus a linear projection of the category macro-stream and a projection of the shared macro-stream, combined by a 3-way task gate, then a `256→64→1` tower. Masked-mean pooling.
- **Loss**: unweighted MSE only, for *both* heads. `stds` are carried in the PLE batches for source compatibility but are not used.

### As-run configuration
- `batch_size = 8`, no gradient accumulation → **effective batch 8**.
- **Fixed padding to 512** (`padding="max_length"` at tokenisation).
- **No AMP** (plain fp32 PyTorch loop).
- 4 epochs, LR `2e-5`, AdamW, weight decay `0.01`, cosine over **29,048** steps, grad clip 1.0.
- Log every 10 steps, validate every 100, checkpoint every 200.
- **Final test evaluation exists**: after training the script loads `best_model.pt` (if present) and evaluates the held-out test split, appending a `test/*` row.

### Published results (test @ final logged step 29,048, per the README/report)
| Tasks | Plain MSE | Plain R² | PLE MSE | PLE R² |
|---:|---:|---:|---:|---:|
| 2 | 0.0300 | 0.3720 | 0.0543 | −0.0001 |
| 4 | 0.0175 | 0.6714 | 0.0524 | 0.0466 |
| 8 | 0.0128 | 0.6099 | 0.0354 | 0.0381 |
| 16 | 0.0132 | 0.5879 | 0.0360 | 0.0020 |
| 32 | 0.0142 | 0.5827 | 0.0148 | 0.5700 |

> The report states these are **final-checkpoint** test metrics, but the training script evaluates test *after loading `best_model.pt`*. The analysis script labels the row `"last-step (test not logged at best-eval step)"`. This is an unresolved ambiguity (see file 03, "Checkpoint mismatch").

---

## C. The two blue-sky folders (out of scope)
`DiscourseQuality_56Dims_bluesky_data` (full 56-dim run) and `DiscourseQuality_ablation_blusky` (Bluesky task-count ablation) mirror the Reddit pair. The same class of confounds applies there; the Reddit findings generalise, but the numbers are different.
