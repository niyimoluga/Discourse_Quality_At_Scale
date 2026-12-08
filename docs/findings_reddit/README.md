# Findings on the Reddit data — index

Read-only audit of the two Reddit experiments in `Thesis_projects/`:

| # | Repository | What it is |
|---|---|---|
| A | `DiscourseQuality_53Dims_reddit_data` | Full 53-dimension run (all targets at once). 4 heads: Plain/PLE × weighted/unweighted. |
| B | `DiscourseQuality_ablation_reddit` | Task-count ablation: Plain vs PLE at 2, 4, 8, 16, 32 dimensions (10 runs). |

Companion (blue-sky) repositories `DiscourseQuality_56Dims_bluesky_data` and `DiscourseQuality_ablation_blusky` exist but are **not** part of this audit.

## Files in this folder

1. **`01_experiments_overview.md`** — what each experiment actually does, models, data, training loop.
2. **`02_parameter_hyperparameter_comparison.md`** — the side-by-side table of every parameter and hyperparameter, with the differences called out and the evidence for each.
3. **`parameter_comparison.csv`** — the same comparison in machine-readable form.
4. **`03_confounds_and_recommendations.md`** — verdict, why the two runs are not a controlled pair, and what to change to make the comparison fair.
5. **`appendix_supervisor_report_extracted.txt`** — text extracted from `53_Dims_10_Experiment_Supervisor_Report.docx` (for search/citation).

## Bottom line (short version)

The two experiments are **not equal**. They deliberately differ on the number/composition of targets and on the loss (the ablation is unweighted-only). But they *also* differ on several things that were **not** supposed to vary, and those are the problem:

- **Effective batch size** — full run: `8 × grad_accum 2 = 16`; ablation: `8 × 1 = 8`.
- **Number of optimizer steps** — full run: ~14,524; ablation: 29,048 (2× more updates).
- **Mixed precision** — full run: AMP fp16 + `GradScaler`; ablation: fp32, no AMP.
- **Padding** — full run: dynamic padding (inferred from the README's speed claim and the logged ~0.17 s/step); ablation: fixed `max_length=512`.
- **PLE head** — the two repositories implement **different** PLE layer-2 architectures (different routing, different parameter counts).
- **Evaluation protocol** — full run: best validation only, and `main.py` never evaluates the test split; ablation: a final test evaluation is written (with an ambiguity about whether it is the best or last checkpoint).

Any one of these alone is enough to invalidate "ablation is better than the full run". The detailed evidence is in files 02 and 03.
