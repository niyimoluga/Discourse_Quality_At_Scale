import os, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN_ROOT = "/data/nfs/larry/runs_time/56_dims_reditts"
OUT_DIR = os.path.join(RUN_ROOT, "plots_regime_moe")
os.makedirs(OUT_DIR, exist_ok=True)

PAIRS = [
    ("Two-Part (Regime C)",
     ("s42 (Collapsed)",  f"{RUN_ROOT}/reddit_stratified_consensus_twopart_lam0.0_fp32"),
     ("s123 (Converged)", f"{RUN_ROOT}/seed123_diag/reddit_stratified_consensus_twopart_lam0.0_fp32")),
    ("MMoE (1-Layer MoE)",
     ("s2024 (Collapsed)", f"{RUN_ROOT}/seed2024_diag/reddit_stratified_moe_mmoe_families_fp32_s2024"),
     ("s42 (Converged)",   f"{RUN_ROOT}/reddit_stratified_moe_mmoe_families_fp32")),
    ("CGC (1-Layer MoE)",
     ("s42 (Collapsed)",   f"{RUN_ROOT}/reddit_stratified_moe_cgc_families_fp32"),
     ("s2024 (Converged)", f"{RUN_ROOT}/seed2024_diag/reddit_stratified_moe_cgc_families_fp32_s2024")),
]

def load_cache(folder):
    csvs = glob.glob(os.path.join(folder, "thesis_cache_*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No thesis_cache_*.csv in {folder}")
    return pd.read_csv(csvs[0])

def make_plot(max_step, out_name, title_suffix):
    fig, axes = plt.subplots(3, 3, figsize=(16, 11), sharex="col")
    row_specs = [
        ("train/loss",      "Training Loss",       "#dc2626", "#2563eb"),
        ("train/grad_norm", "Gradient Norm (L2)",  "#dc2626", "#2563eb"),
        ("eval/r2_OVERALL", "Validation Mean R²",  "#dc2626", "#2563eb"),
    ]

    for col_idx, (arch_title, (fail_lbl, fail_dir), (ok_lbl, ok_dir)) in enumerate(PAIRS):
        df_fail = load_cache(fail_dir)
        df_ok   = load_cache(ok_dir)

        for row_idx, (metric, ylabel, c_fail, c_ok) in enumerate(row_specs):
            ax = axes[row_idx, col_idx]
            sub_f = df_fail.dropna(subset=[metric])
            sub_o = df_ok.dropna(subset=[metric])
            if max_step is not None:
                sub_f = sub_f[sub_f["step"] <= max_step]
                sub_o = sub_o[sub_o["step"] <= max_step]

            # Shade the critical 0-1,000 step onset window
            ax.axvspan(0, 1000, color="#fef08a", alpha=0.35, label="Onset window (0–1k)" if (row_idx == 0 and col_idx == 0) else None)

            if metric == "eval/r2_OVERALL":
                ax.plot(sub_o["step"], sub_o[metric], "-o", color=c_ok, lw=2.0, ms=4, label=ok_lbl)
                ax.plot(sub_f["step"], sub_f[metric], "-s", color=c_fail, lw=2.0, ms=4, label=fail_lbl)
                ax.axhline(0.0, color="#6b7280", ls=":", lw=1)
                ax.axhline(0.5, color="#16a34a", ls="--", lw=1, alpha=0.7)
            else:
                # Light rolling smoothing (window=3) for noisy per-50-step curves
                ax.plot(sub_o["step"], sub_o[metric].rolling(3, min_periods=1).mean(), color=c_ok, lw=1.8, label=ok_lbl)
                ax.plot(sub_f["step"], sub_f[metric].rolling(3, min_periods=1).mean(), color=c_fail, lw=1.8, ls="--", label=fail_lbl)

            if row_idx == 0:
                ax.set_title(arch_title, fontsize=12.5, fontweight="bold", pad=8)
            if col_idx == 0:
                ax.set_ylabel(ylabel, fontsize=11, fontweight="bold")
            if row_idx == 2:
                ax.set_xlabel("Training Step", fontsize=10.5)
            ax.grid(True, alpha=0.25)
            if row_idx == 0:
                ax.legend(loc="upper right", fontsize=8.5, framealpha=0.9)

    fig.suptitle(f"Reddit Collapse Diagnostics: Training Loss, Gradient Norm & Validation R² ({title_suffix})",
                 fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_path = os.path.join(OUT_DIR, out_name)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved ->", out_path)

make_plot(4000, "05_collapse_early_window.png", "Early Window: Steps 0–4,000")
make_plot(None, "06_collapse_full_training.png", "Full Training: Steps 0–28,488")
