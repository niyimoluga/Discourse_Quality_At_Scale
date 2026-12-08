#!/usr/bin/env python3
"""
plot_gate_utilization.py — expert-specialisation and gate-entropy figures for Regime MoE.

Reads a run directory produced by train_moe.py:
  - gate_utilization.csv          (columns: gate, expert, mean_weight)
  - thesis_cache_{run}.csv        (for eval/gate_entropy over training)

Figures written to <run_dir>/gate_plots/ (or --out):
  01_gate_heatmap.png        gate x expert mean weight
  02_gate_bars.png           per-gate expert weights (+ uniform reference 1/N)
  03_gate_entropy_bar.png    entropy of each gate's mean distribution
  04_gate_entropy_curve.png  eval/gate_entropy vs step (if the cache has it)

Example
-------
python plot_gate_utilization.py --run_dir \
  /data/nfs/larry/runs_time/56_dims_reditts/bluesky_author_moe_ple_families_fp32
"""
import argparse
import glob
import os
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def natural_key(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(s))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--title", default=None)
    args = ap.parse_args()

    run = args.run_dir.rstrip("/\\")
    out = args.out or os.path.join(run, "gate_plots")
    os.makedirs(out, exist_ok=True)
    title = args.title or os.path.basename(run)

    gu_path = os.path.join(run, "gate_utilization.csv")
    if not os.path.exists(gu_path):
        raise SystemExit(f"missing {gu_path} (train_moe.py writes it at the end of a run)")
    gu = pd.read_csv(gu_path, encoding="utf-8")
    gu["gate"] = gu["gate"].astype(str)
    gates = sorted(gu["gate"].unique(), key=natural_key)
    experts = sorted(gu["expert"].unique())
    M = gu.pivot(index="gate", columns="expert", values="mean_weight").reindex(index=gates, columns=experts)
    n_exp = M.shape[1]

    # 01 — heatmap
    fig, ax = plt.subplots(figsize=(max(6, n_exp * 0.6), max(3, len(gates) * 0.5)))
    im = ax.imshow(M.values, aspect="auto", cmap="viridis")
    ax.set_xticks(range(n_exp)); ax.set_xticklabels(experts)
    ax.set_yticks(range(len(gates))); ax.set_yticklabels(gates)
    ax.set_xlabel("expert"); ax.set_ylabel("gate")
    ax.set_title(f"{title}\ngate x expert mean weight")
    fig.colorbar(im, ax=ax, label="mean gate weight")
    fig.tight_layout(); fig.savefig(os.path.join(out, "01_gate_heatmap.png"), dpi=160, bbox_inches="tight"); plt.close(fig)
    print("saved 01_gate_heatmap.png")

    # 02 — grouped bars
    x = np.arange(n_exp); width = 0.8 / max(len(gates), 1)
    fig, ax = plt.subplots(figsize=(max(8, n_exp * 0.7), 4.5))
    for i, g in enumerate(gates):
        ax.bar(x + i * width, M.loc[g].values, width, label=g)
    ax.axhline(1.0 / n_exp, color="crimson", linestyle="--", linewidth=1,
               label=f"uniform = 1/{n_exp}")
    ax.set_xticks(x + width * (len(gates) - 1) / 2); ax.set_xticklabels(experts)
    ax.set_xlabel("expert"); ax.set_ylabel("mean gate weight")
    ax.set_title(f"{title}\nexpert utilisation per gate")
    if len(gates) <= 12:
        ax.legend(fontsize=7, ncol=2)
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout(); fig.savefig(os.path.join(out, "02_gate_bars.png"), dpi=160, bbox_inches="tight"); plt.close(fig)
    print("saved 02_gate_bars.png")

    # 03 — entropy bar
    # nansum: task gates have fewer experts than the shared gate -> NaN columns in the pivot
    H = -np.nansum(M.values * np.log(M.values + 1e-12), axis=1)
    H_uniform = np.log(n_exp)
    fig, ax = plt.subplots(figsize=(max(6, len(gates) * 0.5), 4))
    ax.bar(range(len(gates)), H, color="#2e86c1")
    ax.axhline(H_uniform, color="crimson", linestyle="--", linewidth=1, label=f"uniform = {H_uniform:.2f}")
    ax.set_xticks(range(len(gates))); ax.set_xticklabels(gates, rotation=45, ha="right")
    ax.set_ylabel("gate entropy (nats)"); ax.set_title(f"{title}\ngate entropy (low = collapse)")
    ax.legend(); ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout(); fig.savefig(os.path.join(out, "03_gate_entropy_bar.png"), dpi=160, bbox_inches="tight"); plt.close(fig)
    print("saved 03_gate_entropy_bar.png")

    # 04 — entropy curve over training
    caches = glob.glob(os.path.join(run, "thesis_cache_*.csv"))
    if caches:
        df = pd.read_csv(caches[0], encoding="utf-8")
        if "eval/gate_entropy" in df.columns:
            ev = df.dropna(subset=["eval/gate_entropy"])
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(ev["step"], ev["eval/gate_entropy"], "o-", color="#c0392b")
            ax.axhline(H_uniform, color="grey", linestyle="--", linewidth=1)
            ax.set_xlabel("step"); ax.set_ylabel("eval gate entropy (nats)")
            ax.set_title(f"{title}\ngate entropy during training")
            ax.grid(True, linestyle=":", alpha=0.5)
            fig.tight_layout(); fig.savefig(os.path.join(out, "04_gate_entropy_curve.png"), dpi=160, bbox_inches="tight"); plt.close(fig)
            print("saved 04_gate_entropy_curve.png")
        else:
            print("(no eval/gate_entropy in cache — skipping entropy curve)")
    print("done:", out)


if __name__ == "__main__":
    main()
