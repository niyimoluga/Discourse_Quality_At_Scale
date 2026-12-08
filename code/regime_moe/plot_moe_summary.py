#!/usr/bin/env python3
"""
plot_moe_summary.py — cross-regime summary (Regime C: Flat Soft + Two-Part; Regime MoE: MMoE/CGC/PLE).

Produces:
  01_seed_stability.png     per platform: seed points + median per architecture (collapsed in red)
  02_architecture_bars.png  median R² per architecture (error bar = all-seed sd), per platform
  03_summary_table.png/.csv aggregated table (median, all-seed mean±sd, converged count)
  SPEAKER_NOTES.md          auto-filled talking points

Run from the regime_MoE folder on the server (paths are relative to RUN_ROOT).
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

VAR_IDS = [
    "D1a", "D1b", "D3+", "D3\u2212", "D4+", "D4\u2212", "D5+", "D5\u2212",
    "D6+", "D6\u2212", "D7+", "D7\u2212", "F7+", "F7\u2212", "D8", "D9", "D11",
    "A1", "A2", "A3+", "A3\u2212", "A4", "A5+", "A5\u2212", "A6", "A11",
    "A12", "A13", "F9", "E1+", "E1\u2212", "E2", "E3", "E4+", "E4\u2212", "E7",
    "I1+", "I1\u2212", "I3+", "I3\u2212", "I4", "I8", "I9", "F13",
    "P1", "P2", "P8", "P3", "P4", "P5+", "P5\u2212", "P6+", "P6\u2212", "P7", "P10", "P11",
]
SPLIT = {"Reddit": "stratified", "Bluesky": "author"}
ARCH_ORDER = ["Flat Soft", "Two-Part", "MMoE", "CGC", "PLE"]
CONV = 0.5   # convergence criterion (val/test R² > 0.5), stated a priori

# (platform, regime, architecture, seed-label, run-dir relative to RUN_ROOT)
DEFAULT_RUNS = [
    # Regime C
    ("Reddit", "C", "Flat Soft", "s42",   "reddit_stratified_consensus_soft_lam0.0_fp32"),
    ("Reddit", "C", "Flat Soft", "s2024", "ms/reddit_stratified_consensus_soft_lam0.0_fp32_s2024"),
    ("Reddit", "C", "Two-Part",  "s42",   "reddit_stratified_consensus_twopart_lam0.0_fp32"),
    ("Reddit", "C", "Two-Part",  "s123",  "seed123_diag/reddit_stratified_consensus_twopart_lam0.0_fp32"),
    ("Bluesky", "C", "Flat Soft", "s42",  "bluesky_author_consensus_soft_lam0.0_fp32"),
    ("Bluesky", "C", "Two-Part",  "s42",  "bluesky_author_consensus_twopart_lam0.0_fp32"),
    # Regime MoE
    ("Reddit", "M", "MMoE", "s42",   "reddit_stratified_moe_mmoe_families_fp32"),
    ("Reddit", "M", "MMoE", "s123",  "seed123_diag/reddit_stratified_moe_mmoe_families_fp32_s123"),
    ("Reddit", "M", "MMoE", "s2024", "seed2024_diag/reddit_stratified_moe_mmoe_families_fp32_s2024"),
    ("Reddit", "M", "CGC",  "s42",   "reddit_stratified_moe_cgc_families_fp32"),
    ("Reddit", "M", "CGC",  "s123",  "seed123_diag/reddit_stratified_moe_cgc_families_fp32_s123"),
    ("Reddit", "M", "CGC",  "s2024", "seed2024_diag/reddit_stratified_moe_cgc_families_fp32_s2024"),
    ("Reddit", "M", "PLE",  "s42",   "reddit_stratified_moe_ple_families_fp32"),
    ("Bluesky", "M", "MMoE", "s42",   "bluesky_author_moe_mmoe_families_fp32"),
    ("Bluesky", "M", "MMoE", "s123",  "seed123_diag/bluesky_author_moe_mmoe_families_fp32_s123"),
    ("Bluesky", "M", "MMoE", "s2024", "seed2024_diag/bluesky_author_moe_mmoe_families_fp32_s2024"),
    ("Bluesky", "M", "CGC",  "s42",   "bluesky_author_moe_cgc_families_fp32"),
    ("Bluesky", "M", "CGC",  "s123",  "seed123_diag/bluesky_author_moe_cgc_families_fp32_s123"),
    ("Bluesky", "M", "CGC",  "s2024", "seed2024_diag/bluesky_author_moe_cgc_families_fp32_s2024"),
    ("Bluesky", "M", "PLE",  "s42",   "bluesky_author_moe_ple_families_fp32"),
]


def mean_r2(run_dir, platform):
    p = os.path.join(run_dir, f"test_pred_consensus_{platform.lower()}_{SPLIT[platform]}.csv")
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p, encoding="utf-8")
    r2s = []
    for v in VAR_IDS:
        y = df[f"{v}_true"].values.astype(float)
        yp = df[f"{v}_pred"].values.astype(float)
        m = ~np.isnan(y)
        ss_res = np.sum((y[m] - yp[m]) ** 2)
        ss_tot = np.sum((y[m] - y[m].mean()) ** 2)
        r2s.append(1 - ss_res / ss_tot if ss_tot > 0 else np.nan)
    return float(np.nanmean(r2s))


def collect(runs_root, runs):
    rows = []
    for platform, regime, arch, seed, rel in runs:
        rd = os.path.join(runs_root, rel)
        r2 = mean_r2(rd, platform)
        if r2 is None:
            print(f"[skip] {platform}/{arch}/{seed}: missing {rd}")
            continue
        rows.append({"Platform": platform, "Regime": regime, "Architecture": arch,
                     "Seed": seed, "R2": r2})
    return pd.DataFrame(rows)


def aggregate(df):
    out = []
    for (plat, arch), g in df.groupby(["Platform", "Architecture"]):
        vals = g["R2"].values
        out.append({"Platform": plat, "Architecture": arch, "seeds": len(vals),
                    "median_R2": float(np.median(vals)),
                    "mean_R2": float(np.mean(vals)), "sd_R2": float(np.std(vals)),
                    "min_R2": float(np.min(vals)), "max_R2": float(np.max(vals)),
                    "converged": f"{int((vals > CONV).sum())}/{len(vals)}"})
    a = pd.DataFrame(out)
    a["ord"] = a["Architecture"].map({k: i for i, k in enumerate(ARCH_ORDER)})
    return a.sort_values(["Platform", "ord"]).drop(columns="ord").reset_index(drop=True)


def fig_seed_stability(df, agg, out):
    platforms = [p for p in ["Reddit", "Bluesky"] if p in set(df["Platform"])]
    fig, axes = plt.subplots(1, len(platforms), figsize=(7 * len(platforms), 4.8), squeeze=False)
    for ax, plat in zip(axes[0], platforms):
        sub = df[df["Platform"] == plat]
        ag = agg[agg["Platform"] == plat].set_index("Architecture")
        archs = [a for a in ARCH_ORDER if a in set(sub["Architecture"])]
        for i, arch in enumerate(archs):
            vals = sub[sub["Architecture"] == arch]["R2"].values
            cols = ["#c0392b" if v <= CONV else "#2e86c1" for v in vals]
            ax.scatter([i] * len(vals) + np.linspace(-0.08, 0.08, len(vals)), vals, c=cols, s=45, zorder=3)
            med = ag.loc[arch, "median_R2"]
            ax.hlines(med, i - 0.28, i + 0.28, color="black", linewidth=2, zorder=4)
            ax.text(i, med + 0.012, f"med {med:.3f}", ha="center", fontsize=7)
        ax.set_xticks(range(len(archs))); ax.set_xticklabels(archs)
        ax.axhline(CONV, color="grey", linestyle="--", linewidth=1)
        ax.set_ylim(-0.15, 0.75); ax.set_ylabel("test R²"); ax.set_title(f"{plat} — seed stability")
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    fig.suptitle("Seed stability (points = seeds; black = median; red = collapsed, R² ≤ 0.5)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "01_seed_stability.png"), dpi=170, bbox_inches="tight"); plt.close(fig)
    print("saved 01_seed_stability.png")


def fig_bars(agg, out):
    platforms = list(dict.fromkeys(agg["Platform"]))
    archs = [a for a in ARCH_ORDER if a in set(agg["Architecture"])]
    x = np.arange(len(archs)); width = 0.8 / len(platforms)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for j, plat in enumerate(platforms):
        ag = agg[agg["Platform"] == plat].set_index("Architecture")
        med = [ag.loc[a, "median_R2"] if a in ag.index else np.nan for a in archs]
        sd = [ag.loc[a, "sd_R2"] if a in ag.index else 0 for a in archs]
        ax.bar(x + j * width, med, width, yerr=sd, capsize=3, label=plat)
    ax.set_xticks(x + width * (len(platforms) - 1) / 2); ax.set_xticklabels(archs)
    ax.set_ylabel("median test R² (error bar = all-seed sd)")
    ax.set_title("Architecture comparison (median; sd over seeds)")
    ax.legend(); ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout(); fig.savefig(os.path.join(out, "02_architecture_bars.png"), dpi=170, bbox_inches="tight"); plt.close(fig)
    print("saved 02_architecture_bars.png")


def fig_table(agg, out):
    disp = agg.copy()
    for c in ["median_R2", "mean_R2", "sd_R2", "min_R2", "max_R2"]:
        disp[c] = disp[c].map(lambda x: f"{x:.4f}")
    fig, ax = plt.subplots(figsize=(11, 0.5 * len(disp) + 1.4)); ax.axis("off")
    t = ax.table(cellText=disp.values, colLabels=disp.columns, cellLoc="center", loc="center")
    t.auto_set_font_size(False); t.set_fontsize(8.5); t.auto_set_column_width(col=list(range(len(disp.columns)))); t.scale(1.1, 1.4)
    for (r, c), cell in t.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2e86c1"); cell.get_text().set_color("white"); cell.get_text().set_weight("bold")
    plt.title("Regime C + Regime MoE — aggregated results", fontsize=12, fontweight="bold", pad=10)
    fig.savefig(os.path.join(out, "03_summary_table.png"), dpi=180, bbox_inches="tight"); plt.close(fig)
    disp.to_csv(os.path.join(out, "03_summary_table.csv"), index=False, encoding="utf-8")
    print("saved 03_summary_table.png/.csv")


def speaker_notes(agg, out):
    def row(plat, arch):
        r = agg[(agg["Platform"] == plat) & (agg["Architecture"] == arch)]
        if r.empty:
            return None
        r = r.iloc[0]
        return f"{r['median_R2']:.3f} (median; all-seed {r['mean_R2']:.3f}±{r['sd_R2']:.3f}; {r['converged']} converged)"
    lines = [
        "# Speaker notes — Regime C + Regime MoE",
        "",
        "**Framing.** One classifier predicts the consensus discourse quality (56 variables) as a",
        "soft 5-bin distribution; we compare the flat head against two-part and MoE heads.",
        "",
        "## Slide 1 — Setup",
        "- Target: 56 variables, soft distribution over {0, .25, .5, .75, 1}; per-variable softmax.",
        "- Regime C: Flat Soft (primary) and Two-Part (ablation). Regime MoE: MMoE / CGC / PLE, tasks = 5 codebook families.",
        "- Same harness everywhere (DeBERTa-v3-large, fp32+TF32, batch 8, 4 epochs).",
        "",
        "## Slide 2 — Aggregated results (median, all-seed sd, convergence)",
    ]
    for plat in ["Reddit", "Bluesky"]:
        lines.append(f"- **{plat}:**")
        for arch in ARCH_ORDER:
            s = row(plat, arch)
            if s:
                lines.append(f"  - {arch}: {s}")
    lines += [
        "",
        "## Slide 3 — The two-regime story",
        "- **Bluesky (360k):** gated MoE is *stable* (3/3 seeds) and above the flat head — safe to use.",
        "- **Reddit (57k):** gated MoE raises the *median* but **1/3 seeds collapses**; the flat head is",
        "  seed-invariant (±0.003). So on small corpora, pair MoE with multi-seed selection.",
        "- **PLE (2-layer progressive):** no gain on either platform.",
        "",
        "## Slide 4 — Failure modes (the novel bit)",
        "- **CGC collapse:** task gates abandon the shared experts (shared ≈0.03, private ≈0.22).",
        "- **MMoE collapse:** the DeBERTa backbone collapses to the mean predictor (Pearson ≈ 0) while",
        "  gate entropy stays healthy → not a routing collapse; a head-init/optimisation issue.",
        "- Same signature as the Regime C **Two-Part** collapse — nonlinear capacity between [CLS] and",
        "  the outputs destabilises the encoder on small data.",
        "",
        "## Slide 5 — Recommendation",
        "- Small corpora: flat head, or MoE + validation-based multi-seed selection (or frozen-backbone warmup).",
        "- Large corpora: MoE is safe and better; CGC/MMoE both fine.",
        "- Progressive PLE not justified at this scale.",
        "",
        "## Caveats to state",
        f"- **Bluesky Flat Soft and PLE are single-seed** (0.6591 / 0.6593); the MoE>flat margin on Bluesky",
        "  is provisional pending multi-seed flat baselines (planned).",
        f"- Convergence criterion = final test R² > {CONV} (stated a priori). Report median and all-seed sd;",
        "  do not headline the converged subset alone.",
        "- Consensus-regime R² only — not comparable to per-labeller R².",
        "- The 'gradient scrambling' mechanism is a hypothesis; a representation-collapse diagnostic and a",
        "  frozen-backbone-warmup intervention would confirm it.",
    ]
    with open(os.path.join(out, "SPEAKER_NOTES.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("saved SPEAKER_NOTES.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_root", default=os.environ.get("RUN_ROOT", "/data/nfs/larry/runs_time/56_dims_reditts"))
    ap.add_argument("--out", default=os.environ.get("OUT", "/home/larry/56_dims_reditts/plots_regime_moe"))
    ap.add_argument("--config", default=None, help="optional JSON list of [platform,regime,arch,seed,rel_dir]")
    ap.add_argument("--only_moe", action="store_true", help="exclude Regime C rows")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    runs = DEFAULT_RUNS
    if args.config:
        import json
        runs = [tuple(x) for x in json.load(open(args.config))]
    if args.only_moe:
        runs = [r for r in runs if r[1] == "M"]

    df = collect(args.runs_root, runs)
    if df.empty:
        raise SystemExit("no runs found — check --runs_root / paths")
    agg = aggregate(df)
    df.to_csv(os.path.join(args.out, "per_seed_r2.csv"), index=False, encoding="utf-8")
    print("\n=== per-seed R² ==="); print(df.round(4).to_string(index=False))
    print("\n=== aggregated ==="); print(agg.round(4).to_string(index=False))

    fig_seed_stability(df, agg, args.out)
    fig_bars(agg, args.out)
    fig_table(agg, args.out)
    speaker_notes(agg, args.out)
    print("done ->", args.out)


if __name__ == "__main__":
    main()
