#!/usr/bin/env python3
"""
plot_consensus.py — analysis figures for Regime C (consensus soft-distribution model).

Reads the artifacts produced by build_consensus_targets.py / train_consensus.py /
aggregate_consensus.py and writes PNGs.

Install (callisto venv lacks matplotlib):
    uv pip install matplotlib

Examples
--------
python plot_consensus.py --platform reddit  --split stratified --head soft --lam 0.0
python plot_consensus.py --platform bluesky --split author     --head soft --lam 0.0
python plot_consensus.py --platform reddit  --split stratified --seeds 42 123 7 --figs seeds
python plot_consensus.py --figs cross --out /home/larry/56_dims_reditts/plots_regime_c
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr

# must match common.py
VAR_IDS = [
    "D1a", "D1b", "D3+", "D3\u2212", "D4+", "D4\u2212", "D5+", "D5\u2212",
    "D6+", "D6\u2212", "D7+", "D7\u2212", "F7+", "F7\u2212", "D8", "D9", "D11",
    "A1", "A2", "A3+", "A3\u2212", "A4", "A5+", "A5\u2212", "A6", "A11",
    "A12", "A13", "F9", "E1+", "E1\u2212", "E2", "E3", "E4+", "E4\u2212", "E7",
    "I1+", "I1\u2212", "I3+", "I3\u2212", "I4", "I8", "I9", "F13",
    "P1", "P2", "P8", "P3", "P4", "P5+", "P5\u2212", "P6+", "P6\u2212", "P7", "P10", "P11",
]
GRID = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
FAMILY = {}
for v in VAR_IDS:
    if v.startswith(("D", "F7")):
        FAMILY[v] = "Reasoning"
    elif v.startswith(("A", "F9")):
        FAMILY[v] = "Conflict/identity"
    elif v.startswith("E"):
        FAMILY[v] = "Epistemic"
    elif v.startswith(("I", "F13")):
        FAMILY[v] = "Interaction"
    else:
        FAMILY[v] = "Democratic"

RUN_ROOT = os.environ.get("RUN_ROOT", "/data/nfs/larry/runs_time/56_dims_reditts")
DEFAULT_OUT = os.environ.get("PLOTS_OUT", "/home/larry/56_dims_reditts/plots_regime_c")


RUN_DIR_OVERRIDE = None


def rd(runs_root, platform, split, head, lam, seed=42):
    if RUN_DIR_OVERRIDE:
        return RUN_DIR_OVERRIDE, os.path.basename(RUN_DIR_OVERRIDE.rstrip("/\\"))
    suffix = "" if int(seed) == 42 else f"_s{seed}"
    name = f"{platform}_{split}_consensus_{head}_lam{lam}_fp32{suffix}"
    return os.path.join(runs_root, name), name


def rd_seed(runs_root, platform, split, head, lam, seed):
    suffix = "" if int(seed) == 42 else f"_s{seed}"
    names = [f"{platform}_{split}_consensus_{head}_lam{lam}_fp32{suffix}"]
    cands = [os.path.join(runs_root, n) for n in names]
    cands.append(os.path.join(runs_root, f"seed{seed}_diag", names[0].replace(suffix, "")))
    cands.append(os.path.join(runs_root, "ms", names[0]))
    for c in cands:
        if os.path.exists(c):
            return c
    return None


def load_pred(run, platform, split):
    p = os.path.join(run, f"test_pred_consensus_{platform}_{split}.csv")
    return pd.read_csv(p, encoding="utf-8") if os.path.exists(p) else None


def load_dist(run, platform, split):
    p = os.path.join(run, f"test_dist_consensus_{platform}_{split}.npz")
    return np.load(p) if os.path.exists(p) else None


def load_cache(run, name):
    p = os.path.join(run, f"thesis_cache_{name}.csv")
    return pd.read_csv(p, encoding="utf-8") if os.path.exists(p) else None


def per_dim_r2(df):
    out = {}
    for v in VAR_IDS:
        y = df[f"{v}_true"].values.astype(float)
        yp = df[f"{v}_pred"].values.astype(float)
        m = ~np.isnan(y)
        if m.sum() < 10 or np.std(y[m]) < 1e-8:
            out[v] = np.nan
            continue
        ss_res = np.sum((y[m] - yp[m]) ** 2)
        ss_tot = np.sum((y[m] - y[m].mean()) ** 2)
        out[v] = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return out


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, name)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("  saved", path)


def read_summary(runs_root, platform, split):
    p = os.path.join(runs_root, f"consensus_targets_{platform}_{split}_summary.csv")
    return pd.read_csv(p, encoding="utf-8") if os.path.exists(p) else None


# ── figures ──────────────────────────────────────────────────────────────────
def fig_learning(runs_root, platform, split, out):
    specs = ([("soft", "0.0"), ("soft", "0.5"), ("soft", "1.0")] if platform == "reddit"
             else [("soft", "0.0"), ("twopart", "0.0")])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for head, lam in specs:
        run, name = rd(runs_root, platform, split, head, lam)
        df = load_cache(run, name)
        if df is None:
            continue
        ev = df.dropna(subset=["eval/r2_OVERALL"])
        axes[0].plot(ev["step"], ev["eval/r2_OVERALL"], label=f"{head} lam={lam}")
        ev2 = df.dropna(subset=["eval/kl"])
        axes[1].plot(ev2["step"], ev2["eval/kl"], label=f"{head} lam={lam}")
    for ax, ylab, ttl in [(axes[0], "val R²", "Validation R²"), (axes[1], "val KL", "Validation KL")]:
        ax.set_xlabel("step"); ax.set_ylabel(ylab); ax.set_title(f"{platform}/{split} — {ttl}")
        ax.grid(True, linestyle=":", alpha=0.5); ax.legend(fontsize=8)
    save(fig, out, f"01_learning_curves_{platform}_{split}.png")


def fig_vs_baselines(runs_root, platform, split, head, lam, out):
    rows = []
    bp = os.path.join(runs_root, f"baseline_consensus_{platform}_{split}.csv")
    if os.path.exists(bp):
        b = pd.read_csv(bp, encoding="utf-8")
        for _, r in b.iterrows():
            rows.append((r["Model"], r["Mean_R2"]))
    run, _ = rd(runs_root, platform, split, head, lam)
    df = load_pred(run, platform, split)
    if df is not None:
        pdm = per_dim_r2(df)
        rows.append((f"DeBERTa {head}", np.nanmean(list(pdm.values()))))
    if not rows:
        return
    labels, vals = zip(*rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, vals, color=["#999", "#7fb3d5", "#5499c7", "#2e86c1"][:len(vals)])
    ax.set_ylabel("mean test R²"); ax.set_title(f"{platform}/{split} — model vs baselines")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    save(fig, out, f"02_vs_baselines_{platform}_{split}.png")


def fig_lambda(runs_root, out):
    p = os.path.join(runs_root, "lambda_selection.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p, encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(df["lambda"].astype(str), df["val_r2"], "o-"); axes[0].set_title("val R² vs λ")
    axes[1].plot(df["lambda"].astype(str), df["val_kl"], "o-"); axes[1].set_title("val KL vs λ")
    for ax in axes:
        ax.set_xlabel("λ"); ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, out, "03_lambda_sweep.png")


def fig_seeds(runs_root, platform, split, lam, seeds, out):
    data = {}
    for head in ("soft", "twopart"):
        for s in seeds:
            run = rd_seed(runs_root, platform, split, head, lam, s)
            if not run:
                continue
            df = load_pred(run, platform, split)
            if df is None:
                continue
            data[(head, s)] = per_dim_r2(df)
    if not data:
        print("  no seed runs found"); return
    heads = sorted({h for h, _ in data})
    fig, ax = plt.subplots(figsize=(8, 4.5))
    positions, labels, series = [], [], []
    for i, h in enumerate(heads):
        vals = [np.nanmean(list(v.values())) for (hh, s), v in data.items() if hh == h]
        positions.append(i); labels.append(h); series.append(vals)
    ax.boxplot(series, positions=positions, widths=0.5, showmeans=True)
    for i, vals in enumerate(series):
        ax.scatter([i] * len(vals), vals, color="crimson", zorder=3)
    ax.set_xticks(positions); ax.set_xticklabels(labels)
    ax.set_ylabel("mean per-dim test R²"); ax.set_title(f"{platform}/{split} — seed sensitivity")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    save(fig, out, f"04_seed_sensitivity_{platform}_{split}.png")


def fig_perdim(runs_root, platform, split, head, lam, out):
    run, _ = rd(runs_root, platform, split, head, lam)
    df = load_pred(run, platform, split)
    if df is None:
        return
    r2 = pd.Series(per_dim_r2(df)).sort_values()
    summ = read_summary(runs_root, platform, split)
    zero = {}
    if summ is not None:
        zero = dict(zip(summ["var"], summ["zero_rate"]))
    fig, ax = plt.subplots(figsize=(15, 4.5))
    colors = ["#c0392b" if zero.get(v, 0) > 0.6 else "#2e86c1" for v in r2.index]
    ax.bar(range(len(r2)), r2.values, color=colors)
    ax.set_xticks(range(len(r2))); ax.set_xticklabels(r2.index, rotation=90, fontsize=6)
    ax.set_ylabel("test R²"); ax.set_title(f"{platform}/{split} — per-dimension R² (red = zero-rate>0.6)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    save(fig, out, f"05_perdim_r2_{platform}_{split}.png")


def fig_r2_vs_rarity_entropy(runs_root, platform, split, head, lam, out):
    run, _ = rd(runs_root, platform, split, head, lam)
    df = load_pred(run, platform, split); summ = read_summary(runs_root, platform, split)
    if df is None or summ is None:
        return
    r2 = pd.Series(per_dim_r2(df))
    m = summ.set_index("var").reindex(r2.index)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, xcol, xlab in [(axes[0], "zero_rate", "target zero-rate"),
                           (axes[1], "mean_entropy", "mean target entropy")]:
        x = m[xcol].values.astype(float); y = r2.values.astype(float)
        ok = np.isfinite(x) & np.isfinite(y)
        ax.scatter(x[ok], y[ok], s=22)
        rho = spearmanr(x[ok], y[ok]).correlation
        ax.set_xlabel(xlab); ax.set_ylabel("test R²")
        ax.set_title(f"R² vs {xlab}  (Spearman ρ={rho:.2f})")
        ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, out, f"06_r2_vs_rarity_entropy_{platform}_{split}.png")


def fig_reliability(runs_root, platform, split, head, lam, out):
    run, _ = rd(runs_root, platform, split, head, lam)
    z = load_dist(run, platform, split)
    if z is None:
        return
    pred = z["pred_dist"].astype(float).reshape(-1)
    targ = z["target_dist"].astype(float).reshape(-1)
    edges = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(pred, edges) - 1, 0, 9)
    xs, ys, ns = [], [], []
    for b in range(10):
        m = idx == b
        if m.sum() > 0:
            xs.append(pred[m].mean()); ys.append(targ[m].mean()); ns.append(m.sum())
    ece = np.sum([n * abs(x - y) for x, y, n in zip(xs, ys, ns)]) / max(sum(ns), 1)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.plot(xs, ys, "o-", color="#c0392b")
    ax.set_xlabel("predicted probability"); ax.set_ylabel("mean target probability")
    ax.set_title(f"{platform}/{split} — soft reliability (ECE={ece:.4f})")
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, out, f"07_soft_reliability_{platform}_{split}.png")


def fig_entropy_preservation(runs_root, platform, split, head, lam, out):
    run, _ = rd(runs_root, platform, split, head, lam)
    z = load_dist(run, platform, split)
    if z is None:
        return
    eps = 1e-9
    pred = z["pred_dist"].astype(float); targ = z["target_dist"].astype(float)
    ep = -(pred * np.log(pred + eps)).sum(-1).ravel()
    et = -(targ * np.log(targ + eps)).sum(-1).ravel()
    ok = np.isfinite(ep) & np.isfinite(et)
    r = pearsonr(ep[ok], et[ok])[0]
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.hexbin(et[ok], ep[ok], gridsize=50, bins="log", cmap="viridis")
    lim = [0, np.log(5) + 0.05]
    ax.plot(lim, lim, "r--", linewidth=1)
    ax.set_xlabel("target entropy"); ax.set_ylabel("predicted entropy")
    ax.set_title(f"{platform}/{split} — disagreement preservation (r={r:.3f})")
    save(fig, out, f"08_entropy_preservation_{platform}_{split}.png")


def fig_presence_calibration(runs_root, platform, split, head, lam, out):
    run, _ = rd(runs_root, platform, split, head, lam)
    z = load_dist(run, platform, split)
    if z is None:
        return
    pred = z["pred_dist"].astype(float); targ = z["target_dist"].astype(float)
    pp = (1 - pred[..., 0]).mean(0)   # per-variable predicted presence
    tp = (1 - targ[..., 0]).mean(0)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(tp, pp, s=22)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("target presence rate"); ax.set_ylabel("predicted presence rate")
    ax.set_title(f"{platform}/{split} — presence calibration")
    ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, out, f"09_presence_calibration_{platform}_{split}.png")


def fig_cross(runs_root, out, lam="0.0", head="soft"):
    per = {}
    for platform, split in [("bluesky", "author"), ("reddit", "stratified")]:
        run, _ = rd(runs_root, platform, split, head, lam)
        df = load_pred(run, platform, split)
        if df is not None:
            per[platform] = pd.Series(per_dim_r2(df))
    if len(per) < 2:
        print("  need both platforms' runs"); return
    b = per["bluesky"]; r = per["reddit"]
    common = b.index.intersection(r.index)
    b, r = b[common].astype(float), r[common].astype(float)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].scatter(b, r, s=22)
    lims = [min(b.min(), r.min()) - 0.05, max(b.max(), r.max()) + 0.05]
    axes[0].plot(lims, lims, "k--", linewidth=1)
    axes[0].set_xlabel("Bluesky R²"); axes[0].set_ylabel("Reddit R²")
    axes[0].set_title("per-dimension R² (soft, λ=0.0)")
    axes[0].grid(True, linestyle=":", alpha=0.5)
    d = (r - b).sort_values()
    colors = ["#c0392b" if x < 0 else "#2e86c1" for x in d.values]
    axes[1].bar(range(len(d)), d.values, color=colors)
    axes[1].axhline(0, color="k", linewidth=0.8)
    axes[1].set_xticks(range(len(d))); axes[1].set_xticklabels(d.index, rotation=90, fontsize=6)
    axes[1].set_ylabel("ΔR² (Reddit − Bluesky)")
    axes[1].set_title("cross-platform difference (descriptive)")
    save(fig, out, "10_cross_platform.png")


def fig_train_eval(runs_root, platform, split, head, lam, out):
    run, name = rd(runs_root, platform, split, head, lam)
    df = load_cache(run, name)
    if df is None:
        return
    tr = df.dropna(subset=["train/true_avg_mse_OVERALL"])
    ev = df.dropna(subset=["eval/true_avg_mse_OVERALL"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(tr["step"], tr["train/true_avg_mse_OVERALL"], label="train", alpha=0.7)
    ax.plot(ev["step"], ev["eval/true_avg_mse_OVERALL"], label="eval", alpha=0.9)
    ax.set_xlabel("step"); ax.set_ylabel("MSE (mean over vars)")
    ax.set_title(f"{platform}/{split}/{head} λ={lam} — train vs eval")
    ax.legend(); ax.grid(True, linestyle=":", alpha=0.5)
    save(fig, out, f"11_train_vs_eval_{platform}_{split}.png")


def fig_family(runs_root, platform, split, head, lam, out):
    run, _ = rd(runs_root, platform, split, head, lam)
    df = load_pred(run, platform, split)
    if df is None:
        return
    r2 = pd.Series(per_dim_r2(df))
    fam = pd.Series({v: FAMILY[v] for v in r2.index})
    g = r2.groupby(fam).mean().sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(g.index, g.values, color="#2e86c1")
    ax.set_ylabel("mean test R²"); ax.set_title(f"{platform}/{split} — R² by codebook family")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    save(fig, out, f"12_family_r2_{platform}_{split}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_root", default=RUN_ROOT)
    ap.add_argument("--platform", choices=["bluesky", "reddit"], default="reddit")
    ap.add_argument("--split", default=None)
    ap.add_argument("--head", default="soft")
    ap.add_argument("--lam", default="0.0")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--run_dir", default=None, help="explicit run dir (e.g. a MoE run); overrides the name pattern")
    ap.add_argument("--figs", nargs="+", default=["all"],
                    choices=["all", "learning", "baselines", "lambda", "seeds", "perdim",
                             "rarity", "reliability", "entropy", "presence", "cross", "traineval", "family"])
    args = ap.parse_args()
    global RUN_DIR_OVERRIDE
    RUN_DIR_OVERRIDE = args.run_dir
    split = args.split or ("stratified" if args.platform == "reddit" else "author")
    want = lambda f: ("all" in args.figs) or (f in args.figs)
    os.makedirs(args.out, exist_ok=True)
    print(f"runs_root={args.runs_root}\nout={args.out}\nplatform={args.platform} split={split} head={args.head} lam={args.lam}")

    def safe(fn, *a):
        try:
            fn(*a)
        except Exception as e:  # keep going
            print(f"  [skip {fn.__name__}] {e}")

    if want("learning"):  safe(fig_learning, args.runs_root, args.platform, split, args.out)
    if want("baselines"): safe(fig_vs_baselines, args.runs_root, args.platform, split, args.head, args.lam, args.out)
    if want("lambda"):    safe(fig_lambda, args.runs_root, args.out)
    if want("seeds"):     safe(fig_seeds, args.runs_root, args.platform, split, args.lam, args.seeds, args.out)
    if want("perdim"):    safe(fig_perdim, args.runs_root, args.platform, split, args.head, args.lam, args.out)
    if want("rarity"):    safe(fig_r2_vs_rarity_entropy, args.runs_root, args.platform, split, args.head, args.lam, args.out)
    if want("reliability"): safe(fig_reliability, args.runs_root, args.platform, split, args.head, args.lam, args.out)
    if want("entropy"):   safe(fig_entropy_preservation, args.runs_root, args.platform, split, args.head, args.lam, args.out)
    if want("presence"):  safe(fig_presence_calibration, args.runs_root, args.platform, split, args.head, args.lam, args.out)
    if want("cross"):     safe(fig_cross, args.runs_root, args.out, args.lam, args.head)
    if want("traineval"): safe(fig_train_eval, args.runs_root, args.platform, split, args.head, args.lam, args.out)
    if want("family"):    safe(fig_family, args.runs_root, args.platform, split, args.head, args.lam, args.out)
    print("done.")


if __name__ == "__main__":
    main()
