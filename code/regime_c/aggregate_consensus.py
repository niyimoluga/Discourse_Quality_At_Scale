#!/usr/bin/env python3
"""
aggregate_consensus.py — metrics for the consensus model + per-labeller bridge.

Primary   : per-variable R2/MSE/MAE/Pearson of the predicted expectation vs the mean target.
Secondary : KL, argmax accuracy, quadratic weighted kappa (from the saved distributions).
Bridge    : consensus expectation vs each labeller's column, compared with the dedicated
            per-labeller model on that same column.

Output filenames are tagged with head + lambda so different heads/lambdas do NOT overwrite
each other, e.g. master_consensus_reddit_stratified_soft_lam0.0.csv.
"""
import argparse
import os
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, cohen_kappa_score
from scipy.stats import pearsonr

import common as C


def per_dim(Y_true, Y_pred):
    mask = ~np.isnan(Y_true)
    rows = []
    for i, v in enumerate(C.VAR_IDS):
        m = mask[:, i]
        if m.sum() < 10 or np.std(Y_true[m, i]) < 1e-8:
            continue
        yt, yp = Y_true[m, i], Y_pred[m, i]
        rows.append({"Dimension": v, "n": int(m.sum()), "R2": r2_score(yt, yp),
                     "MSE": mean_squared_error(yt, yp), "MAE": mean_absolute_error(yt, yp),
                     "Pearson": pearsonr(yt, yp)[0] if np.std(yp) > 1e-8 else 0.0})
    return pd.DataFrame(rows)


def dist_metrics(pred, target):
    eps = 1e-9
    valid = ~np.isnan(target).all(-1) & (target.sum(-1) > 0)
    p = target[valid]; q = pred[valid]
    kl = float((p * (np.log(p + eps) - np.log(q + eps))).sum(-1).mean())
    acc = float((p.argmax(-1) == q.argmax(-1)).mean())
    qwk = float(cohen_kappa_score(p.argmax(-1).ravel(), q.argmax(-1).ravel(), weights="quadratic"))
    return {"KL": kl, "argmax_acc": acc, "QWK_mode": qwk}


def qwk_rounded(Y_true, Y_pred):
    """QWK on rounded expectations (matches make_summary_tables.py)."""
    m = ~np.isnan(Y_true) & ~np.isnan(Y_pred)
    yt = np.clip(np.round(Y_true[m] * 4).astype(int), 0, 4)
    yp = np.clip(np.round(Y_pred[m] * 4).astype(int), 0, 4)
    if len(np.unique(yp)) < 2:
        return float("nan")
    return float(cohen_kappa_score(yt, yp, weights="quadratic"))


def tag_of(head, lam):
    return f"{head}_lam{lam}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", choices=["bluesky", "reddit"])
    ap.add_argument("--split")
    ap.add_argument("--head", default="soft")
    ap.add_argument("--lam", default="0.0")
    ap.add_argument("--runs_root", default=C.RUN_ROOT)
    ap.add_argument("--run_dir", default=None, help="explicit run dir (e.g. a MoE run); overrides runs_root/name")
    ap.add_argument("--out_tag", default=None, help="suffix for output filenames (default head_lam)")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--bridge", action="store_true")
    ap.add_argument("--cross", action="store_true", help="build cross-platform tables (soft lam=0.0)")
    ap.add_argument("--cross_lam", default="0.0")
    args = ap.parse_args()
    out = args.out_dir or args.runs_root
    os.makedirs(out, exist_ok=True)

    if args.cross:
        cross(out, args.cross_lam)
        return
    if not (args.platform and args.split):
        ap.error("pass --platform/--split, or --cross")

    tag = args.out_tag or tag_of(args.head, args.lam)
    if args.run_dir:
        run = args.run_dir
    else:
        run = os.path.join(args.runs_root, f"{args.platform}_{args.split}_consensus_{tag_of(args.head, args.lam)}_fp32")
    pred_csv = os.path.join(run, f"test_pred_consensus_{args.platform}_{args.split}.csv")
    dist_npz = os.path.join(run, f"test_dist_consensus_{args.platform}_{args.split}.npz")
    if not os.path.exists(pred_csv):
        raise SystemExit(f"missing {pred_csv}")

    df = pd.read_csv(pred_csv, encoding="utf-8")
    Y_true = df[[f"{v}_true" for v in C.VAR_IDS]].values.astype(float)
    Y_pred = df[[f"{v}_pred" for v in C.VAR_IDS]].values.astype(float)
    pdm = per_dim(Y_true, Y_pred)
    pdm.to_csv(os.path.join(out, f"per_dimension_consensus_{args.platform}_{args.split}_{tag}.csv"), index=False)

    row = {"platform": args.platform, "split": args.split, "head": args.head, "lambda": args.lam,
           "Mean_R2": pdm["R2"].mean(), "Mean_MSE": pdm["MSE"].mean(),
           "Mean_MAE": pdm["MAE"].mean(), "Mean_Pearson": pdm["Pearson"].mean(), "n_dims": len(pdm)}
    if os.path.exists(dist_npz):
        z = np.load(dist_npz)
        row.update(dist_metrics(z["pred_dist"].astype(float), z["target_dist"].astype(float)))
    row["QWK_rounded"] = qwk_rounded(Y_true, Y_pred)
    pd.DataFrame([row]).to_csv(os.path.join(out, f"master_consensus_{args.platform}_{args.split}_{tag}.csv"), index=False)
    print(pd.DataFrame([row]).round(4).to_string(index=False))

    if args.bridge:
        bridge(args.platform, args.split, args.runs_root, out, tag, Y_pred)


def bridge(platform, split, runs_root, out, tag, cons_pred):
    """R2(consensus, labeller L) vs R2(dedicated model, L) for each labeller."""
    rows = []
    for lab in C.LABELLERS:
        p = os.path.join(runs_root, f"{platform}_{split}_dense_{lab}_fp32",
                         f"test_predictions_{platform}_{split}.csv")
        if not os.path.exists(p):
            print(f"MISSING {p} (skipping {lab})")
            continue
        d = pd.read_csv(p, encoding="utf-8")
        assert len(d) == len(cons_pred), f"row mismatch for {lab}: {len(d)} vs {len(cons_pred)}"
        for i, v in enumerate(C.VAR_IDS):
            y = d[f"{v}_true"].values.astype(float)
            m = ~np.isnan(y)
            if m.sum() < 10 or np.std(y[m]) < 1e-8:
                continue
            rows.append({
                "Labeller": lab, "Dimension": v,
                "R2_consensus": r2_score(y[m], cons_pred[m, i]),
                "R2_dedicated": r2_score(y[m], d[f"{v}_pred"].values.astype(float)[m]),
            })
    bdf = pd.DataFrame(rows)
    bdf["delta_consensus_minus_dedicated"] = bdf["R2_consensus"] - bdf["R2_dedicated"]
    bdf.to_csv(os.path.join(out, f"bridge_{platform}_{split}_{tag}.csv"), index=False)
    print("\n=== bridge (mean over dimensions) ===")
    print(bdf.groupby("Labeller")[["R2_consensus", "R2_dedicated", "delta_consensus_minus_dedicated"]]
          .mean().round(4).to_string())


def cross(out_dir, lam="0.0"):
    bt = os.path.join(out_dir, f"master_consensus_bluesky_author_soft_lam{lam}.csv")
    rt = os.path.join(out_dir, f"master_consensus_reddit_stratified_soft_lam{lam}.csv")
    if not (os.path.exists(bt) and os.path.exists(rt)):
        raise SystemExit(f"need {os.path.basename(bt)} and {os.path.basename(rt)} first")
    b = pd.read_csv(bt).iloc[0]
    r = pd.read_csv(rt).iloc[0]
    merged = pd.DataFrame([{
        "metric": m,
        "Bluesky_author": b[m], "Reddit_stratified": r[m],
        "delta_Reddit_minus_Bluesky": r[m] - b[m],
    } for m in ["Mean_R2", "Mean_MSE", "Mean_MAE", "Mean_Pearson", "KL", "argmax_acc", "QWK_mode", "QWK_rounded"]])
    merged.to_csv(os.path.join(out_dir, "cross_platform_consensus.csv"), index=False)
    print(merged.round(4).to_string(index=False))
    print("saved cross_platform_consensus.csv")


if __name__ == "__main__":
    main()
