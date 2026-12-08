#!/usr/bin/env python3
"""
select_lambda.py — apply the pre-registered lambda rule to the Reddit sweep.

Rule: default lambda = 0. Adopt lambda = 0.5 / 1.0 only if the best-val mean R2 improves
by > 0.005 AND val KL is within +5% of lambda = 0. Ties -> lambda = 0.

Reads the per-run thesis_cache CSVs from the sweep and writes lambda_selection.csv.
"""
import argparse
import os
import numpy as np
import pandas as pd


def read_run(run_dir, run_name):
    csv = os.path.join(run_dir, f"thesis_cache_{run_name}.csv")
    if not os.path.exists(csv):
        return None
    df = pd.read_csv(csv, encoding="utf-8")
    ev = df.dropna(subset=["eval/true_avg_mse_OVERALL"])
    if ev.empty:
        return None
    row = ev.loc[ev["eval/true_avg_mse_OVERALL"].idxmin()]   # best-val-MSE checkpoint
    return {"best_val_mse": float(row["eval/true_avg_mse_OVERALL"]),
            "val_r2": float(row["eval/r2_OVERALL"]),
            "val_kl": float(row.get("eval/kl", np.nan))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_root", default=os.environ.get("RUN_ROOT", "/data/nfs/larry/runs_time/56_dims_reditts"))
    ap.add_argument("--platform", default="reddit")
    ap.add_argument("--split", default="stratified")
    ap.add_argument("--lams", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = {}
    for lam in args.lams:
        name = f"{args.platform}_{args.split}_consensus_soft_lam{lam}_fp32"
        res = read_run(os.path.join(args.runs_root, name), name)
        if res:
            rows[lam] = res
            print(f"lam={lam}: val_r2={res['val_r2']:.4f}  val_kl={res['val_kl']:.4f}")

    assert 0.0 in rows, "missing lambda=0 run"
    base = rows[0.0]
    chosen, reason = 0.0, "default (lambda=0)"
    for lam in sorted(x for x in rows if x > 0):
        r = rows[lam]
        r2_ok = (r["val_r2"] - base["val_r2"]) > 0.005
        kl_ok = (not np.isfinite(base["val_kl"])) or (r["val_kl"] <= base["val_kl"] * 1.05)
        if r2_ok and kl_ok:
            chosen, reason = lam, f"R2 +{r['val_r2']-base['val_r2']:.4f} (>0.005) and KL within +5%"
            break

    out_rows = [{"lambda": lam, "val_r2": rows[lam]["val_r2"], "val_kl": rows[lam]["val_kl"],
                 "selected": lam == chosen, "reason": reason if lam == chosen else ""} for lam in sorted(rows)]
    out = args.out or os.path.join(args.runs_root, "lambda_selection.csv")
    pd.DataFrame(out_rows).to_csv(out, index=False)
    print(f"\nchosen lambda = {chosen}  ({reason})\nsaved {out}")


if __name__ == "__main__":
    main()
