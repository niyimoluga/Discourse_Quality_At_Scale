#!/usr/bin/env python3
"""
build_consensus_targets.py — persistent 5-bin soft targets for the consensus model.

For every (example, variable) it stores the histogram of the 5 labeller scores over
the grid {0, .25, .5, .75, 1}, plus the mean, plurality and n_models.

Output: <RUN_ROOT>/consensus_targets_{platform}_{split}.npz
  comment_id (U), split (U), p (N,56,5) float16, mean (N,56) float32,
  plurality (N,56) float32, n_models (N,56) int8
"""
import argparse
import os
import numpy as np
import pandas as pd

import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", choices=["bluesky", "reddit"], required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--parquet", default=None)
    ap.add_argument("--splits", default=None)
    ap.add_argument("--split_col", default=None)
    ap.add_argument("--lang_parquet", default=None)
    ap.add_argument("--assume_english", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    parquet = args.parquet or C.DATA_PARQUET[args.platform]
    splits = args.splits or C.SPLIT_PARQUET[args.platform]
    lang_parquet = args.lang_parquet if args.lang_parquet is not None else C.LANG_PARQUET[args.platform]
    split_col = args.split_col or C.SPLIT_COL[(args.platform, args.split)]
    out = args.out or os.path.join(C.RUN_ROOT, f"consensus_targets_{args.platform}_{args.split}.npz")

    df = pd.read_parquet(parquet)
    df = df.merge(pd.read_parquet(splits)[["comment_id", split_col]], on="comment_id", how="inner")
    df = C.apply_english(df, args.platform, lang_parquet, args.assume_english).reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit).reset_index(drop=True)

    score_cols = [f"{v}__{lab}" for v in C.VAR_IDS for lab in C.LABELLERS]
    missing = [c for c in score_cols if c not in df.columns]
    assert not missing, f"missing score columns: {missing[:5]} ..."

    N = len(df)
    S = df[score_cols].values.astype(np.float32).reshape(N, len(C.VAR_IDS), len(C.LABELLERS))
    p, n = C.soft_from_scores(S)                       # (N,56,5), (N,56)
    mean = np.nanmean(S, axis=-1)                      # (N,56)
    plurality = C.GRID[np.argmax(p, axis=-1)]          # (N,56)

    comment_id = np.array(df["comment_id"].astype(str).tolist(), dtype=str)
    split_arr = np.array(df[split_col].astype(str).tolist(), dtype=str)
    np.savez(out, comment_id=comment_id, split=split_arr,
             p=p.astype(np.float16), mean=mean, plurality=plurality,
             n_models=n.astype(np.int8))
    print(f"saved {out}  ({N:,} rows)")

    # per-variable summary
    eps = 1e-9
    ent = -(p * np.log(p + eps)).sum(-1)               # (N,56)
    summary = pd.DataFrame({
        "var": C.VAR_IDS,
        "mean": np.nanmean(mean, axis=0),
        "zero_rate": (np.nan_to_num(mean) == 0).mean(axis=0),
        "mean_entropy": np.nanmean(ent, axis=0),
        "mean_n_models": n.mean(axis=0),
    })
    csv = out.replace(".npz", "_summary.csv")
    summary.to_csv(csv, index=False)
    print(summary.round(4).to_string(index=False))
    print(f"saved {csv}")


if __name__ == "__main__":
    main()
