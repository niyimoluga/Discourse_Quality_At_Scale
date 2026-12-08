#!/usr/bin/env python3
"""
base_baselines_consensus.py — Mean / BoW+Ridge / TF-IDF+Ridge against the consensus mean.

Target per variable = nanmean of the 5 labeller scores (the same quantity the consensus
model's expectation is evaluated against).
"""
import argparse
import os
import warnings
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from scipy.stats import pearsonr

warnings.filterwarnings("ignore", message="An input array is constant")

import common as C


def per_dim(Y_true, Y_pred):
    mask = ~np.isnan(Y_true)
    r2s, mses, maes, prs = [], [], [], []
    for i in range(Y_true.shape[1]):
        m = mask[:, i]
        if m.sum() < 10 or np.std(Y_true[m, i]) < 1e-8:
            continue
        yt, yp = Y_true[m, i], Y_pred[m, i]
        r2s.append(r2_score(yt, yp)); mses.append(mean_squared_error(yt, yp))
        maes.append(mean_absolute_error(yt, yp))
        prs.append(pearsonr(yt, yp)[0] if np.std(yp) > 1e-8 else 0.0)
    return float(np.mean(r2s)), float(np.mean(mses)), float(np.mean(maes)), float(np.mean(prs))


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
    args = ap.parse_args()

    parquet = args.parquet or C.DATA_PARQUET[args.platform]
    splits = args.splits or C.SPLIT_PARQUET[args.platform]
    lang_parquet = args.lang_parquet if args.lang_parquet is not None else C.LANG_PARQUET[args.platform]
    split_col = args.split_col or C.SPLIT_COL[(args.platform, args.split)]
    out = args.out or os.path.join(C.RUN_ROOT, f"baseline_consensus_{args.platform}_{args.split}.csv")

    df = pd.read_parquet(parquet)
    df = df.merge(pd.read_parquet(splits)[["comment_id", split_col]], on="comment_id", how="inner")
    df = C.apply_english(df, args.platform, lang_parquet, args.assume_english).reset_index(drop=True)
    df["input_text"] = [C.bluesky_text(r) if args.platform == "bluesky" else C.reddit_text(r)
                        for r in df.to_dict("records")]

    cols = [f"{v}__{lab}" for v in C.VAR_IDS for lab in C.LABELLERS]
    Y = df[cols].values.reshape(len(df), len(C.VAR_IDS), len(C.LABELLERS)).astype(float)
    Ymean = np.nanmean(Y, axis=-1)                       # (N,56)
    tr = (df[split_col] == "train").values
    te = (df[split_col] == "test").values

    results = []
    # mean baseline
    train_mu = np.nanmean(Ymean[tr], axis=0)
    Y_pred = np.tile(train_mu, (te.sum(), 1))
    results.append(dict(Model="Mean", **dict(zip(["Mean_R2", "Mean_MSE", "Mean_MAE", "Mean_Pearson"],
                                                  per_dim(Ymean[te], Y_pred)))))
    print(f"Mean: R2={results[-1]['Mean_R2']:.4f}")

    for name, vec in [("BoW", CountVectorizer(max_features=50000, ngram_range=(1, 1), min_df=3)),
                      ("TFIDF", TfidfVectorizer(max_features=100000, ngram_range=(1, 2), min_df=3, sublinear_tf=True))]:
        print(f"fitting {name}...")
        Xtr = vec.fit_transform(df.loc[tr, "input_text"]); Xte = vec.transform(df.loc[te, "input_text"])
        if name == "BoW":                       # l2-normalise raw counts (long Reddit docs)
            Xtr = normalize(Xtr); Xte = normalize(Xte)
        Ytr = Ymean[tr]; Yte = Ymean[te]
        cm = np.nanmean(Ytr, axis=0)
        ridge = Ridge(alpha=1.0).fit(Xtr, np.where(np.isnan(Ytr), cm, Ytr))
        results.append(dict(Model=name, **dict(zip(["Mean_R2", "Mean_MSE", "Mean_MAE", "Mean_Pearson"],
                                                    per_dim(Yte, ridge.predict(Xte))))))
        print(f"{name}: R2={results[-1]['Mean_R2']:.4f}")

    pd.DataFrame(results).to_csv(out, index=False)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
