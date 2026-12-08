#!/usr/bin/env python3
"""
audit_truncation.py — measure input token lengths and truncation risk for Task A.

Bluesky : [THREAD ROOT] .. [PARENT] .. [TARGET POST] ..   (standard 512)
Reddit  : [SUBREDDIT] .. [ORIGINAL POST] .. [PARENT COMMENT] .. [TARGET COMMENT] ..
          with per-field budgets + head/tail truncation.

Examples
--------
python audit_truncation.py --platform bluesky --sample 50000
python audit_truncation.py --platform reddit  --sample 50000 --budgets 24 88 120 240

If the Hub can't be reached (private dataset / offline), point at a local file:
  python audit_truncation.py --platform reddit --parquet /path/to/v2.parquet
Or pass the exact repo filename:
  python audit_truncation.py --platform reddit --data_files <name>.parquet

Notes
-----
* Dataset is gated -> run `huggingface-cli login` first.
* Lengths are computed WITHOUT padding; special tokens are accounted separately.
* Sampling makes this fast; use --sample 0 for the full set.
"""
import argparse
import json
import numpy as np
from transformers import AutoTokenizer

MODEL = "microsoft/deberta-v3-large"
LABELS_R = ["[SUBREDDIT]", "[ORIGINAL POST]", "[PARENT COMMENT]", "[TARGET COMMENT]"]


def dist(lengths):
    a = np.asarray(lengths)
    return {
        "n": int(a.size),
        "p50": float(np.percentile(a, 50)),
        "p90": float(np.percentile(a, 90)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "max": int(a.max()),
        "pct_over_512": float((a > 512).mean() * 100),
    }


def head_tail(tokens, budget):
    if len(tokens) <= budget:
        return tokens
    head = (budget + 1) // 2
    tail = budget - head
    return tokens[:head] + tokens[len(tokens) - tail:]


def tok_lens(tok, texts):
    """Batched, no padding, no specials -> list of token counts."""
    enc = tok(texts, truncation=False, padding=False, add_special_tokens=False)
    return [len(x) for x in enc["input_ids"]]


def load_df(platform, sample, seed=42, data_files=None, parquet=None):
    import pandas as pd
    if parquet:
        df = pd.read_parquet(parquet)
    else:
        from datasets import load_dataset
        if platform == "bluesky":
            ds = load_dataset("idealab-cs2/bluesky-discourse-quality",
                              data_files=data_files or "bluesky-discourse-quality.parquet",
                              token=True)
        else:
            name = "idealab-cs2/reddit-political-discourse-quality"
            ds = (load_dataset(name, data_files=data_files, token=True) if data_files
                  else load_dataset(name, token=True))
        if hasattr(ds, "keys"):
            split = "train" if "train" in ds else list(ds.keys())[0]
            df = ds[split].to_pandas()
        else:
            df = ds.to_pandas()
    if sample and sample < len(df):
        df = df.sample(n=sample, random_state=seed).reset_index(drop=True)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", choices=["bluesky", "reddit"], required=True)
    ap.add_argument("--sample", type=int, default=50000, help="0 = full set")
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--budgets", type=int, nargs=4, default=[24, 88, 120, 240])
    ap.add_argument("--data_files", default=None, help="exact parquet filename in the repo")
    ap.add_argument("--parquet", default=None, help="local parquet file (bypasses the Hub)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL)
    df = load_df(args.platform, args.sample,
                 data_files=args.data_files, parquet=args.parquet)
    res = {"platform": args.platform, "n_rows": int(len(df)), "max_length": args.max_length}

    if args.platform == "bluesky":
        full_texts = [
            f"[THREAD ROOT] {r.get('root_text') or ''} [PARENT] {r.get('parent_text') or ''} "
            f"[TARGET POST] {r.get('comment_text') or ''}"
            for r in df.to_dict("records")
        ]
        tgt_texts = [str(r.get("comment_text") or "") for r in df.to_dict("records")]

        full = np.asarray(tok_lens(tok, full_texts))
        target = np.asarray(tok_lens(tok, tgt_texts))
        prefix = full - target                      # content before the target
        with_specials = full + 2                    # [CLS] + [SEP]
        retained = np.maximum(0, args.max_length - (prefix + 1))  # target tokens kept (right trunc)
        partial = (retained < target)
        fully_cut = (retained <= 0)

        res["full_input_tokens"] = dist(with_specials)
        res["target_tokens"] = dist(target)
        res["truncation"] = {
            "pct_rows_over_512": float((with_specials > args.max_length).mean() * 100),
            "pct_target_partially_cut": float(partial.mean() * 100),
            "pct_target_fully_cut": float(fully_cut.mean() * 100),
        }

    else:
        budgets = args.budgets
        overhead = len(tok(" ".join(LABELS_R) + " \n", add_special_tokens=True)["input_ids"])
        recs = df.to_dict("records")
        sub, op, par, tgt = [], [], [], []
        for r in recs:
            s = f"r/{r.get('subreddit', '')}"
            d = str(r.get("subreddit_description") or "")
            sub.append(f"{s} — {d}" if d else s)
            t = str(r.get("op_title") or "")
            b = str(r.get("op_body") or "")
            op.append(f"{t}: {b}" if b else t)
            par.append(str(r.get("parent_text") or ""))
            tgt.append(str(r.get("comment_text") or ""))

        lens = {f: tok_lens(tok, texts) for f, texts in
                zip(["subreddit", "op", "parent", "target"], [sub, op, par, tgt])}
        over = {f: float(np.mean(np.asarray(v) > b) * 100) for f, v, b in
                zip(["subreddit", "op", "parent", "target"], lens.values(), budgets)}
        assembled = []
        for i in range(len(recs)):
            kept = sum(min(lens[f][i], b) for f, b in
                       zip(["subreddit", "op", "parent", "target"], budgets))
            assembled.append(kept + overhead)  # overhead incl [CLS]/[SEP]

        for f in ["subreddit", "op", "parent", "target"]:
            res[f] = dist(lens[f])
        res["budgeting"] = {
            "budgets": budgets,
            "content_budget_total": int(sum(budgets)),
            "overhead_tokens": overhead,
            "pct_field_over_budget": over,
            "assembled_max": int(np.max(assembled)),
            "pct_assembled_over_512": float((np.asarray(assembled) > args.max_length).mean() * 100),
        }

    print(json.dumps(res, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
        print("saved", args.out)


if __name__ == "__main__":
    main()
