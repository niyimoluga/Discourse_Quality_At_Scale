"""
common.py — shared constants/helpers for the consensus (ground-truth) pipeline.

Mirrors run_scripts_5labellers/common.py and adds soft-target helpers.
Keep VAR_IDS / LABELLERS in sync with the per-labeller folder.
"""
import os
import random
import numpy as np
import pandas as pd
import torch

MODEL = "microsoft/deberta-v3-large"
LABELLERS = ["qwen3.5", "gemma4", "mistral3.2", "gptoss", "granite4.2"]

VAR_IDS = [
    "D1a", "D1b", "D3+", "D3\u2212", "D4+", "D4\u2212", "D5+", "D5\u2212",
    "D6+", "D6\u2212", "D7+", "D7\u2212", "F7+", "F7\u2212", "D8", "D9", "D11",
    "A1", "A2", "A3+", "A3\u2212", "A4", "A5+", "A5\u2212", "A6", "A11",
    "A12", "A13", "F9", "E1+", "E1\u2212", "E2", "E3", "E4+", "E4\u2212", "E7",
    "I1+", "I1\u2212", "I3+", "I3\u2212", "I4", "I8", "I9", "F13",
    "P1", "P2", "P8", "P3", "P4", "P5+", "P5\u2212", "P6+", "P6\u2212", "P7", "P10", "P11",
]

GRID = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)   # 5 rating levels

WANDB_ENTITY = "niyimoluga85-universty-of-technology-graz"
WANDB_PROJECT = "56-dims-regression"

RUN_ROOT = os.environ.get("RUN_ROOT", "/data/nfs/larry/runs_time/56_dims_reditts")
CACHE_ROOT = os.environ.get("CACHE_ROOT", os.path.join(RUN_ROOT, "tokenized_cache"))
DATA_PARQUET = {"bluesky": os.environ.get("BLUESKY_PARQUET", ""),
                "reddit": os.environ.get("REDDIT_PARQUET", "")}
SPLIT_PARQUET = {"bluesky": os.environ.get("BLUESKY_SPLITS", ""),
                 "reddit": os.environ.get("REDDIT_SPLITS", "")}
LANG_PARQUET = {"bluesky": os.environ.get("BLUESKY_LANG", "phase1_language_flags.parquet"),
                "reddit": os.environ.get("REDDIT_LANG", "")}

SPLIT_COL = {
    ("bluesky", "author"): "split_author",
    ("bluesky", "temporal"): "split_temporal",
    ("reddit", "stratified"): "split_stratified",
    ("reddit", "subreddit_grouped"): "split_subreddit_grouped",
}


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def set_tf32(on=True):
    torch.backends.cuda.matmul.allow_tf32 = bool(on)
    torch.backends.cudnn.allow_tf32 = bool(on)


def apply_english(df, platform, lang_parquet, assume_english):
    if lang_parquet and os.path.exists(lang_parquet) and "lang" not in df.columns:
        lf = pd.read_parquet(lang_parquet)[["comment_id", "lang"]]
        df = df.merge(lf, on="comment_id", how="left")
    if "lang" in df.columns:
        n0 = len(df)
        df = df[df["lang"] == "en"].copy()
        print(f"English filter: {n0:,} -> {len(df):,}")
    elif not assume_english and not (lang_parquet and os.path.exists(lang_parquet)):
        print("WARNING: no 'lang' column; proceeding without an English filter.")
    return df


def bluesky_text(r):
    return (f"[THREAD ROOT] {r.get('root_text') or ''} "
            f"[PARENT] {r.get('parent_text') or ''} "
            f"[TARGET POST] {r.get('comment_text') or ''}")


def reddit_text(r):
    sub = f"r/{r.get('subreddit', '')}"
    d = str(r.get("subreddit_description") or "")
    if d:
        sub = f"{sub} \u2014 {d}"
    op = str(r.get("op_title") or "")
    b = str(r.get("op_body") or "")
    if b:
        op = f"{op}: {b}"
    return (f"[SUBREDDIT]: {sub} [ORIGINAL POST]: {op} "
            f"[PARENT COMMENT]: {r.get('parent_text') or ''} "
            f"[TARGET COMMENT]: {r.get('comment_text') or ''}")


# ── soft targets ─────────────────────────────────────────────────────────────
def soft_from_scores(scores):
    """scores: (..., n_models) array possibly with NaN -> (p[...,5], n_models)."""
    scores = np.asarray(scores, dtype=np.float32)
    valid = ~np.isnan(scores)
    n = valid.sum(-1)
    p = np.zeros(scores.shape[:-1] + (len(GRID),), dtype=np.float32)
    for k, g in enumerate(GRID):
        p[..., k] = ((scores == g) & valid).sum(-1)
    p = p / np.maximum(n[..., None], 1)
    return p, n
