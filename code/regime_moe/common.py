"""
common.py — shared constants/helpers for Regime MoE (MMoE / CGC / PLE heads).

Mirrors run_script_predict_ground_truth_no_labellers/common.py and adds the
codebook-family task definition. Keep VAR_IDS / LABELLERS in sync.
"""
import os
import json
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
GRID = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
N_BINS = len(GRID)

WANDB_ENTITY = "niyimoluga85-universty-of-technology-graz"
WANDB_PROJECT = "56-dims-regression"

RUN_ROOT = os.environ.get("RUN_ROOT", "/data/nfs/larry/runs_time/56_dims_reditts")
CACHE_ROOT = os.environ.get("CACHE_ROOT", os.path.join(RUN_ROOT, "tokenized_cache"))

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


# ── codebook families -> task grouping ───────────────────────────────────────
def family_of(v):
    if v.startswith(("D", "F7")):
        return "Reasoning"
    if v.startswith(("A", "F9")):
        return "Conflict"
    if v.startswith("E"):
        return "Epistemic"
    if v.startswith(("I", "F13")):
        return "Interaction"
    return "Democratic"


FAMILY_ORDER = ["Reasoning", "Conflict", "Epistemic", "Interaction", "Democratic"]


def resolve_tasks(tasks, task_map=None):
    """Return {task_name: [var indices in VAR_IDS]}."""
    if tasks == "families":
        return {fam: [i for i, v in enumerate(VAR_IDS) if family_of(v) == fam] for fam in FAMILY_ORDER}
    if tasks == "custom":
        if not task_map:
            raise SystemExit("--tasks custom requires --task_map <json> = {task: [var, ...]}")
        m = json.load(open(task_map))
        return {t: [VAR_IDS.index(v) for v in vs] for t, vs in m.items()}
    raise SystemExit(f"unknown --tasks {tasks}")
