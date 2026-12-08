#!/usr/bin/env python3
"""
smoke_test.py — measure real s/step + peak VRAM for the fp32 Task A runs.

It builds the exact inputs (Reddit per-field budgets / Bluesky standard),
pre-tokenises a sample, then trains N steps with the locked hyperparameters
and reports:
  * compute s/step and effective loop s/step (including data loading)
  * peak GPU memory (allocated / reserved)
  * estimated hours for the full run

Run it twice (--tf32 on / off) to decide the TF32 setting.

Examples
--------
CUDA_VISIBLE_DEVICES=0 python smoke_test.py --platform reddit  --labeller mistral3.2 \
    --parquet /data/nfs/.../reddit-political-discourse-quality-v2.parquet --steps 100
CUDA_VISIBLE_DEVICES=0 python smoke_test.py --platform bluesky --labeller mistral3.2 \
    --parquet /data/nfs/.../bluesky-discourse-quality.parquet --steps 100 --tf32
"""
import argparse
import json
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel

MODEL = "microsoft/deberta-v3-large"
VAR_IDS = [
    "D1a", "D1b", "D3+", "D3\u2212", "D4+", "D4\u2212", "D5+", "D5\u2212",
    "D6+", "D6\u2212", "D7+", "D7\u2212", "F7+", "F7\u2212", "D8", "D9", "D11",
    "A1", "A2", "A3+", "A3\u2212", "A4", "A5+", "A5\u2212", "A6", "A11",
    "A12", "A13", "F9", "E1+", "E1\u2212", "E2", "E3", "E4+", "E4\u2212", "E7",
    "I1+", "I1\u2212", "I3+", "I3\u2212", "I4", "I8", "I9", "F13",
    "P1", "P2", "P8", "P3", "P4", "P5+", "P5\u2212", "P6+", "P6\u2212", "P7", "P10", "P11",
]
LABELS_R = ["[SUBREDDIT]:", "[ORIGINAL POST]:", "[PARENT COMMENT]:", "[TARGET COMMENT]:"]


def seed_everything(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def load_df(platform, sample, seed=42, data_files=None, parquet=None):
    import pandas as pd
    if parquet:
        df = pd.read_parquet(parquet)
    else:
        from datasets import load_dataset
        if platform == "bluesky":
            ds = load_dataset("idealab-cs2/bluesky-discourse-quality",
                              data_files=data_files or "bluesky-discourse-quality.parquet", token=True)
        else:
            name = "idealab-cs2/reddit-political-discourse-quality"
            ds = (load_dataset(name, data_files=data_files, token=True) if data_files
                  else load_dataset(name, token=True))
        df = ds[("train" if "train" in ds else list(ds.keys())[0])].to_pandas() if hasattr(ds, "keys") else ds.to_pandas()
    if sample and sample < len(df):
        df = df.sample(n=sample, random_state=seed).reset_index(drop=True)
    return df


def field_ids(tok, text, budget):
    ids = tok(text, truncation=False, add_special_tokens=False)["input_ids"]
    if len(ids) > budget:
        h = (budget + 1) // 2
        t = budget - h
        ids = ids[:h] + ids[len(ids) - t:]
    return ids


def build_ids(tok, r, platform, budgets, max_length):
    if platform == "bluesky":
        text = (f"[THREAD ROOT] {r.get('root_text') or ''} [PARENT] {r.get('parent_text') or ''} "
                f"[TARGET POST] {r.get('comment_text') or ''}")
        return tok(text, truncation=True, max_length=max_length, add_special_tokens=True)["input_ids"], None
    # reddit: per-field budgets, labels kept
    sub = f"r/{r.get('subreddit', '')}"
    d = str(r.get("subreddit_description") or "")
    if d:
        sub = f"{sub} — {d}"
    op = str(r.get("op_title") or "")
    b = str(r.get("op_body") or "")
    if b:
        op = f"{op}: {b}"
    par = str(r.get("parent_text") or "")
    tgt = str(r.get("comment_text") or "")
    ids = [tok.cls_token_id]
    for lab, txt, bud in zip(LABELS_R, [sub, op, par, tgt], budgets):
        ids += tok(lab + " ", add_special_tokens=False)["input_ids"]
        ids += field_ids(tok, txt, bud)
    ids.append(tok.sep_token_id)
    if len(ids) > max_length:                     # safety only; audit says it never fires
        ids = ids[: max_length - 1] + [tok.sep_token_id]
    return ids, (sub, op, par, tgt)


class DS(Dataset):
    def __init__(self, ids_list, labels):
        self.ids = ids_list
        self.labels = labels

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return {"input_ids": self.ids[i], "labels": self.labels[i]}


def make_collate(pad_id):
    def collate(batch):
        lengths = [len(b["input_ids"]) for b in batch]
        maxlen = max(lengths)
        ids = torch.full((len(batch), maxlen), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), maxlen), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"], dtype=torch.long)
            mask[i, :n] = 1
        labels = torch.tensor(np.stack([b["labels"] for b in batch]), dtype=torch.float32)
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}
    return collate


class Dense(nn.Module):
    def __init__(self, n_out):
        super().__init__()
        try:
            self.encoder = AutoModel.from_pretrained(MODEL, dtype=torch.float32)
        except TypeError:
            self.encoder = AutoModel.from_pretrained(MODEL, torch_dtype=torch.float32)
        self.head = nn.Sequential(
            nn.Linear(1024, 512), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(512, 256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, n_out), nn.Sigmoid(),
        )

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.head(out.last_hidden_state[:, 0, :])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", choices=["reddit", "bluesky"], required=True)
    ap.add_argument("--labeller", default="mistral3.2")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--sample", type=int, default=20000)
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--budgets", type=int, nargs=4, default=[24, 88, 120, 240])
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--train_size", type=int, default=None, help="override full train size for the estimate")
    ap.add_argument("--tf32", action="store_true", help="enable TF32 matmul+cudnn (faster)")
    ap.add_argument("--data_files", default=None)
    ap.add_argument("--parquet", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = bool(args.tf32)
    torch.backends.cudnn.allow_tf32 = bool(args.tf32)

    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(MODEL)
    df = load_df(args.platform, args.sample, data_files=args.data_files, parquet=args.parquet)
    print(f"rows used: {len(df):,} | device: {device} | TF32: {args.tf32}")

    t0 = time.perf_counter()
    lab_cols = [f"{v}__{args.labeller}" for v in VAR_IDS]
    missing = [c for c in lab_cols if c not in df.columns]
    assert not missing, f"missing label columns: {missing[:5]} ..."
    labels = df[lab_cols].values.astype(np.float32)
    ids_list, max_assembled = [], 0
    for r in df.to_dict("records"):
        ids, _ = build_ids(tok, r, args.platform, args.budgets, args.max_length)
        ids_list.append(ids)
        max_assembled = max(max_assembled, len(ids))
    print(f"pre-tokenised {len(ids_list):,} rows in {time.perf_counter()-t0:.1f}s | max assembled len: {max_assembled}")
    if args.platform == "reddit":
        assert max_assembled <= args.max_length, "assembled sequence exceeded max_length!"

    loader = DataLoader(DS(ids_list, labels), batch_size=args.batch_size, shuffle=True,
                        collate_fn=make_collate(tok.pad_token_id), num_workers=args.num_workers,
                        pin_memory=(device.type == "cuda"), drop_last=True)

    model = Dense(len(VAR_IDS)).to(device).to(torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps_est = math.ceil((args.train_size or len(df)) / args.batch_size) * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps_est)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    step, compute_times, losses = 0, [], []
    loop_start = time.perf_counter()
    done = False
    while not done:
        for batch in loader:
            if step >= args.steps:
                done = True
                break
            ii = batch["input_ids"].to(device)
            am = batch["attention_mask"].to(device)
            lb = batch["labels"].to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ts = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            logits = model(ii, am)
            mask = ~torch.isnan(lb)
            loss = F.mse_loss(logits * mask, torch.nan_to_num(lb) * mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - ts
            if step >= args.warmup:
                compute_times.append(dt)
            losses.append(float(loss.item()))
            step += 1
            if step % 10 == 0:
                print(f"  step {step}/{args.steps} | loss {loss.item():.4f} | {dt*1000:.0f} ms")
    loop_wall = time.perf_counter() - loop_start

    compute_s = float(np.mean(compute_times)) if compute_times else float("nan")
    loop_s = loop_wall / max(step, 1)
    train_size = args.train_size or len(df)
    full_steps = math.ceil(train_size / args.batch_size) * args.epochs
    est_hours = full_steps * loop_s / 3600

    rep = {
        "platform": args.platform, "labeller": args.labeller, "tf32": bool(args.tf32),
        "steps": step, "batch_size": args.batch_size, "device": str(device),
        "rows_pretokenised": len(ids_list), "max_assembled_len": int(max_assembled),
        "compute_s_per_step": round(compute_s, 4),
        "loop_s_per_step": round(loop_s, 4),
        "steps_per_sec": round(1.0 / loop_s, 3),
        "loss_first": round(losses[0], 4) if losses else None,
        "loss_last": round(losses[-1], 4) if losses else None,
        "all_finite": bool(np.all(np.isfinite(losses))),
        "train_size_assumed": int(train_size),
        "full_steps": int(full_steps),
        "est_hours_per_job": round(est_hours, 2),
    }
    if device.type == "cuda":
        rep["peak_alloc_gb"] = round(torch.cuda.max_memory_allocated(device) / 1e9, 2)
        rep["peak_reserved_gb"] = round(torch.cuda.max_memory_reserved(device) / 1e9, 2)
    print(json.dumps(rep, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rep, f, indent=2)
        print("saved", args.out)


if __name__ == "__main__":
    main()
