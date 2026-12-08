#!/usr/bin/env python3
"""
train_consensus.py — ONE classifier that predicts the aggregated ground truth (56 scores).

Heads
  soft    : 56 x 5 logits -> softmax per variable -> expected score   (primary)
  twopart : presence logit (56) + intensity logits (56 x 4) -> combined distribution
  scalar  : 56 sigmoid outputs -> MSE to the mean                     (fallback)

Loss: soft CE (+ optional lambda * MSE on the expectation); twopart uses BCE + soft CE.

Logs the full lab CSV schema (per-dimension train MSE and eval MSE/R2) plus
distributional keys, to W&B and thesis_cache_{run}.csv. Checkpoints on NFS.

Example
-------
CUDA_VISIBLE_DEVICES=0 python train_consensus.py \
    --platform reddit --split stratified --head soft --lam 0.0
"""
import argparse
import json
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel

import common as C

GRID = torch.tensor(C.GRID, dtype=torch.float32)
GRID_POS = GRID[1:]                       # .25 .5 .75 1.0


# ── model ────────────────────────────────────────────────────────────────────
class Trunk(nn.Module):
    def __init__(self, d_in=1024):
        super().__init__()
        try:
            self.encoder = AutoModel.from_pretrained(C.MODEL, dtype=torch.float32)
        except TypeError:
            self.encoder = AutoModel.from_pretrained(C.MODEL, torch_dtype=torch.float32)
        self.mlp = nn.Sequential(
            nn.Linear(d_in, 512), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(512, 256), nn.GELU(), nn.Dropout(0.1))

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.mlp(out.last_hidden_state[:, 0, :])


class ConsensusModel(nn.Module):
    def __init__(self, head, n_vars):
        super().__init__()
        self.head, self.n_vars = head, n_vars
        self.trunk = Trunk()
        if head == "soft":
            self.out = nn.Linear(256, n_vars * 5)
        elif head == "twopart":
            self.pres = nn.Linear(256, n_vars)
            self.inten = nn.Linear(256, n_vars * 4)
        else:  # scalar
            self.out = nn.Linear(256, n_vars)

    def forward(self, input_ids, attention_mask):
        h = self.trunk(input_ids, attention_mask)
        if self.head == "soft":
            z = self.out(h).view(-1, self.n_vars, 5)
            y = torch.softmax(z, dim=-1)
            s = (y * GRID.to(h.device)).sum(-1)
            return s, y, z
        if self.head == "twopart":
            pres_logit = self.pres(h)
            inten_logit = self.inten(h).view(-1, self.n_vars, 4)
            p = torch.sigmoid(pres_logit)
            q = torch.softmax(inten_logit, dim=-1)
            y = torch.cat([(1 - p).unsqueeze(-1), p.unsqueeze(-1) * q], dim=-1)
            s = p * (q * GRID_POS.to(h.device)).sum(-1)
            return s, y, (pres_logit, inten_logit)
        s = torch.sigmoid(self.out(h))
        return s, None, None


# ── data ─────────────────────────────────────────────────────────────────────
class TargetDS(Dataset):
    def __init__(self, ids, masks, p, mean, n):
        self.ids, self.masks, self.p, self.mean, self.n = ids, masks, p, mean, n

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return {"input_ids": self.ids[i], "attention_mask": self.masks[i],
                "p": self.p[i], "mean": self.mean[i], "n": self.n[i]}


def make_collate(pad_id):
    def collate(batch):
        lengths = [len(b["input_ids"]) for b in batch]
        L = max(lengths)
        ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), L), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"], dtype=torch.long)
            mask[i, :k] = 1
        return {"input_ids": ids, "attention_mask": mask,
                "p": torch.tensor(np.stack([b["p"] for b in batch]), dtype=torch.float32),
                "mean": torch.tensor(np.stack([b["mean"] for b in batch]), dtype=torch.float32),
                "n": torch.tensor(np.stack([b["n"] for b in batch]), dtype=torch.float32)}
    return collate


def soft_ce(p, logy):
    return -(p * logy).sum(-1)


def head_loss(model, out, batch, lam, device):
    s, y, extra = out
    p = batch["p"].to(device)
    mean = batch["mean"].to(device)
    n = batch["n"].to(device)
    mask = (n > 0).float()
    s = s * mask                                            # zero-out invalid cells
    mse = ((s - torch.nan_to_num(mean)) ** 2 * mask).sum() / mask.sum().clamp(min=1)
    if model.head == "soft":
        ce = (soft_ce(p, F.log_softmax(extra, dim=-1)) * mask).sum() / mask.sum().clamp(min=1)
    elif model.head == "twopart":
        pres_logit, inten_logit = extra
        pres = torch.sigmoid(pres_logit)
        t_pres = p[..., 1:].sum(-1)                          # target presence
        bce = (F.binary_cross_entropy(pres.clamp(1e-6, 1 - 1e-6), t_pres, reduction="none") * mask).sum() / mask.sum().clamp(min=1)
        valid_i = (t_pres > 0).float()
        t_int = p[..., 1:] / t_pres.clamp(min=1e-6).unsqueeze(-1)
        ce_i = (soft_ce(t_int, F.log_softmax(inten_logit, dim=-1)) * valid_i).sum() / valid_i.sum().clamp(min=1)
        ce = bce + ce_i
    else:
        ce = torch.zeros((), device=device)
    return ce + lam * mse, ce.detach(), mse.detach()


@torch.no_grad()
def evaluate(model, loader, device, train_means, lam):
    model.eval()
    nv = len(C.VAR_IDS)
    ss = torch.zeros(nv); ss_tot = torch.zeros(nv); cnt = torch.zeros(nv)
    ces, kls, accs, losses = [], [], [], []
    for b in loader:
        ii, am = b["input_ids"].to(device), b["attention_mask"].to(device)
        s, y, extra = model(ii, am)
        losses.append(float(head_loss(model, (s, y, extra), b, lam, device)[0].detach()))
        p = b["p"].to(device); mean = b["mean"].to(device); n = b["n"].to(device)
        mask = (n > 0).float()
        s = s * mask
        sq = (s - torch.nan_to_num(mean)) ** 2 * mask
        ss += sq.sum(0).cpu()
        ss_tot += ((torch.nan_to_num(mean) - train_means.to(device)) ** 2 * mask).sum(0).cpu()
        cnt += mask.sum(0).cpu()
        if y is not None:
            logy = torch.log(y.clamp(min=1e-9))
            ce = -(p * logy).sum(-1) * mask
            ces.append(ce.sum().item())
            kls.append((p * (torch.log(p.clamp(min=1e-9)) - logy)).sum(-1).mul(mask).sum().item())
            acc = ((y.argmax(-1) == p.argmax(-1)).float() * mask).sum().item()
            accs.append(acc)
    n_tot = max(cnt.sum().item(), 1)
    mse_dim = ss / cnt.clamp(min=1)
    r2_dim = 1 - ss / ss_tot.clamp(min=1e-9)
    return {"loss": float(np.mean(losses)) if losses else float("nan"),
            "mse_dim": mse_dim, "r2_dim": r2_dim,
            "ce": sum(ces) / n_tot, "kl": sum(kls) / n_tot, "acc": sum(accs) / n_tot}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", choices=["bluesky", "reddit"], required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--head", choices=["soft", "twopart", "scalar"], default="soft")
    ap.add_argument("--pres_init", choices=["default", "base"], default="default",
                    help="twopart only: initialise presence bias to per-variable base rates")
    ap.add_argument("--lam", type=float, default=0.0, help="weight on MSE(expectation)")
    ap.add_argument("--cache_dir", default=None)
    ap.add_argument("--targets", default=None)
    ap.add_argument("--out_root", default=C.RUN_ROOT)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log_steps", type=int, default=50)
    ap.add_argument("--eval_steps", type=int, default=500)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--tf32", dest="tf32", action="store_true", default=True)
    ap.add_argument("--no_tf32", dest="tf32", action="store_false")
    ap.add_argument("--no_wandb", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    C.seed_everything(args.seed)
    C.set_tf32(args.tf32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache_dir = args.cache_dir or os.path.join(C.CACHE_ROOT, f"{args.platform}_{args.split}")
    targets = args.targets or os.path.join(C.RUN_ROOT, f"consensus_targets_{args.platform}_{args.split}.npz")
    seed_suffix = "" if args.seed == 42 else f"_s{args.seed}"
    run_name = f"{args.platform}_{args.split}_consensus_{args.head}_lam{args.lam}_fp32{seed_suffix}"
    out_dir = os.path.join(args.out_root, run_name)
    os.makedirs(out_dir, exist_ok=True)
    print(f"run: {run_name}\ncache: {cache_dir}\ntargets: {targets}\nout: {out_dir}\ntf32={args.tf32}")

    # ── data ──────────────────────────────────────────────────────────────
    from datasets import load_from_disk
    ds = load_from_disk(cache_dir)
    tz = np.load(targets, allow_pickle=False)
    # align targets to cache order by comment_id
    tgt_map = {cid: i for i, cid in enumerate(tz["comment_id"])}
    idx = np.array([tgt_map[c] for c in ds["comment_id"]], dtype=np.int64)
    assert len(idx) == len(ds), "cache/targets length mismatch"
    p_all = tz["p"][idx].astype(np.float32)        # (N,56,5)
    mean_all = tz["mean"][idx].astype(np.float32)  # (N,56)
    n_all = tz["n_models"][idx].astype(np.float32)
    splits = np.array(ds["split"])
    if args.limit:
        sel = slice(0, args.limit)
        p_all, mean_all, n_all, splits = p_all[sel], mean_all[sel], n_all[sel], splits[sel]
    ids_all, masks_all = ds["input_ids"], ds["attention_mask"]

    trn = np.where(splits == "train")[0]; val = np.where(splits == "val")[0]; tst = np.where(splits == "test")[0]
    print(f"split sizes -> train {len(trn):,} | val {len(val):,} | test {len(tst):,}")
    assert len(trn) and len(val) and len(tst)

    train_means = torch.tensor(np.nanmean(mean_all[trn], axis=0), dtype=torch.float32)
    tok = AutoTokenizer.from_pretrained(C.MODEL)
    collate = make_collate(tok.pad_token_id)

    def subset(ix):
        return TargetDS([ids_all[i] for i in ix], [masks_all[i] for i in ix],
                        p_all[ix], mean_all[ix], n_all[ix])
    pin = device.type == "cuda"
    tr_loader = DataLoader(subset(trn), batch_size=args.batch_size, shuffle=True, collate_fn=collate,
                           num_workers=args.num_workers, pin_memory=pin, drop_last=True)
    va_loader = DataLoader(subset(val), batch_size=args.batch_size, shuffle=False, collate_fn=collate,
                           num_workers=args.num_workers, pin_memory=pin)
    te_loader = DataLoader(subset(tst), batch_size=args.batch_size, shuffle=False, collate_fn=collate,
                           num_workers=args.num_workers, pin_memory=pin)

    # ── model ─────────────────────────────────────────────────────────────
    model = ConsensusModel(args.head, len(C.VAR_IDS)).to(device).to(torch.float32)
    if args.head == "twopart" and args.pres_init == "base":
        t_pres = p_all[trn][..., 1:].sum(-1).mean(0)          # (56,) presence rate
        base = np.clip(t_pres, 1e-3, 1 - 1e-3)
        with torch.no_grad():
            model.pres.bias.copy_(torch.tensor(np.log(base / (1 - base)), dtype=torch.float32))
        print(f"presence bias initialised to base rates [{base.min():.3f}, {base.max():.3f}]")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    total_steps = len(tr_loader) * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

    columns = (["step", "epoch", "train/loss", "train/lr", "train/grad_norm",
                "train/true_avg_mse_OVERALL"] +
               [f"train/true_avg_mse_{v}" for v in C.VAR_IDS] +
               ["train/ce", "train/mse_expect",
                "eval/loss", "eval/true_avg_mse_OVERALL", "eval/r2_OVERALL"] +
               [x for v in C.VAR_IDS for x in (f"eval/true_avg_mse_{v}", f"eval/r2_{v}")] +
               ["eval/ce", "eval/kl", "eval/argmax_acc_OVERALL"])

    if not args.no_wandb:
        import wandb
        wandb.init(entity=C.WANDB_ENTITY, project=C.WANDB_PROJECT, name=run_name, dir=out_dir,
                   config={**vars(args), "run_name": run_name, "total_steps": total_steps,
                           "precision": "fp32+tf32" if args.tf32 else "fp32"})
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({**vars(args), "run_name": run_name, "total_steps": total_steps}, f, indent=2)

    history, step, best = [], 0, float("inf")
    dim_acc, dim_n, g_acc, g_n, ce_acc = torch.zeros(len(C.VAR_IDS)), 0, 0.0, 0, 0.0
    print(f"training {total_steps:,} steps")
    for epoch in range(args.epochs):
        model.train()
        t0 = time.perf_counter()
        for b in tr_loader:
            ii, am = b["input_ids"].to(device), b["attention_mask"].to(device)
            out = model(ii, am)
            loss, ce, mse = head_loss(model, out, b, args.lam, device)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
            opt.step(); sched.step(); step += 1

            s = out[0].detach() * (b["n"].to(device) > 0).float()
            sq = (s - torch.nan_to_num(b["mean"].to(device))) ** 2 * (b["n"].to(device) > 0).float()
            dim_acc += sq.mean(0).cpu(); dim_n += 1; g_acc += gn; g_n += 1; ce_acc += float(ce)

            if step % args.log_steps == 0:
                avg = dim_acc / dim_n
                e = {"step": step, "epoch": epoch + 1, "train/loss": loss.item(),
                     "train/lr": sched.get_last_lr()[0], "train/grad_norm": g_acc / g_n,
                     "train/true_avg_mse_OVERALL": avg.mean().item(),
                     "train/ce": ce_acc / dim_n, "train/mse_expect": mse.item()}
                for i, v in enumerate(C.VAR_IDS):
                    e[f"train/true_avg_mse_{v}"] = avg[i].item()
                history.append(e); _dump(history, columns, out_dir, run_name, args.no_wandb, step)
                dim_acc, dim_n, g_acc, g_n, ce_acc = torch.zeros(len(C.VAR_IDS)), 0, 0.0, 0, 0.0

            if step % args.eval_steps == 0:
                ev = evaluate(model, va_loader, device, train_means, args.lam)
                e = {"step": step, "epoch": epoch + 1, "eval/loss": ev["loss"],
                     "eval/true_avg_mse_OVERALL": ev["mse_dim"].mean().item(),
                     "eval/r2_OVERALL": ev["r2_dim"].mean().item(),
                     "eval/ce": ev["ce"], "eval/kl": ev["kl"], "eval/argmax_acc_OVERALL": ev["acc"]}
                for i, v in enumerate(C.VAR_IDS):
                    e[f"eval/true_avg_mse_{v}"] = ev["mse_dim"][i].item()
                    e[f"eval/r2_{v}"] = ev["r2_dim"][i].item()
                history.append(e); _dump(history, columns, out_dir, run_name, args.no_wandb, step)
                print(f"  step {step:,} | val R2 {ev['r2_dim'].mean().item():.4f} | KL {ev['kl']:.4f} "
                      f"| argmax {ev['acc']:.4f}")
                if ev["mse_dim"].mean().item() < best:
                    best = ev["mse_dim"].mean().item()
                    torch.save(model.state_dict(), os.path.join(out_dir, "best_model.pt"))
                model.train()
        torch.save(model.state_dict(), os.path.join(out_dir, f"checkpoint_epoch_{epoch+1}.pt"))
        print(f"epoch {epoch+1} done in {(time.perf_counter()-t0)/60:.1f} min")

    # ── test outputs ──────────────────────────────────────────────────────
    bp = os.path.join(out_dir, "best_model.pt")
    if os.path.exists(bp):
        model.load_state_dict(torch.load(bp, map_location=device))
    model.eval()
    preds, means, dists, tdist = [], [], [], []
    with torch.no_grad():
        for b in te_loader:
            s, y, _ = model(b["input_ids"].to(device), b["attention_mask"].to(device))
            preds.append(s.cpu().numpy()); means.append(b["mean"].numpy())
            dists.append(y.cpu().numpy() if y is not None else np.zeros((len(s), len(C.VAR_IDS), 5)))
            tdist.append(b["p"].numpy())
    preds, means = np.concatenate(preds), np.concatenate(means)
    dists, tdist = np.concatenate(dists), np.concatenate(tdist)
    pd.DataFrame({**{f"{v}_true": means[:, i] for i, v in enumerate(C.VAR_IDS)},
                  **{f"{v}_pred": preds[:, i] for i, v in enumerate(C.VAR_IDS)}}).to_csv(
        os.path.join(out_dir, f"test_pred_consensus_{args.platform}_{args.split}.csv"), index=False, encoding="utf-8")
    np.savez(os.path.join(out_dir, f"test_dist_consensus_{args.platform}_{args.split}.npz"),
             pred_dist=dists.astype(np.float16), target_dist=tdist.astype(np.float16))
    print("saved test predictions + distributions")
    if not args.no_wandb:
        import wandb; wandb.finish()


def _dump(history, columns, out_dir, run_name, no_wandb, step):
    df = pd.DataFrame(history).reindex(columns=columns)
    df.to_csv(os.path.join(out_dir, f"thesis_cache_{run_name}.csv"), index=False, encoding="utf-8")
    if not no_wandb:
        import wandb
        wandb.log({k: v for k, v in history[-1].items() if k not in ("step", "epoch")}, step=step)


if __name__ == "__main__":
    main()
