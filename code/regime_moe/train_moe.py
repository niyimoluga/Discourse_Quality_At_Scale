#!/usr/bin/env python3
"""
train_moe.py — MMoE / CGC / PLE heads on the consensus soft-distribution target.

Tasks    : codebook families (5) by default (--tasks families), or --tasks custom --task_map j.json
Target   : soft 5-bin distribution per variable over [0,.25,.5,.75,1]   (as Regime C)
Loss     : soft CE + balance_weight * load-balancing loss (+ lam * MSE on the expectation)
Artifacts: identical to train_consensus.py + gate_utilization.csv
           (run dir {platform}_{split}_moe_{head}_{tasks}_fp32[ _s{seed} ])

Examples
--------
CUDA_VISIBLE_DEVICES=0 python train_moe.py --platform bluesky --split author     --head ple  --tasks families
CUDA_VISIBLE_DEVICES=0 python train_moe.py --platform reddit  --split stratified --head ple  --tasks families
CUDA_VISIBLE_DEVICES=0 python train_moe.py --platform bluesky --split author     --head mmoe --tasks families
CUDA_VISIBLE_DEVICES=0 python train_moe.py --platform bluesky --split author     --head cgc  --tasks families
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


# ── building blocks ──────────────────────────────────────────────────────────
class Expert(nn.Module):
    def __init__(self, d_in, d_h):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_h), nn.GELU(), nn.Dropout(0.1))
    def forward(self, x):
        return self.net(x)


class Gate(nn.Module):
    def __init__(self, q_dim, n_exp):
        super().__init__()
        self.gate = nn.Linear(q_dim, n_exp)
    def weights(self, q):
        return torch.softmax(self.gate(q), dim=-1)


class ExtractionLayer(nn.Module):
    """CGC / PLE layer: shared + task-specific experts, task gates + shared gate."""
    def __init__(self, in_dim, hidden, n_tasks, n_shared, n_task):
        super().__init__()
        self.n_tasks, self.n_shared, self.n_task = n_tasks, n_shared, n_task
        self.shared_experts = nn.ModuleList([Expert(in_dim, hidden) for _ in range(n_shared)])
        self.task_experts = nn.ModuleList([
            nn.ModuleList([Expert(in_dim, hidden) for _ in range(n_task)]) for _ in range(n_tasks)])
        self.task_gates = nn.ModuleList([Gate(in_dim, n_task + n_shared) for _ in range(n_tasks)])
        self.shared_gate = Gate(in_dim, n_tasks * n_task + n_shared)

    def forward(self, x_raw, task_q, shared_q):
        s = torch.stack([e(x_raw) for e in self.shared_experts], dim=1)          # (B,ns,H)
        t = [torch.stack([e(x_raw) for e in self.task_experts[k]], dim=1)        # (B,nt,H)
             for k in range(self.n_tasks)]
        new_t, gates = [], {}
        for k in range(self.n_tasks):
            avail = torch.cat([t[k], s], dim=1)
            w = self.task_gates[k].weights(task_q[k])
            new_t.append(torch.bmm(w.unsqueeze(1), avail).squeeze(1))
            gates[f"task_{k}"] = w
        all_exp = torch.cat(t + [s], dim=1)
        ws = self.shared_gate.weights(shared_q)
        new_s = torch.bmm(ws.unsqueeze(1), all_exp).squeeze(1)
        gates["shared"] = ws
        return new_t, new_s, gates


class MMoEHead(nn.Module):
    def __init__(self, tasks, d_in=1024, hidden=256, n_experts=8):
        super().__init__()
        self.experts = nn.ModuleList([Expert(d_in, hidden) for _ in range(n_experts)])
        self.gates = nn.ModuleList([Gate(d_in, n_experts) for _ in tasks])
        self.towers = nn.ModuleList([self._tower(hidden, len(idx) * C.N_BINS) for idx in tasks.values()])

    @staticmethod
    def _tower(hidden, out):
        return nn.Sequential(nn.Linear(hidden, 128), nn.GELU(), nn.Linear(128, out))

    def forward(self, x):
        e = torch.stack([ex(x) for ex in self.experts], dim=1)
        reps, gates = [], {}
        for k, g in enumerate(self.gates):
            w = g.weights(x)
            reps.append(torch.bmm(w.unsqueeze(1), e).squeeze(1))
            gates[f"task_{k}"] = w
        return reps, gates


class CGCPLEHead(nn.Module):
    def __init__(self, tasks, d_in=1024, hidden=256, n_shared=4, n_task=4, n_layers=2):
        super().__init__()
        self.n_tasks = len(tasks)
        self.layers = nn.ModuleList([
            ExtractionLayer(d_in if j == 0 else hidden, hidden, self.n_tasks, n_shared, n_task)
            for j in range(max(1, n_layers))])
        self.towers = nn.ModuleList([nn.Sequential(
            nn.Linear(hidden, 128), nn.GELU(), nn.Linear(128, len(idx) * C.N_BINS))
            for idx in tasks.values()])

    def forward(self, x):
        task_q = [x] * self.n_tasks
        shared_q, x_raw, all_gates = x, x, {}
        for j, layer in enumerate(self.layers):
            task_q, shared_q, gates = layer(x_raw, task_q, shared_q)
            for k, v in gates.items():
                all_gates[f"L{j}_{k}"] = v
            x_raw = shared_q
        return task_q, all_gates


class MoEModel(nn.Module):
    def __init__(self, kind, tasks, hidden=256, n_shared=4, n_task=4, n_experts=8, n_layers=2):
        super().__init__()
        try:
            self.encoder = AutoModel.from_pretrained(C.MODEL, dtype=torch.float32)
        except TypeError:
            self.encoder = AutoModel.from_pretrained(C.MODEL, torch_dtype=torch.float32)
        self.task_idx = list(tasks.values())
        if kind == "mmoe":
            self.head = MMoEHead(tasks, 1024, hidden, n_experts)
        else:  # cgc / ple
            self.head = CGCPLEHead(tasks, 1024, hidden, n_shared, n_task, n_layers)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        x = out.last_hidden_state[:, 0, :]
        reps, gates = self.head(x)
        logits = torch.zeros(x.size(0), len(C.VAR_IDS), C.N_BINS, device=x.device)
        for k, tower in enumerate(self.head.towers):
            z = tower(reps[k]).view(x.size(0), len(self.task_idx[k]), C.N_BINS)
            logits[:, self.task_idx[k], :] = z
        return logits, gates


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
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"], dtype=torch.long)
            mask[i, :n] = 1
        return {"input_ids": ids, "attention_mask": mask,
                "p": torch.tensor(np.stack([b["p"] for b in batch]), dtype=torch.float32),
                "mean": torch.tensor(np.stack([b["mean"] for b in batch]), dtype=torch.float32),
                "n": torch.tensor(np.stack([b["n"] for b in batch]), dtype=torch.float32)}
    return collate


def moe_loss(logits, batch, gates, balance_weight, lam, device):
    p = batch["p"].to(device); n = batch["n"].to(device); mean = batch["mean"].to(device)
    mask = (n > 0).float()
    logp = F.log_softmax(logits, dim=-1)
    ce = (-(p * logp).sum(-1) * mask).sum() / mask.sum().clamp(min=1)
    bal = logits.new_zeros(())
    for w in gates.values():
        bal = bal + w.size(1) * (w.mean(0) ** 2).sum()
    bal = bal / max(len(gates), 1)
    s = (torch.softmax(logits, -1) * GRID.to(device)).sum(-1) * mask
    mse = ((s - torch.nan_to_num(mean)) ** 2 * mask).sum() / mask.sum().clamp(min=1)
    return ce + balance_weight * bal + lam * mse, ce.detach(), bal.detach(), mse.detach()


@torch.no_grad()
def evaluate(model, loader, device, train_means, balance_weight, lam):
    model.eval()
    nv = len(C.VAR_IDS)
    ss, ss_tot, cnt = torch.zeros(nv), torch.zeros(nv), torch.zeros(nv)
    ces, kls, accs, bals, ents = [], [], [], [], []
    for b in loader:
        ii, am = b["input_ids"].to(device), b["attention_mask"].to(device)
        logits, gates = model(ii, am)
        _, ce, bal, _ = moe_loss(logits, b, gates, balance_weight, lam, device)
        ces.append(float(ce)); bals.append(float(bal))
        p = b["p"].to(device); mean = b["mean"].to(device); n = b["n"].to(device)
        mask = (n > 0).float()
        s = (torch.softmax(logits, -1) * GRID.to(device)).sum(-1) * mask
        sq = (s - torch.nan_to_num(mean)) ** 2 * mask
        ss += sq.sum(0).cpu()
        ss_tot += ((torch.nan_to_num(mean) - train_means.to(device)) ** 2 * mask).sum(0).cpu()
        cnt += mask.sum(0).cpu()
        logp = F.log_softmax(logits, dim=-1)
        kls.append(float((p * (torch.log(p.clamp(min=1e-9)) - logp)).sum(-1).mul(mask).sum()))
        accs.append(float(((logits.argmax(-1) == p.argmax(-1)).float() * mask).sum()))
        for w in gates.values():
            ents.append(float((-(w * torch.log(w.clamp(min=1e-9))).sum(-1)).mean()))
    ntot = max(cnt.sum().item(), 1)
    return {"mse_dim": ss / cnt.clamp(min=1), "r2_dim": 1 - ss / ss_tot.clamp(min=1e-9),
            "ce": float(np.mean(ces)), "bal": float(np.mean(bals)),
            "kl": sum(kls) / ntot, "acc": sum(accs) / ntot,
            "gate_entropy": float(np.mean(ents))}


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, labels, dists, tdist = [], [], [], []
    gate_sum = {}
    nb = 0
    for b in loader:
        logits, gates = model(b["input_ids"].to(device), b["attention_mask"].to(device))
        preds.append((torch.softmax(logits, -1) * GRID.to(device)).sum(-1).cpu().numpy())
        dists.append(torch.softmax(logits, -1).cpu().numpy())
        labels.append(b["mean"].numpy()); tdist.append(b["p"].numpy())
        for k, w in gates.items():
            gate_sum.setdefault(k, np.zeros(w.size(1)))
            gate_sum[k] += w.mean(0).cpu().numpy()
        nb += 1
    for k in gate_sum:
        gate_sum[k] /= max(nb, 1)
    return (np.concatenate(preds), np.concatenate(labels),
            np.concatenate(dists), np.concatenate(tdist), gate_sum)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", choices=["bluesky", "reddit"], required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--head", choices=["mmoe", "cgc", "ple"], required=True)
    ap.add_argument("--tasks", choices=["families", "custom"], default="families")
    ap.add_argument("--task_map", default=None)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--n_experts", type=int, default=8)          # mmoe
    ap.add_argument("--n_shared", type=int, default=4)           # cgc/ple
    ap.add_argument("--n_task", type=int, default=4)             # cgc/ple
    ap.add_argument("--n_layers", type=int, default=2)           # cgc=1, ple>=2
    ap.add_argument("--balance_weight", type=float, default=0.01)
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

    if args.head == "cgc":
        args.n_layers = 1
    if args.head == "mmoe":
        args.n_layers = 1   # mmoe is single-layer

    C.seed_everything(args.seed)
    C.set_tf32(args.tf32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tasks = C.resolve_tasks(args.tasks, args.task_map)
    print("tasks:", {k: len(v) for k, v in tasks.items()})

    cache_dir = args.cache_dir or os.path.join(C.CACHE_ROOT, f"{args.platform}_{args.split}")
    targets = args.targets or os.path.join(C.RUN_ROOT, f"consensus_targets_{args.platform}_{args.split}.npz")
    suffix = "" if args.seed == 42 else f"_s{args.seed}"
    run_name = f"{args.platform}_{args.split}_moe_{args.head}_{args.tasks}_fp32{suffix}"
    out_dir = os.path.join(args.out_root, run_name)
    os.makedirs(out_dir, exist_ok=True)
    print(f"run: {run_name}\ncache: {cache_dir}\ntargets: {targets}\nout: {out_dir}\ntf32={args.tf32}")

    from datasets import load_from_disk
    ds = load_from_disk(cache_dir)
    tz = np.load(targets, allow_pickle=False)
    tmap = {cid: i for i, cid in enumerate(tz["comment_id"])}
    idx = np.array([tmap[c] for c in ds["comment_id"]], dtype=np.int64)
    p_all = tz["p"][idx].astype(np.float32)
    mean_all = tz["mean"][idx].astype(np.float32)
    n_all = tz["n_models"][idx].astype(np.float32)
    splits = np.array(ds["split"])
    if args.limit:
        p_all, mean_all, n_all, splits = p_all[:args.limit], mean_all[:args.limit], n_all[:args.limit], splits[:args.limit]
    ids_all, masks_all = ds["input_ids"], ds["attention_mask"]

    trn = np.where(splits == "train")[0]; val = np.where(splits == "val")[0]; tst = np.where(splits == "test")[0]
    print(f"split -> train {len(trn):,} | val {len(val):,} | test {len(tst):,}")
    train_means = torch.tensor(np.nanmean(mean_all[trn], axis=0), dtype=torch.float32)

    tok = AutoTokenizer.from_pretrained(C.MODEL)
    collate = make_collate(tok.pad_token_id)

    def subset(ix):
        return TargetDS([ids_all[i] for i in ix], [masks_all[i] for i in ix], p_all[ix], mean_all[ix], n_all[ix])
    pin = device.type == "cuda"
    tr_loader = DataLoader(subset(trn), batch_size=args.batch_size, shuffle=True, collate_fn=collate,
                           num_workers=args.num_workers, pin_memory=pin, drop_last=True)
    va_loader = DataLoader(subset(val), batch_size=args.batch_size, shuffle=False, collate_fn=collate,
                           num_workers=args.num_workers, pin_memory=pin)
    te_loader = DataLoader(subset(tst), batch_size=args.batch_size, shuffle=False, collate_fn=collate,
                           num_workers=args.num_workers, pin_memory=pin)

    model = MoEModel(args.head, tasks, args.hidden, args.n_shared, args.n_task, args.n_experts, args.n_layers).to(device).to(torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    total_steps = len(tr_loader) * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

    columns = (["step", "epoch", "train/loss", "train/lr", "train/grad_norm",
                "train/true_avg_mse_OVERALL"] +
               [f"train/true_avg_mse_{v}" for v in C.VAR_IDS] +
               ["train/ce", "train/mse_expect", "train/balance",
                "eval/loss", "eval/true_avg_mse_OVERALL", "eval/r2_OVERALL"] +
               [x for v in C.VAR_IDS for x in (f"eval/true_avg_mse_{v}", f"eval/r2_{v}")] +
               ["eval/ce", "eval/kl", "eval/argmax_acc_OVERALL", "eval/balance", "eval/gate_entropy"])

    if not args.no_wandb:
        import wandb
        wandb.init(entity=C.WANDB_ENTITY, project=C.WANDB_PROJECT, name=run_name, dir=out_dir,
                   config={**vars(args), "run_name": run_name, "total_steps": total_steps,
                           "tasks": {k: len(v) for k, v in tasks.items()},
                           "precision": "fp32+tf32" if args.tf32 else "fp32"})
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({**vars(args), "run_name": run_name, "total_steps": total_steps,
                   "tasks": {k: len(v) for k, v in tasks.items()}}, f, indent=2)

    history, step, best = [], 0, float("inf")
    dim_acc, dim_n, g_acc, g_n, ce_acc = torch.zeros(len(C.VAR_IDS)), 0, 0.0, 0, 0.0
    print(f"training {total_steps:,} steps")
    for epoch in range(args.epochs):
        model.train()
        t0 = time.perf_counter()
        for b in tr_loader:
            ii, am = b["input_ids"].to(device), b["attention_mask"].to(device)
            logits, gates = model(ii, am)
            loss, ce, bal, mse = moe_loss(logits, b, gates, args.balance_weight, args.lam, device)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
            opt.step(); sched.step(); step += 1

            mask = (b["n"].to(device) > 0).float()
            s = (torch.softmax(logits, -1).detach() * GRID.to(device)).sum(-1) * mask
            sq = (s - torch.nan_to_num(b["mean"].to(device))) ** 2 * mask
            dim_acc += sq.mean(0).cpu(); dim_n += 1; g_acc += gn; g_n += 1; ce_acc += float(ce)

            if step % args.log_steps == 0:
                avg = dim_acc / dim_n
                e = {"step": step, "epoch": epoch + 1, "train/loss": loss.item(),
                     "train/lr": sched.get_last_lr()[0], "train/grad_norm": g_acc / g_n,
                     "train/true_avg_mse_OVERALL": avg.mean().item(),
                     "train/ce": ce_acc / dim_n, "train/mse_expect": float(mse), "train/balance": float(bal)}
                for i, v in enumerate(C.VAR_IDS):
                    e[f"train/true_avg_mse_{v}"] = avg[i].item()
                history.append(e); _dump(history, columns, out_dir, run_name, args.no_wandb, step)
                dim_acc, dim_n, g_acc, g_n, ce_acc = torch.zeros(len(C.VAR_IDS)), 0, 0.0, 0, 0.0

            if step % args.eval_steps == 0:
                ev = evaluate(model, va_loader, device, train_means, args.balance_weight, args.lam)
                e = {"step": step, "epoch": epoch + 1, "eval/loss": ev["ce"] + args.balance_weight * ev["bal"],
                     "eval/true_avg_mse_OVERALL": ev["mse_dim"].mean().item(),
                     "eval/r2_OVERALL": ev["r2_dim"].mean().item(),
                     "eval/ce": ev["ce"], "eval/kl": ev["kl"], "eval/argmax_acc_OVERALL": ev["acc"],
                     "eval/balance": ev["bal"], "eval/gate_entropy": ev["gate_entropy"]}
                for i, v in enumerate(C.VAR_IDS):
                    e[f"eval/true_avg_mse_{v}"] = ev["mse_dim"][i].item()
                    e[f"eval/r2_{v}"] = ev["r2_dim"][i].item()
                history.append(e); _dump(history, columns, out_dir, run_name, args.no_wandb, step)
                print(f"  step {step:,} | val R2 {e['eval/r2_OVERALL']:.4f} | KL {ev['kl']:.4f} "
                      f"| gateH {ev['gate_entropy']:.3f} | bal {ev['bal']:.3f}")
                if ev["mse_dim"].mean().item() < best:
                    best = ev["mse_dim"].mean().item()
                    torch.save(model.state_dict(), os.path.join(out_dir, "best_model.pt"))
                model.train()
        torch.save(model.state_dict(), os.path.join(out_dir, f"checkpoint_epoch_{epoch+1}.pt"))
        print(f"epoch {epoch+1} done in {(time.perf_counter()-t0)/60:.1f} min")

    # ── test outputs (filenames match Regime C so plotting/aggregation works) ──
    bp = os.path.join(out_dir, "best_model.pt")
    if os.path.exists(bp):
        model.load_state_dict(torch.load(bp, map_location=device))
    preds, means, dists, tdist, gate_util = predict(model, te_loader, device)
    pd.DataFrame({**{f"{v}_true": means[:, i] for i, v in enumerate(C.VAR_IDS)},
                  **{f"{v}_pred": preds[:, i] for i, v in enumerate(C.VAR_IDS)}}).to_csv(
        os.path.join(out_dir, f"test_pred_consensus_{args.platform}_{args.split}.csv"), index=False, encoding="utf-8")
    np.savez(os.path.join(out_dir, f"test_dist_consensus_{args.platform}_{args.split}.npz"),
             pred_dist=dists.astype(np.float16), target_dist=tdist.astype(np.float16))
    rows = [{"gate": g, "expert": i, "mean_weight": float(w)} for g, ws in gate_util.items() for i, w in enumerate(ws)]
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "gate_utilization.csv"), index=False)
    print("saved test predictions + distributions + gate_utilization.csv")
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
