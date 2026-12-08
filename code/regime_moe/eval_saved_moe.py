import os, json, torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from datasets import load_from_disk
import common as C
from train_moe import MoEModel, TargetDS, make_collate, predict

RUN_ROOT = os.environ.get("RUN_ROOT", "/data/nfs/larry/runs_time/56_dims_reditts")
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

ds = load_from_disk(os.path.join(RUN_ROOT, "tokenized_cache/bluesky_author"))
tz = np.load(os.path.join(RUN_ROOT, "consensus_targets_bluesky_author.npz"), allow_pickle=False)
tmap = {cid: i for i, cid in enumerate(tz["comment_id"])}
idx = np.array([tmap[c] for c in ds["comment_id"]], dtype=np.int64)
tst = np.where(np.array(ds["split"]) == "test")[0]

tok = AutoTokenizer.from_pretrained(C.MODEL)
te_ds = TargetDS([ds["input_ids"][i] for i in tst], [ds["attention_mask"][i] for i in tst],
                 tz["p"][idx][tst].astype(np.float32), tz["mean"][idx][tst].astype(np.float32),
                 tz["n_models"][idx][tst].astype(np.float32))
te_loader = DataLoader(te_ds, batch_size=32, shuffle=False, collate_fn=make_collate(tok.pad_token_id), num_workers=4)

for head in ["ple", "mmoe", "cgc"]:
    out_dir = os.path.join(RUN_ROOT, f"bluesky_author_moe_{head}_families_fp32")
    bp = os.path.join(out_dir, "best_model.pt")
    if not os.path.exists(bp):
        print(f"Missing {bp}"); continue
    cfg = json.load(open(os.path.join(out_dir, "config.json")))
    tasks = C.resolve_tasks("families")
    model = MoEModel(head, tasks, cfg["hidden"], cfg["n_shared"], cfg["n_task"], cfg["n_experts"], cfg["n_layers"]).to(device).to(torch.float32)
    model.load_state_dict(torch.load(bp, map_location=device))
    preds, means, dists, tdist, gate_util = predict(model, te_loader, device)
    pd.DataFrame({**{f"{v}_true": means[:, i] for i, v in enumerate(C.VAR_IDS)},
                  **{f"{v}_pred": preds[:, i] for i, v in enumerate(C.VAR_IDS)}}).to_csv(
        os.path.join(out_dir, "test_pred_consensus_bluesky_author.csv"), index=False, encoding="utf-8")
    np.savez(os.path.join(out_dir, "test_dist_consensus_bluesky_author.npz"),
             pred_dist=dists.astype(np.float16), target_dist=tdist.astype(np.float16))
    rows = [{"gate": g, "expert": i, "mean_weight": float(w)} for g, ws in gate_util.items() for i, w in enumerate(ws)]
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "gate_utilization.csv"), index=False)
    print(f"Evaluated & saved {head} cleanly!")