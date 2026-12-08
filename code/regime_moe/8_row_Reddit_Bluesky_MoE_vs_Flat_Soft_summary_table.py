import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from sklearn.metrics import cohen_kappa_score
import common as C

RUN_ROOT = os.environ.get("RUN_ROOT", "/data/nfs/larry/runs_time/56_dims_reditts")
OUT_DIR = os.environ.get("OUT", "/home/larry/56_dims_reditts/plots_regime_moe")

RUNS = [
    ("Reddit",  "stratified", "Flat Soft (Regime C)", f"{RUN_ROOT}/reddit_stratified_consensus_soft_lam0.0_fp32"),
    ("Reddit",  "stratified", "MMoE (1-layer)",       f"{RUN_ROOT}/reddit_stratified_moe_mmoe_families_fp32"),
    ("Reddit",  "stratified", "CGC (1-layer)",        f"{RUN_ROOT}/reddit_stratified_moe_cgc_families_fp32"),
    ("Reddit",  "stratified", "PLE (2-layer)",        f"{RUN_ROOT}/reddit_stratified_moe_ple_families_fp32"),
    ("Bluesky", "author",     "Flat Soft (Regime C)", f"{RUN_ROOT}/bluesky_author_consensus_soft_lam0.0_fp32"),
    ("Bluesky", "author",     "MMoE (1-layer)",       f"{RUN_ROOT}/bluesky_author_moe_mmoe_families_fp32"),
    ("Bluesky", "author",     "CGC (1-layer)",        f"{RUN_ROOT}/bluesky_author_moe_cgc_families_fp32"),
    ("Bluesky", "author",     "PLE (2-layer)",        f"{RUN_ROOT}/bluesky_author_moe_ple_families_fp32"),
]

rows = []
for plat, split, label, folder in RUNS:
    pred_p = os.path.join(folder, f"test_pred_consensus_{plat.lower()}_{split}.csv")
    dist_p = os.path.join(folder, f"test_dist_consensus_{plat.lower()}_{split}.npz")
    if not os.path.exists(pred_p):
        print(f"Missing {pred_p}"); continue
    df = pd.read_csv(pred_p, encoding="utf-8")
    r2s, mses, maes, prs = [], [], [], []
    for v in C.VAR_IDS:
        y = df[f"{v}_true"].values.astype(float)
        yp = df[f"{v}_pred"].values.astype(float)
        m = ~np.isnan(y)
        ss_res = np.sum((y[m] - yp[m]) ** 2)
        ss_tot = np.sum((y[m] - y[m].mean()) ** 2)
        r2s.append(1 - ss_res / ss_tot if ss_tot > 0 else np.nan)
        mses.append(np.mean((y[m] - yp[m]) ** 2))
        maes.append(np.mean(np.abs(y[m] - yp[m])))
        prs.append(pearsonr(y[m], yp[m])[0] if np.std(yp[m]) > 1e-8 else 0.0)

    yt_raw = df[[f"{v}_true" for v in C.VAR_IDS]].values.ravel().astype(float)
    yp_raw = df[[f"{v}_pred" for v in C.VAR_IDS]].values.ravel().astype(float)
    valid = ~np.isnan(yt_raw) & ~np.isnan(yp_raw)
    yt_all = np.clip(np.round(yt_raw[valid] * 4).astype(int), 0, 4)
    yp_all = np.clip(np.round(yp_raw[valid] * 4).astype(int), 0, 4)
    qwk_rounded = float(cohen_kappa_score(yt_all, yp_all, weights="quadratic"))

    z = np.load(dist_p)
    pd_arr = z["pred_dist"].astype(float)
    td_arr = z["target_dist"].astype(float)
    eps = 1e-9
    kl_val = float(np.mean(np.sum(td_arr * (np.log(td_arr + eps) - np.log(pd_arr + eps)), axis=-1)))
    p_cls = pd_arr.argmax(axis=-1).ravel()
    t_cls = td_arr.argmax(axis=-1).ravel()
    acc_val = float(np.mean(p_cls == t_cls))
    qwk_mode = float(cohen_kappa_score(t_cls, p_cls, weights="quadratic"))

    rows.append({
        "Platform": plat, "Architecture": label,
        "Mean R²": round(float(np.nanmean(r2s)), 4),
        "MSE": round(float(np.nanmean(mses)), 4),
        "MAE": round(float(np.nanmean(maes)), 4),
        "Pearson": round(float(np.nanmean(prs)), 4),
        "KL": round(kl_val, 4),
        "Argmax Acc": round(acc_val, 4),
        "QWK_mode": round(qwk_mode, 4),
        "QWK_rounded": round(qwk_rounded, 4),
    })

res = pd.DataFrame(rows)
print("\n=== COMPLETE 8-ROW REGIME MoE vs FLAT SOFT SUMMARY ===\n")
print(res.to_string(index=False))

res.to_csv(os.path.join(OUT_DIR, "moe_summary_table_8rows.csv"), index=False, encoding="utf-8")
disp = res.copy()
for col in ["Mean R²", "MSE", "MAE", "Pearson", "KL", "Argmax Acc", "QWK_mode", "QWK_rounded"]:
    disp[col] = disp[col].map(lambda x: f"{x:.4f}")
with open(os.path.join(OUT_DIR, "moe_summary_table_8rows.tex"), "w", encoding="utf-8") as f:
    f.write(disp.to_latex(index=False))

fig, ax = plt.subplots(figsize=(13.5, 0.45 * len(disp) + 1.4))
ax.axis("off")
tbl = ax.table(cellText=disp.values, colLabels=disp.columns, cellLoc="center", loc="center")
tbl.auto_set_font_size(False); tbl.set_fontsize(8.5)
tbl.auto_set_column_width(col=list(range(len(disp.columns))))
tbl.scale(1.15, 1.45)
for (r, c), cell in tbl.get_celld().items():
    if r == 0:
        cell.set_facecolor("#2e86c1"); cell.get_text().set_color("white"); cell.get_text().set_weight("bold")
    elif "CGC" in str(disp.iloc[r - 1]["Architecture"]):
        cell.set_facecolor("#ebf5fb")
plt.title("Regime MoE (MMoE / CGC / PLE) vs Flat Soft Baseline — Both Platforms", fontsize=12, fontweight="bold", pad=10)
plt.savefig(os.path.join(OUT_DIR, "00_moe_summary_table_8rows.png"), dpi=180, bbox_inches="tight")
print("\nSaved 00_moe_summary_table_8rows.png, .csv, and .tex")
