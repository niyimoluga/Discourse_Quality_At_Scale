import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from sklearn.metrics import cohen_kappa_score

RUN_ROOT = os.environ.get("RUN_ROOT", "/data/nfs/larry/runs_time/56_dims_reditts")
OUT_DIR = os.environ.get("PLOTS_OUT", "/home/larry/56_dims_reditts/plots_regime_c")
os.makedirs(OUT_DIR, exist_ok=True)

VAR_IDS = [
    "D1a", "D1b", "D3+", "D3\u2212", "D4+", "D4\u2212", "D5+", "D5\u2212",
    "D6+", "D6\u2212", "D7+", "D7\u2212", "F7+", "F7\u2212", "D8", "D9", "D11",
    "A1", "A2", "A3+", "A3\u2212", "A4", "A5+", "A5\u2212", "A6", "A11",
    "A12", "A13", "F9", "E1+", "E1\u2212", "E2", "E3", "E4+", "E4\u2212", "E7",
    "I1+", "I1\u2212", "I3+", "I3\u2212", "I4", "I8", "I9", "F13",
    "P1", "P2", "P8", "P3", "P4", "P5+", "P5\u2212", "P6+", "P6\u2212", "P7", "P10", "P11",
]

RUNS = [
    ("Reddit",  "stratified", "Soft (Primary)",      "0.0", 42,   f"{RUN_ROOT}/reddit_stratified_consensus_soft_lam0.0_fp32"),
    ("Reddit",  "stratified", "Soft (Seed 2024)",    "0.0", 2024, f"{RUN_ROOT}/ms/reddit_stratified_consensus_soft_lam0.0_fp32_s2024"),
    ("Reddit",  "stratified", "Soft (λ=0.5)",        "0.5", 42,   f"{RUN_ROOT}/reddit_stratified_consensus_soft_lam0.5_fp32"),
    ("Reddit",  "stratified", "Soft (λ=1.0)",        "1.0", 42,   f"{RUN_ROOT}/reddit_stratified_consensus_soft_lam1.0_fp32"),
    ("Reddit",  "stratified", "Two-Part (Ablation)", "0.0", 42,   f"{RUN_ROOT}/reddit_stratified_consensus_twopart_lam0.0_fp32"),
    ("Reddit",  "stratified", "Two-Part (Seed 123)", "0.0", 123,  f"{RUN_ROOT}/seed123_diag/reddit_stratified_consensus_twopart_lam0.0_fp32"),
    ("Bluesky", "author",     "Soft (Primary)",      "0.0", 42,   f"{RUN_ROOT}/bluesky_author_consensus_soft_lam0.0_fp32"),
    ("Bluesky", "author",     "Two-Part (Ablation)", "0.0", 42,   f"{RUN_ROOT}/bluesky_author_consensus_twopart_lam0.0_fp32"),
]

rows = []

# 1. Lexical & Mean Baselines
for plat, split in [("Reddit", "stratified"), ("Bluesky", "author")]:
    bp = os.path.join(RUN_ROOT, f"baseline_consensus_{plat.lower()}_{split}.csv")
    if os.path.exists(bp):
        bdf = pd.read_csv(bp, encoding="utf-8")
        for _, r in bdf.iterrows():
            rows.append({
                "Platform": plat, "Model / Head": f"Baseline: {r['Model']}", "λ": "—", "Seed": "—",
                "Mean R²": round(float(r["Mean_R2"]), 4),
                "MSE": round(float(r["Mean_MSE"]), 4) if "Mean_MSE" in r else np.nan,
                "MAE": round(float(r["Mean_MAE"]), 4) if "Mean_MAE" in r else np.nan,
                "Pearson": round(float(r["Mean_Pearson"]), 4) if "Mean_Pearson" in r else np.nan,
                "KL": np.nan, "Argmax Acc": np.nan, "QWK_mode": np.nan, "QWK_rounded": np.nan,
            })

# 2. Neural Consensus Models
for plat, split, label, lam, seed, folder in RUNS:
    pred_p = os.path.join(folder, f"test_pred_consensus_{plat.lower()}_{split}.csv")
    dist_p = os.path.join(folder, f"test_dist_consensus_{plat.lower()}_{split}.npz")
    if not os.path.exists(pred_p):
        continue
    df = pd.read_csv(pred_p, encoding="utf-8")
    r2s, mses, maes, prs = [], [], [], []
    for v in VAR_IDS:
        y = df[f"{v}_true"].values.astype(float)
        yp = df[f"{v}_pred"].values.astype(float)
        m = ~np.isnan(y)
        ss_res = np.sum((y[m] - yp[m]) ** 2)
        ss_tot = np.sum((y[m] - y[m].mean()) ** 2)
        r2s.append(1 - ss_res / ss_tot if ss_tot > 0 else np.nan)
        mses.append(np.mean((y[m] - yp[m]) ** 2))
        maes.append(np.mean(np.abs(y[m] - yp[m])))
        prs.append(pearsonr(y[m], yp[m])[0] if np.std(yp[m]) > 1e-8 else 0.0)

    yt_raw = df[[f"{v}_true" for v in VAR_IDS]].values.ravel().astype(float)
    yp_raw = df[[f"{v}_pred" for v in VAR_IDS]].values.ravel().astype(float)
    valid = ~np.isnan(yt_raw) & ~np.isnan(yp_raw)
    yt_all = np.clip(np.round(yt_raw[valid] * 4).astype(int), 0, 4)
    yp_all = np.clip(np.round(yp_raw[valid] * 4).astype(int), 0, 4)
    qwk_rounded = float(cohen_kappa_score(yt_all, yp_all, weights="quadratic")) if len(np.unique(yp_all)) > 1 else np.nan

    kl_val, acc_val, qwk_mode = np.nan, np.nan, np.nan
    if os.path.exists(dist_p):
        z = np.load(dist_p)
        pd_arr = z["pred_dist"].astype(float)
        td_arr = z["target_dist"].astype(float)
        eps = 1e-9
        kl_val = float(np.mean(np.sum(td_arr * (np.log(td_arr + eps) - np.log(pd_arr + eps)), axis=-1)))
        p_cls = pd_arr.argmax(axis=-1).ravel()
        t_cls = td_arr.argmax(axis=-1).ravel()
        acc_val = float(np.mean(p_cls == t_cls))
        qwk_mode = float(cohen_kappa_score(t_cls, p_cls, weights="quadratic")) if len(np.unique(p_cls)) > 1 else np.nan

    rows.append({
        "Platform": plat, "Model / Head": label, "λ": lam, "Seed": str(seed),
        "Mean R²": round(float(np.nanmean(r2s)), 4),
        "MSE": round(float(np.nanmean(mses)), 4),
        "MAE": round(float(np.nanmean(maes)), 4),
        "Pearson": round(float(np.nanmean(prs)), 4),
        "KL": round(kl_val, 4) if np.isfinite(kl_val) else np.nan,
        "Argmax Acc": round(acc_val, 4) if np.isfinite(acc_val) else np.nan,
        "QWK_mode": round(qwk_mode, 4) if np.isfinite(qwk_mode) else np.nan,
        "QWK_rounded": round(qwk_rounded, 4) if np.isfinite(qwk_rounded) else np.nan,
    })

res = pd.DataFrame(rows)
print("\n=== REGIME C COMPLETE RESULTS SUMMARY ===\n")
print(res.to_string(index=False))

csv_out = os.path.join(OUT_DIR, "regime_c_summary_table.csv")
tex_out = os.path.join(OUT_DIR, "regime_c_summary_table.tex")
png_out = os.path.join(OUT_DIR, "00_summary_table.png")

res.to_csv(csv_out, index=False, encoding="utf-8")
disp = res.copy()
for col in ["Mean R²", "MSE", "MAE", "Pearson", "KL", "Argmax Acc", "QWK_mode", "QWK_rounded"]:
    disp[col] = disp[col].map(lambda x: f"{x:.4f}" if pd.notna(x) else "—")
disp = disp.astype(object).fillna("—")
with open(tex_out, "w", encoding="utf-8") as f:
    f.write(disp.to_latex(index=False))

fig, ax = plt.subplots(figsize=(14.5, 0.45 * len(disp) + 1.4))
ax.axis("off")
tbl = ax.table(cellText=disp.values, colLabels=disp.columns, cellLoc="center", loc="center")
tbl.auto_set_font_size(False)
tbl.set_fontsize(8.5)
tbl.auto_set_column_width(col=list(range(len(disp.columns))))
tbl.scale(1.15, 1.45)
for (r, c), cell in tbl.get_celld().items():
    if r == 0:
        cell.set_facecolor("#2e86c1")
        cell.get_text().set_color("white")
        cell.get_text().set_weight("bold")
    elif "Soft (Primary)" in str(disp.iloc[r - 1]["Model / Head"]):
        cell.set_facecolor("#ebf5fb")
plt.title("Regime C — Complete Consensus Results Summary", fontsize=12, fontweight="bold", pad=10)
plt.savefig(png_out, dpi=180, bbox_inches="tight")
print(f"\nSaved:\n  - {csv_out}\n  - {tex_out}\n  - {png_out}")