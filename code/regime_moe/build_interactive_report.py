import os, base64, json
import numpy as np
import pandas as pd
import common as C

RUN_ROOT = "/data/nfs/larry/runs_time/56_dims_reditts"
PLOT_MOE = os.path.join(RUN_ROOT, "plots_regime_moe")
PLOT_C   = os.path.join(RUN_ROOT, "plots_regime_c")
OUT_HTML = os.path.join(PLOT_MOE, "discourse_quality_interactive_report.html")

def img_to_b64(path):
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode("utf-8")

# 1. Load Regime C summary table (includes Baseline: Mean, BoW, TFIDF + Soft lam sweep + Two-Part)
df_c = pd.read_csv(os.path.join(PLOT_C, "regime_c_summary_table.csv"), encoding="utf-8")
c_rows = []
for _, r in df_c.iterrows():
    m_name = str(r["Model / Head"])
    # Skip Soft (Primary) since it's already in moe_summary_table_final.csv with full metrics
    if m_name == "Soft (Primary)":
        continue
    is_base = m_name.startswith("Baseline:")
    seed_str = "det" if is_base else f"s{r['Seed']}"
    c_rows.append({
        "Platform": r["Platform"],
        "Architecture": m_name if is_base else f"Regime C: {m_name}",
        "Seed": seed_str,
        "Mean R²": None if pd.isna(r["Mean R²"]) else round(float(r["Mean R²"]), 4),
        "MSE": None if pd.isna(r["MSE"]) else round(float(r["MSE"]), 4),
        "MAE": None if pd.isna(r["MAE"]) else round(float(r["MAE"]), 4),
        "Pearson": None if pd.isna(r["Pearson"]) else round(float(r["Pearson"]), 4),
        "KL": None if pd.isna(r["KL"]) else round(float(r["KL"]), 4),
        "Argmax Acc": None if pd.isna(r["Argmax Acc"]) else round(float(r["Argmax Acc"]), 4),
        "QWK_mode": None,
        "QWK_rounded": None if pd.isna(r["QWK"]) else round(float(r["QWK"]), 4),
    })

# 2. Load 17-run Regime MoE + Flat Soft summary table
df_17 = pd.read_csv(os.path.join(PLOT_MOE, "moe_summary_table_final.csv"), encoding="utf-8")
all_runs = c_rows + df_17.where(pd.notnull(df_17), None).to_dict(orient="records")

# 3. Compute per-variable (all 56 dimensions) R² for key models on both platforms
FAM_MAP = {v: fam for fam, vlist in C.resolve_tasks("families").items() for v in vlist}

KEY_MODELS = {
    "Bluesky — CGC Winner (s42, 0.6761)":        f"{RUN_ROOT}/bluesky_author_moe_cgc_families_fp32/test_pred_consensus_bluesky_author.csv",
    "Bluesky — MMoE (s42, 0.6716)":              f"{RUN_ROOT}/bluesky_author_moe_mmoe_families_fp32/test_pred_consensus_bluesky_author.csv",
    "Bluesky — Flat Soft (s42, 0.6591)":         f"{RUN_ROOT}/bluesky_author_consensus_soft_lam0.0_fp32/test_pred_consensus_bluesky_author.csv",
    "Bluesky — Two-Part (s42, 0.6356)":          f"{RUN_ROOT}/bluesky_author_consensus_twopart_lam0.0_fp32/test_pred_consensus_bluesky_author.csv",
    "Reddit — CGC Converged (s2024, 0.6405)":    f"{RUN_ROOT}/seed2024_diag/reddit_stratified_moe_cgc_families_fp32_s2024/test_pred_consensus_reddit_stratified.csv",
    "Reddit — MMoE Converged (s42, 0.6345)":     f"{RUN_ROOT}/reddit_stratified_moe_mmoe_families_fp32/test_pred_consensus_reddit_stratified.csv",
    "Reddit — Flat Soft (s2024, 0.6208)":        f"{RUN_ROOT}/ms/reddit_stratified_consensus_soft_lam0.0_fp32_s2024/test_pred_consensus_reddit_stratified.csv",
    "Reddit — Two-Part Converged (s123, 0.5733)":f"{RUN_ROOT}/seed123_diag/reddit_stratified_consensus_twopart_lam0.0_fp32/test_pred_consensus_reddit_stratified.csv",
}

per_var_data = {}
for label, csv_p in KEY_MODELS.items():
    if os.path.exists(csv_p):
        dfv = pd.read_csv(csv_p, encoding="utf-8")
        items = []
        for v in C.VAR_IDS:
            y = dfv[f"{v}_true"].values.astype(float)
            yp = dfv[f"{v}_pred"].values.astype(float)
            m = ~np.isnan(y)
            ss_res = np.sum((y[m] - yp[m]) ** 2)
            ss_tot = np.sum((y[m] - y[m].mean()) ** 2)
            r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
            items.append({"var": v, "family": FAM_MAP.get(v, "Other"), "r2": round(r2, 4)})
        per_var_data[label] = items

# 4. Load Gate Utilization matrices
gate_files = {
    "Bluesky CGC (s42 — Winner 0.6761)": f"{RUN_ROOT}/bluesky_author_moe_cgc_families_fp32/gate_utilization.csv",
    "Bluesky MMoE (s42 — 0.6716)": f"{RUN_ROOT}/bluesky_author_moe_mmoe_families_fp32/gate_utilization.csv",
    "Reddit CGC (s2024 — Converged 0.6405)": f"{RUN_ROOT}/seed2024_diag/reddit_stratified_moe_cgc_families_fp32_s2024/gate_utilization.csv",
    "Reddit CGC (s42 — Shared Collapse 0.2376)": f"{RUN_ROOT}/reddit_stratified_moe_cgc_families_fp32/gate_utilization.csv",
    "Reddit MMoE (s42 — Converged 0.6345)": f"{RUN_ROOT}/reddit_stratified_moe_mmoe_families_fp32/gate_utilization.csv",
    "Reddit MMoE (s2024 — Backbone Collapse -0.0035)": f"{RUN_ROOT}/seed2024_diag/reddit_stratified_moe_mmoe_families_fp32_s2024/gate_utilization.csv",
}
gates_json = {}
for label, p in gate_files.items():
    if os.path.exists(p):
        piv = pd.read_csv(p).pivot(index="gate", columns="expert", values="mean_weight").fillna(0.0)
        gates_json[label] = {
            "gates": list(piv.index),
            "experts": [str(c) for c in piv.columns],
            "z": np.round(piv.values, 4).tolist(),
        }

template = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Discourse Quality at Scale — Interactive Thesis Dashboard</title>
<style>
  * { box-sizing: border-box; }
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f3f5f9; color: #1f2937; }
  header { background: linear-gradient(135deg, #172554, #1d4ed8); color: white; padding: 28px 40px; }
  header h1 { margin: 0 0 6px 0; font-size: 25px; }
  header p { margin: 0; opacity: 0.9; font-size: 14px; }
  .container { max-width: 1320px; margin: 24px auto; padding: 0 24px; }
  .grid-4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 16px; margin-bottom: 22px; }
  .kpi { background: white; border-left: 5px solid #2563eb; border-radius: 8px; padding: 16px 18px; box-shadow: 0 2px 6px rgba(0,0,0,0.05); }
  .kpi .lbl { font-size: 11.5px; color: #6b7280; text-transform: uppercase; letter-spacing: 0.5px; }
  .kpi .val { font-size: 24px; font-weight: 700; color: #1e3a8a; margin: 4px 0; }
  .kpi .sub { font-size: 12.5px; color: #374151; }
  .card { background: white; border-radius: 10px; padding: 22px 26px; margin-bottom: 22px; box-shadow: 0 2px 8px rgba(0,0,0,0.06); }
  h2 { margin-top: 0; font-size: 18.5px; color: #1e3a8a; border-bottom: 2px solid #e5e7eb; padding-bottom: 8px; }
  .controls { display: flex; gap: 14px; flex-wrap: wrap; margin-bottom: 16px; align-items: center; }
  select, input[type="text"] { padding: 7px 12px; border: 1px solid #d1d5db; border-radius: 6px; font-size: 13.5px; background: #fff; }
  .bar-row { display: flex; align-items: center; margin-bottom: 7px; font-size: 13px; }
  .bar-label { width: 290px; flex-shrink: 0; font-weight: 500; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .bar-track { flex: 1; background: #e5e7eb; height: 22px; border-radius: 4px; overflow: hidden; }
  .bar-fill { height: 100%; transition: width 0.25s ease; display: flex; align-items: center; padding-left: 8px; color: white; font-size: 11.5px; font-weight: 600; }
  .bar-val { width: 68px; text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; margin-left: 10px; }
  .fam-pill { display: inline-block; padding: 2px 7px; border-radius: 10px; font-size: 11px; font-weight: 600; margin-right: 6px; color: white; }
  table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
  th { background: #1e3a8a; color: white; text-align: left; padding: 10px; }
  td { padding: 8px 10px; border-bottom: 1px solid #e5e7eb; }
  tr:hover { background: #eff6ff; }
  .collapsed { background: #fef2f2 !important; color: #991b1b; }
  .winner { background: #ecfdf5 !important; font-weight: 600; }
  .base-row { background: #f8fafc; color: #334155; }
  .hm-table th, .hm-table td { text-align: center; padding: 10px 8px; font-weight: 600; border: 1px solid #fff; }
  .two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
  img { max-width: 100%; border-radius: 6px; border: 1px solid #e5e7eb; }
  @media (max-width: 900px) { .two-col { grid-template-columns: 1fr; } .bar-label { width: 180px; } }
</style>
</head>
<body>
<header>
  <h1>Discourse Quality at Scale — Interactive Experimental Dashboard</h1>
  <p>Unified Single-Classifier Framework (DeBERTa-v3-large) · 56 Discourse Dimensions · 5-Bin Soft Distribution Targets · Baselines (Mean/BoW/TF-IDF) vs. Regime C vs. Regime MoE</p>
</header>

<div class="container">
  <div class="grid-4">
    <div class="kpi"><div class="lbl">Best Bluesky Model (360k)</div><div class="val">0.6752 R²</div><div class="sub">1-Layer CGC (+0.375 over TF-IDF 0.2994; +0.016 over Flat Soft)</div></div>
    <div class="kpi"><div class="lbl">Best Reddit Model (57k)</div><div class="val">0.6383 R²</div><div class="sub">1-Layer CGC (+0.378 over TF-IDF 0.2606; +0.020 over Flat Soft)</div></div>
    <div class="kpi"><div class="lbl">Most Seed-Invariant Head</div><div class="val">±0.0029 SD</div><div class="sub">Flat 5-Way Soft (0.6179 on Reddit; 0.6591 on Bluesky)</div></div>
    <div class="kpi"><div class="lbl">Corpus-Scale Stability</div><div class="val">6/6 vs 4/6</div><div class="sub">100% MoE convergence on Bluesky vs. 67% on Reddit</div></div>
  </div>

  <div class="card">
    <h2>1. Interactive Model Comparison (Classical Baselines + Regime C + Regime MoE)</h2>
    <div class="controls">
      <label><b>Platform:</b>
        <select id="barPlat" onchange="renderBars()">
          <option value="Bluesky">Bluesky (360k posts)</option>
          <option value="Reddit">Reddit (57k comments)</option>
        </select>
