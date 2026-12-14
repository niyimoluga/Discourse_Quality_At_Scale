import os, base64, json
import numpy as np
import pandas as pd
import common as C

RUN_ROOT = "/data/nfs/larry/runs_time/56_dims_reditts"
PLOT_MOE = os.path.join(RUN_ROOT, "plots_regime_moe")
PLOT_C   = os.path.join(RUN_ROOT, "plots_regime_c")
OUT_HTML = os.path.join(PLOT_MOE, "discourse_quality_interactive_report.html")

def img_to_b64(path):
    if not os.path.exists(path): return ""
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode("utf-8")

df_c = pd.read_csv(os.path.join(PLOT_C, "regime_c_summary_table.csv"), encoding="utf-8")
c_rows = []
for _, r in df_c.iterrows():
    m_name = str(r["Model / Head"])
    if m_name == "Soft (Primary)": continue
    is_base = m_name.startswith("Baseline:")
    c_rows.append({
        "Platform": r["Platform"],
        "Architecture": m_name if is_base else f"Regime C: {m_name}",
        "Seed": "det" if is_base else f"s{r['Seed']}",
        "Mean R²": None if pd.isna(r["Mean R²"]) else round(float(r["Mean R²"]), 4),
        "MSE": None if pd.isna(r["MSE"]) else round(float(r["MSE"]), 4),
        "MAE": None if pd.isna(r["MAE"]) else round(float(r["MAE"]), 4),
        "Pearson": None if pd.isna(r["Pearson"]) else round(float(r["Pearson"]), 4),
        "KL": None if pd.isna(r["KL"]) else round(float(r["KL"]), 4),
        "Argmax Acc": None if pd.isna(r["Argmax Acc"]) else round(float(r["Argmax Acc"]), 4),
        "QWK_mode": None,
        "QWK_rounded": None if pd.isna(r["QWK"]) else round(float(r["QWK"]), 4),
    })

df_17 = pd.read_csv(os.path.join(PLOT_MOE, "moe_summary_table_final.csv"), encoding="utf-8")
all_runs = c_rows + df_17.where(pd.notnull(df_17), None).to_dict(orient="records")

FAM_DICT = {
    "Reasoning":   ["D1a", "D1b", "D3+", "D3−", "D4+", "D4−", "D5+", "D5−", "D6+", "D6−", "D7+", "D7−", "F7+", "F7−", "D8", "D9", "D11"],
    "Conflict":    ["A1", "A2", "A3+", "A3−", "A4", "A5+", "A5−", "A6", "A11", "A12", "A13", "F9"],
    "Epistemic":   ["E1+", "E1−", "E2", "E3", "E4+", "E4−", "E7"],
    "Interaction": ["I1+", "I1−", "I3+", "I3−", "I4", "I8", "I9", "F13"],
    "Democratic":  ["P1", "P2", "P8", "P3", "P4", "P5+", "P5−", "P6+", "P6−", "P7", "P10", "P11"],
}
FAM_MAP = {v: fam for fam, vlist in FAM_DICT.items() for v in vlist}

VAR_DESC = {
    "D1a": "Issue relevance", "D1b": "Off-topic / derailment",
    "D3+": "Explicit justification (+)", "D3−": "Unjustified claim (−)",
    "D4+": "High-level reasoning (+)", "D4−": "Flawed reasoning (−)",
    "D5+": "External evidence / source (+)", "D5−": "Unsupported assertion (−)",
    "D6+": "Personal experience as reason (+)", "D6−": "Anecdotal fallacy (−)",
    "D7+": "Counter-argument engagement (+)", "D7−": "One-sidedness (−)",
    "F7+": "Nuanced / qualified stance (+)", "F7−": "Absolutist / black-and-white (−)",
    "D8": "Question asking (genuine inquiry)", "D9": "Solution / constructive proposal",
    "D11": "Storytelling / narrative framing",
    "A1": "Explicit disagreement", "A2": "Personal attack / insult",
    "A3+": "Respectful disagreement (+)", "A3−": "Hostile / uncivil tone (−)",
    "A4": "Sarcasm / mockery", "A5+": "De-escalation / bridge-building (+)",
    "A5−": "Escalation / provocation (−)", "A6": "Group stereotyping / generalization",
    "A11": "Moral outrage / condemnation", "A12": "Dismissiveness / contempt",
    "A13": "Defensive / reactive tone", "F9": "Affective polarization",
    "E1+": "Epistemic humility / uncertainty (+)", "E1−": "Overconfidence / dogmatism (−)",
    "E2": "Fact-checking / correction", "E3": "Misinformation / conspiracy claim",
    "E4+": "Source transparency (+)", "E4−": "Unverified rumor (−)",
    "E7": "Open-minded revision / concession",
    "I1+": "Constructive acknowledgment (+)", "I1−": "Ignoring / talking past (−)",
    "I3+": "Reciprocity / direct reply (+)", "I3−": "Monologue / non-sequitur (−)",
    "I4": "Empathy / perspective-taking", "I8": "Clarification / summarizing other",
    "I9": "Humor / lightheartedness", "F13": "Conversational warmth",
    "P1": "Exclusion advocacy", "P2": "Inclusion / equal rights advocacy",
    "P8": "Democratic norm support", "P3": "Institutional trust / legitimacy",
    "P4": "Anti-democratic / authoritarian appeal", "P5+": "Civic participation encouragement (+)",
    "P5−": "Political cynicism / apathy (−)", "P6+": "Compromise / consensus seeking (+)",
    "P6−": "Zero-sum / uncompromising framing (−)", "P7": "Policy / governance focus",
    "P10": "Rights / liberty framing", "P11": "Collective welfare / common good",
}
KEY_MODELS = {
    "Bluesky — CGC Winner (s42, 0.6761)":         f"{RUN_ROOT}/bluesky_author_moe_cgc_families_fp32/test_pred_consensus_bluesky_author.csv",
    "Bluesky — MMoE (s42, 0.6716)":               f"{RUN_ROOT}/bluesky_author_moe_mmoe_families_fp32/test_pred_consensus_bluesky_author.csv",
    "Bluesky — Flat Soft (s42, 0.6591)":          f"{RUN_ROOT}/bluesky_author_consensus_soft_lam0.0_fp32/test_pred_consensus_bluesky_author.csv",
    "Bluesky — Two-Part (s42, 0.6356)":           f"{RUN_ROOT}/bluesky_author_consensus_twopart_lam0.0_fp32/test_pred_consensus_bluesky_author.csv",
    "Reddit — CGC Converged (s2024, 0.6405)":     f"{RUN_ROOT}/seed2024_diag/reddit_stratified_moe_cgc_families_fp32_s2024/test_pred_consensus_reddit_stratified.csv",
    "Reddit — MMoE Converged (s42, 0.6345)":      f"{RUN_ROOT}/reddit_stratified_moe_mmoe_families_fp32/test_pred_consensus_reddit_stratified.csv",
    "Reddit — Flat Soft (s2024, 0.6208)":         f"{RUN_ROOT}/ms/reddit_stratified_consensus_soft_lam0.0_fp32_s2024/test_pred_consensus_reddit_stratified.csv",
    "Reddit — Two-Part Converged (s123, 0.5733)": f"{RUN_ROOT}/seed123_diag/reddit_stratified_consensus_twopart_lam0.0_fp32/test_pred_consensus_reddit_stratified.csv",
}
per_var_data = {}
for label, csv_p in KEY_MODELS.items():
    if os.path.exists(csv_p):
        dfv = pd.read_csv(csv_p, encoding="utf-8")
        items = []
        for v in C.VAR_IDS:
            y, yp = dfv[f"{v}_true"].values.astype(float), dfv[f"{v}_pred"].values.astype(float)
            m = ~np.isnan(y)
            r2 = float(1 - np.sum((y[m] - yp[m])**2) / np.sum((y[m] - y[m].mean())**2))
            items.append({"var": v, "desc": VAR_DESC.get(v, ""), "family": FAM_MAP.get(v, "Other"), "r2": round(r2, 4)})
        per_var_data[label] = items

gate_files = {
    "Bluesky CGC (s42 — Winner 0.6761)": f"{RUN_ROOT}/bluesky_author_moe_cgc_families_fp32/gate_utilization.csv",
    "Bluesky MMoE (s42 — 0.6716)": f"{RUN_ROOT}/bluesky_author_moe_mmoe_families_fp32/gate_utilization.csv",
    "Reddit CGC (s2024 — Converged 0.6405)": f"{RUN_ROOT}/seed2024_diag/reddit_stratified_moe_cgc_families_fp32_s2024/gate_utilization.csv",
    "Reddit CGC (s42 — Shared Collapse 0.2376)": f"{RUN_ROOT}/reddit_stratified_moe_cgc_families_fp32/gate_utilization.csv",
    "Reddit MMoE (s42 — Converged 0.6345)": f"{RUN_ROOT}/reddit_stratified_moe_mmoe_families_fp32/gate_utilization.csv",
    "Reddit MMoE (s2024 — Backbone Collapse -0.0035)": f"{RUN_ROOT}/seed2024_diag/reddit_stratified_moe_mmoe_families_fp32_s2024/gate_utilization.csv",
}
FAM_NAMES = ["Reasoning (17)", "Conflict (12)", "Epistemic (7)", "Interaction (8)", "Democratic (12)"]
GATE_RENAME = {
    **{f"task_{i}": FAM_NAMES[i] for i in range(5)},
    **{f"L0_task_{i}": FAM_NAMES[i] for i in range(5)},
}

gates_json = {}
for label, p in gate_files.items():
    if os.path.exists(p):
        df_g = pd.read_csv(p)
        if "CGC" in label:
            df_g = df_g[df_g["gate"].str.startswith("L0_task_") & (df_g["expert"] < 8)]
        piv = df_g.pivot(index="gate", columns="expert", values="mean_weight").fillna(0.0)
        pretty_gates = [GATE_RENAME.get(g, g) for g in piv.index]
        if "CGC" in label:
            pretty_cols = [f"Private {c}" if int(c) < 4 else f"Shared {c}" for c in piv.columns]
        else:
            pretty_cols = [f"Shared {c}" for c in piv.columns]
        gates_json[label] = {"gates": pretty_gates, "experts": pretty_cols, "z": np.round(piv.values, 4).tolist()}
html_head = """<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><title>Discourse Quality at Scale — Dashboard</title>
<style>
  *{box-sizing:border-box} body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;margin:0;background:#f3f5f9;color:#1f2937}
  header{background:linear-gradient(135deg,#172554,#1d4ed8);color:#fff;padding:26px 40px}
  header h1{margin:0 0 6px;font-size:24px} header p{margin:0;opacity:.9;font-size:14px}
  .container{max-width:1320px;margin:22px auto;padding:0 24px}
  .grid-4{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px;margin-bottom:20px}
  .kpi{background:#fff;border-left:5px solid #2563eb;border-radius:8px;padding:15px 18px;box-shadow:0 2px 6px rgba(0,0,0,.05)}
  .kpi .lbl{font-size:11.5px;color:#6b7280;text-transform:uppercase} .kpi .val{font-size:23px;font-weight:700;color:#1e3a8a;margin:4px 0}
  .card{background:#fff;border-radius:10px;padding:20px 24px;margin-bottom:20px;box-shadow:0 2px 8px rgba(0,0,0,.06)}
  h2{margin-top:0;font-size:18px;color:#1e3a8a;border-bottom:2px solid #e5e7eb;padding-bottom:8px}
  .controls{display:flex;gap:14px;flex-wrap:wrap;margin-bottom:14px;align-items:center}
  select,input[type="text"]{padding:7px 11px;border:1px solid #d1d5db;border-radius:6px;font-size:13.5px;background:#fff}
  .bar-row{display:flex;align-items:center;margin-bottom:7px;font-size:13px}
  .bar-label{width:380px;flex-shrink:0;font-weight:500;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  .bar-track{flex:1;background:#e5e7eb;height:21px;border-radius:4px;overflow:hidden}
  .bar-fill{height:100%;display:flex;align-items:center;padding-left:8px;color:#fff;font-size:11.5px;font-weight:600}
  .bar-val{width:68px;text-align:right;font-weight:600;margin-left:10px}
  .fam-pill{display:inline-block;padding:2px 7px;border-radius:10px;font-size:11px;font-weight:600;margin-right:6px;color:#fff}
  table{width:100%;border-collapse:collapse;font-size:13px} th{background:#1e3a8a;color:#fff;text-align:left;padding:9px}
  td{padding:8px 9px;border-bottom:1px solid #e5e7eb} tr:hover{background:#eff6ff}
  .collapsed{background:#fef2f2!important;color:#991b1b} .winner{background:#ecfdf5!important;font-weight:600} .base-row{background:#f8fafc;color:#334155}
  .hm-table th,.hm-table td{text-align:center;padding:9px 8px;font-weight:600;border:1px solid #fff}
  .two-col{display:grid;grid-template-columns:1fr 1fr;gap:20px} img{max-width:100%;border-radius:6px;border:1px solid #e5e7eb}
</style></head><body>
<header><h1>Discourse Quality at Scale — Interactive Thesis Dashboard</h1>
<p>DeBERTa-v3-large · 56 Discourse Dimensions · 5-Bin Soft Distribution Targets · Baselines (Mean/BoW/TF-IDF) vs. Regime C vs. Regime MoE</p></header>
<div class="container">
<div class="grid-4">
  <div class="kpi"><div class="lbl">Best Bluesky Model (360k)</div><div class="val">0.6752 R²</div><div>1-Layer CGC (+0.376 over TF-IDF 0.2994; 3/3 converged)</div></div>
  <div class="kpi"><div class="lbl">Best Reddit Model (57k)</div><div class="val">0.6383 R²</div><div>1-Layer CGC (+0.378 over TF-IDF 0.2606; +0.020 over Flat Soft)</div></div>
  <div class="kpi"><div class="lbl">Most Seed-Invariant Head</div><div class="val">±0.0029 SD</div><div>Flat 5-Way Soft (0.6179 on Reddit; 0.6591 on Bluesky)</div></div>
  <div class="kpi"><div class="lbl">Corpus-Scale Stability</div><div class="val">6/6 vs 4/6</div><div>100% MoE convergence on Bluesky vs. 67% on Reddit</div></div>
</div>
<div class="card" style="border-top: 4px solid #1e3a8a; background: #f8fafc;">
  <details open>
    <summary style="font-size: 17.5px; font-weight: 700; color: #1e3a8a; cursor: pointer; padding-bottom: 6px;">
      📖 Glossary & Key Definitions (Click to Collapse/Expand)
    </summary>
    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 14px; margin-top: 12px; font-size: 13.5px; line-height: 1.5;">
      <div style="background:#fff; padding:12px 14px; border-radius:7px; border:1px solid #e2e8f0;">
        <b style="color:#1e3a8a;">5-Bin Soft Distribution Target:</b><br>
        Instead of averaging 5 disagreeing LLM labellers into one scalar before training, each variable's ground truth is represented as a 5-bin probability histogram over <code>{0, 0.25, 0.50, 0.75, 1.0}</code>. The model outputs 280 logits (56 × 5) and reports the expected value <code>ŝ = Σ p·bin</code> as its single prediction while preserving annotator disagreement.
      </div>
      <div style="background:#fff; padding:12px 14px; border-radius:7px; border:1px solid #e2e8f0;">
        <b style="color:#1e3a8a;">Regime C (Consensus Shared-Trunk Heads):</b><br>
        Single-classifier architectures where all 56 variables share one dense MLP trunk atop <code>DeBERTa-v3-large</code>:<br>
        • <b>Flat Soft (Primary):</b> Direct <code>56 × 5</code> softmax output head.<br>
        • <b>Two-Part (Ablation):</b> Splits prediction into binary presence <code>P(present)</code> × 4-way conditional intensity <code>P(1..4 | present)</code>.
      </div>
      <div style="background:#fff; padding:12px 14px; border-radius:7px; border:1px solid #e2e8f0;">
        <b style="color:#1e3a8a;">Regime MoE (Family-Gated Mixture-of-Experts):</b><br>
        Groups the 56 variables into <b>5 discourse families</b> (<i>Reasoning, Conflict, Epistemic, Interaction, Democratic</i>) and routes <code>[CLS]</code> through specialist sub-networks ("experts"):<br>
        • <b>MMoE (Multi-gate MoE):</b> 8 shared experts routed by 5 family-specific softmax gates.<br>
        • <b>CGC (Customized Gate Control):</b> 4 shared experts + 4 private experts per family (24 total; each family gate routes over its 4 private + 4 shared = 8 experts).<br>
        • <b>PLE (Progressive Layered Extraction):</b> Stacks 2 CGC layers progressively (48 total experts).
      </div>
      <div style="background:#fff; padding:12px 14px; border-radius:7px; border:1px solid #e2e8f0;">
        <b style="color:#1e3a8a;">Baselines & Evaluation Metrics:</b><br>
        • <b>Mean / BoW / TF-IDF:</b> Non-neural baselines (constant mean predictor and Ridge regression on Bag-of-Words / TF-IDF features).<br>
        • <b>Converged vs. Collapsed:</b> Pre-registered cutoff of <code>Mean R² &gt; 0.50</code>. Collapsed runs fail via <i>shared-expert abandonment</i> (CGC) or <i>encoder mean-collapse</i> (MMoE/Two-Part).<br>
        • <b>QWK / KL:</b> Quadratic Weighted Kappa (ordinal agreement) and Kullback–Leibler divergence (distributional error; lower is better).
      </div>
    </div>
  </details>
</div>
<div class="card"><h2>1. Interactive Model Comparison (Classical Baselines + Regime C + Regime MoE)</h2>
  <div class="controls">
    <label><b>Platform:</b> <select id="barPlat" onchange="renderBars()"><option value="Bluesky">Bluesky (360k)</option><option value="Reddit">Reddit (57k)</option></select></label>
    <label><b>Metric:</b> <select id="barMetric" onchange="renderBars()"><option value="Mean R²">Mean R²</option><option value="Pearson">Pearson r</option><option value="QWK_rounded">Ordinal QWK</option><option value="Argmax Acc">Argmax Acc</option><option value="KL">KL Divergence (lower=better)</option></select></label>
    <label><input type="checkbox" id="hideFailBars" checked onchange="renderBars()"> Hide collapsed neural runs (R² ≤ 0.50)</label>
  </div><div id="barsContainer"></div></div>
<div class="card"><h2>2. All 56 Discourse Variables Breakdown (Per-Dimension R²)</h2>
  <div class="controls">
    <label><b>Model:</b> <select id="varModelSelect" onchange="renderVarBars()"></select></label>
    <label><b>Family:</b> <select id="famSelect" onchange="renderVarBars()"><option value="ALL">All 5 Families (56)</option><option value="reasoning">Reasoning (17)</option><option value="conflict">Conflict (12)</option><option value="epistemic">Epistemic (7)</option><option value="interaction">Interaction (8)</option><option value="democratic">Democratic (12)</option></select></label>
    <label><b>Sort:</b> <select id="varSort" onchange="renderVarBars()"><option value="desc">Highest → Lowest R²</option><option value="asc">Lowest → Highest R²</option><option value="orig">Codebook Order</option></select></label>
  </div><div id="varBarsContainer"></div></div>
<div class="card"><h2>3. Interactive Expert Routing Heatmap (Gate Utilization)</h2>
  <div class="controls"><label><b>Select Run:</b> <select id="gateSelect" onchange="renderHeatmap()"></select></label></div>
  <div id="heatmapContainer" style="overflow-x:auto;"></div></div>
<div class="card"><h2>4. Seed Stability & Architecture Summary Figures</h2>
  <div class="two-col"><div><h3>Multi-Seed Stability (Red = Collapsed)</h3><img src="__IMG_STAB__"></div><div><h3>Median R² & All-Seed Spread</h3><img src="__IMG_BARS__"></div></div></div>
<div class="card"><h2>5. Complete Experimental Run Table (Filterable)</h2>
  <div class="controls">
    <label><b>Platform:</b> <select id="tblPlat" onchange="renderTable()"><option value="ALL">All Platforms</option><option value="Bluesky">Bluesky (360k)</option><option value="Reddit">Reddit (57k)</option></select></label>
    <label><b>Search:</b> <input type="text" id="tblSearch" placeholder="e.g., Baseline, TFIDF, CGC..." onkeyup="renderTable()"></label>
    <label><input type="checkbox" id="hideFailTbl" onchange="renderTable()"> Hide collapsed neural runs</label>
  </div>
  <div style="overflow-x:auto;"><table id="runsTable"><thead><tr><th>Platform</th><th>Model / Architecture</th><th>Seed</th><th>Status</th><th>Mean R²</th><th>Pearson</th><th>KL</th><th>Argmax Acc</th><th>QWK_mode</th><th>QWK_rnd</th></tr></thead><tbody></tbody></table></div></div>
</div>"""

html_js = """<script>
const RUNS = __RUNS_JSON__;
const VARS_DATA = __VARS_JSON__;
const GATES = __GATES_JSON__;
const FAM_COLORS = {reasoning:"#2563eb",conflict:"#dc2626",epistemic:"#7c3aed",interaction:"#059669",democratic:"#d97706"};

function renderBars(){
  const plat = document.getElementById("barPlat").value;
  const metric = document.getElementById("barMetric").value;
  const hideFail = document.getElementById("hideFailBars").checked;
  const rows = RUNS.filter(r => r.Platform === plat && r[metric] !== null && (!hideFail || r["Mean R²"] > 0.5 || r.Seed === "det"));
  document.getElementById("barsContainer").innerHTML = rows.map(r => {
    const v = r[metric];
    const pct = Math.max(0, Math.min(100, (Math.max(0, v) / (metric === "KL" ? 0.5 : 1.0)) * 100));
    const isBase = r.Seed === "det";
    const isFail = !isBase && r["Mean R²"] <= 0.5;
    const col = isFail ? "#dc2626" : (isBase ? "#64748b" : (r.Architecture.includes("CGC") ? "#1d4ed8" : "#0ea5e9"));
    return '<div class="bar-row"><div class="bar-label" title="' + r.Architecture + ' (' + r.Seed + ')">' + r.Architecture + ' <span style="color:#6b7280">(' + r.Seed + ')</span></div><div class="bar-track"><div class="bar-fill" style="width:' + pct + '%;background:' + col + '">' + (v > 0.12 ? v.toFixed(4) : '') + '</div></div><div class="bar-val">' + v.toFixed(4) + '</div></div>';
  }).join("");
}

function renderVarBars(){
  const mKey = document.getElementById("varModelSelect").value;
  const fam = document.getElementById("famSelect").value;
  const sort = document.getElementById("varSort").value;
  let items = [...(VARS_DATA[mKey] || [])];
  if (fam !== "ALL") items = items.filter(x => x.family.toLowerCase() === fam);
  if (sort === "desc") items.sort((a, b) => b.r2 - a.r2);
  if (sort === "asc") items.sort((a, b) => a.r2 - b.r2);
  document.getElementById("varBarsContainer").innerHTML = items.map(x => {
    const col = FAM_COLORS[x.family.toLowerCase()] || "#2563eb";
    const pct = Math.max(0, Math.min(100, x.r2 * 100));
    return '<div class="bar-row"><div class="bar-label"><span class="fam-pill" style="background:' + col + '">' + x.family + '</span><b>' + x.var + '</b> <span style="color:#4b5563">— ' + x.desc + '</span></div><div class="bar-track"><div class="bar-fill" style="width:' + pct + '%;background:' + col + '"></div></div><div class="bar-val">' + x.r2.toFixed(4) + '</div></div>';
  }).join("");
}

function renderHeatmap(){
  const g = GATES[document.getElementById("gateSelect").value];
  if (!g) return;
  let h = '<table class="hm-table"><thead><tr><th>Gate \\ Expert</th>' + g.experts.map(e => '<th>Expert ' + e + '</th>').join('') + '</tr></thead><tbody>';
  g.gates.forEach((gate, i) => {
    h += '<tr><td style="background:#f8fafc;text-align:left"><b>' + gate + '</b></td>';
    g.z[i].forEach(val => {
      const a = Math.min(1, val / 0.40);
      h += '<td style="background:rgba(37,99,235,' + (0.08 + 0.85 * a) + ');color:' + (a > 0.45 ? '#fff' : '#111827') + '">' + val.toFixed(4) + '</td>';
    });
    h += '</tr>';
  });
  document.getElementById("heatmapContainer").innerHTML = h + '</tbody></table>';
}

function renderTable(){
  const plat = document.getElementById("tblPlat").value;
  const q = document.getElementById("tblSearch").value.toLowerCase();
  const hideFail = document.getElementById("hideFailTbl").checked;
  const fmt = v => (v === null || v === undefined || Number.isNaN(v)) ? "—" : Number(v).toFixed(4);
  document.querySelector("#runsTable tbody").innerHTML = RUNS.filter(r =>
    (plat === "ALL" || r.Platform === plat) &&
    (!hideFail || r.Seed === "det" || r["Mean R²"] > 0.5) &&
    (!q || (r.Platform + ' ' + r.Architecture + ' ' + r.Seed).toLowerCase().includes(q))
  ).map(r => {
    const isBase = r.Seed === "det";
    const ok = isBase || r["Mean R²"] > 0.5;
    const cls = !ok ? "collapsed" : (isBase ? "base-row" : (r["Mean R²"] >= 0.675 || (r.Platform === "Reddit" && r["Mean R²"] >= 0.638) ? "winner" : ""));
    const badge = isBase ? "Baseline" : (ok ? "Converged" : "Collapsed");
    return '<tr class="' + cls + '"><td>' + r.Platform + '</td><td>' + r.Architecture + '</td><td>' + r.Seed + '</td><td>' + badge + '</td><td>' + fmt(r["Mean R²"]) + '</td><td>' + fmt(r.Pearson) + '</td><td>' + fmt(r.KL) + '</td><td>' + fmt(r["Argmax Acc"]) + '</td><td>' + fmt(r["QWK_mode"]) + '</td><td>' + fmt(r["QWK_rounded"]) + '</td></tr>';
  }).join("");
}

const vsel = document.getElementById("varModelSelect");
Object.keys(VARS_DATA).forEach(k => { const o = document.createElement("option"); o.value = k; o.textContent = k; vsel.appendChild(o); });
const gsel = document.getElementById("gateSelect");
Object.keys(GATES).forEach(k => { const o = document.createElement("option"); o.value = k; o.textContent = k; gsel.appendChild(o); });
renderBars(); renderVarBars(); renderHeatmap(); renderTable();
</script></body></html>"""

html = (html_head + html_js)\
    .replace("__RUNS_JSON__", json.dumps(all_runs))\
    .replace("__VARS_JSON__", json.dumps(per_var_data))\
    .replace("__GATES_JSON__", json.dumps(gates_json))\
    .replace("__IMG_STAB__", img_to_b64(os.path.join(PLOT_MOE, "01_seed_stability.png")))\
    .replace("__IMG_BARS__", img_to_b64(os.path.join(PLOT_MOE, "02_architecture_bars.png")))

with open(OUT_HTML, "w", encoding="utf-8") as f:
    f.write(html)
print("ALL 5 SECTIONS READY ->", OUT_HTML, "size:", len(html), "bytes")
