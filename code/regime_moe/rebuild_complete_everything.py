import os, re, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from sklearn.metrics import cohen_kappa_score
import common as C

RUN_ROOT = "/data/nfs/larry/runs_time/56_dims_reditts"
PLOT_MOE = os.path.join(RUN_ROOT, "plots_regime_moe")
PLOT_C   = os.path.join(RUN_ROOT, "plots_regime_c")
OUT_HTML = os.path.join(PLOT_MOE, "discourse_quality_interactive_report.html")

SEARCH_ROOTS = [("s42", RUN_ROOT), ("s123", f"{RUN_ROOT}/seed123_diag"), ("s2024", f"{RUN_ROOT}/seed2024_diag"), ("ms", f"{RUN_ROOT}/ms")]
ARCH_MAP = [
    ("consensus_soft_lam0.0", "Flat Soft (Regime C)"),
    ("consensus_twopart_lam0.0", "Two-Part (Regime C)"),
    ("moe_mmoe_families", "MMoE (1-layer)"),
    ("moe_cgc_families", "CGC (1-layer)"),
    ("moe_ple_families", "PLE (2-layer)"),
]

discovered, seen = [], set()
for tag, root in SEARCH_ROOTS:
    if not os.path.isdir(root): continue
    for dname in sorted(os.listdir(root)):
        full_dir = os.path.join(root, dname)
        if not os.path.isdir(full_dir): continue
        if dname.startswith("reddit_stratified_"): plat, split = "Reddit", "stratified"
        elif dname.startswith("bluesky_author_"): plat, split = "Bluesky", "author"
        else: continue
        arch = next((lbl for pat, lbl in ARCH_MAP if pat in dname), None)
        if not arch: continue
        seed = tag
        for s_tag in ["_s123", "_s2024", "_s7"]:
            if s_tag in dname: seed = s_tag[1:]
        if tag == "ms" and os.path.exists(f"{full_dir}/config.json"):
            seed = f"s{json.load(open(f'{full_dir}/config.json')).get('seed', 'ms')}"
        seed_disp = "s123*" if (plat == "Bluesky" and "moe_" in dname and seed == "s123" and not os.path.exists(f"{full_dir}/checkpoint_epoch_4.pt")) else seed
        pred_p = f"{full_dir}/test_pred_consensus_{plat.lower()}_{split}.csv"
        dist_p = f"{full_dir}/test_dist_consensus_{plat.lower()}_{split}.npz"
        if not os.path.exists(pred_p) or (plat, arch, seed) in seen: continue
        seen.add((plat, arch, seed))
        discovered.append((plat, split, arch, seed_disp, full_dir, pred_p, dist_p))

ARCH_ORDER = {lbl: i for i, (_, lbl) in enumerate(ARCH_MAP)}
SEED_ORDER = {"s42": 0, "s123": 1, "s123*": 1, "s2024": 2, "s7": 3}
discovered.sort(key=lambda x: (0 if x[0] == "Reddit" else 1, ARCH_ORDER.get(x[2], 9), SEED_ORDER.get(x[3], 9)))
FAM_DICT = {
    "Reasoning": ["D1a","D1b","D3+","D3−","D4+","D4−","D5+","D5−","D6+","D6−","D7+","D7−","F7+","F7−","D8","D9","D11"],
    "Conflict": ["A1","A2","A3+","A3−","A4","A5+","A5−","A6","A11","A12","A13","F9"],
    "Epistemic": ["E1+","E1−","E2","E3","E4+","E4−","E7"],
    "Interaction": ["I1+","I1−","I3+","I3−","I4","I8","I9","F13"],
    "Democratic": ["P1","P2","P8","P3","P4","P5+","P5−","P6+","P6−","P7","P10","P11"],
}
FAM_MAP = {v: fam for fam, vl in FAM_DICT.items() for v in vl}
VAR_DESC = {
    "D1a":"Issue relevance","D1b":"Off-topic / derailment","D3+":"Explicit justification (+)","D3−":"Unjustified claim (−)",
    "D4+":"High-level reasoning (+)","D4−":"Flawed reasoning (−)","D5+":"External evidence (+)","D5−":"Unsupported assertion (−)",
    "D6+":"Personal experience (+)","D6−":"Anecdotal fallacy (−)","D7+":"Counter-argument (+)","D7−":"One-sidedness (−)",
    "F7+":"Nuanced stance (+)","F7−":"Absolutist stance (−)","D8":"Question asking","D9":"Solution proposal","D11":"Storytelling",
    "A1":"Explicit disagreement","A2":"Personal attack","A3+":"Respectful disagreement (+)","A3−":"Hostile tone (−)",
    "A4":"Sarcasm / mockery","A5+":"De-escalation (+)","A5−":"Escalation (−)","A6":"Group stereotyping",
    "A11":"Moral outrage","A12":"Dismissiveness","A13":"Defensive tone","F9":"Affective polarization",
    "E1+":"Epistemic humility (+)","E1−":"Dogmatism (−)","E2":"Fact-checking","E3":"Misinformation claim",
    "E4+":"Source transparency (+)","E4−":"Unverified rumor (−)","E7":"Open-minded revision",
    "I1+":"Constructive acknowledgment (+)","I1−":"Talking past (−)","I3+":"Direct reciprocity (+)","I3−":"Monologue (−)",
    "I4":"Empathy","I8":"Clarification","I9":"Humor","F13":"Conversational warmth",
    "P1":"Exclusion advocacy","P2":"Inclusion advocacy","P8":"Democratic norm support","P3":"Institutional trust",
    "P4":"Authoritarian appeal","P5+":"Civic participation (+)","P5−":"Political cynicism (−)","P6+":"Compromise (+)",
    "P6−":"Zero-sum framing (−)","P7":"Policy focus","P10":"Rights framing","P11":"Collective welfare",
}

neural_rows, per_var_data = [], {}
for plat, split, arch, seed, folder, pred_p, dist_p in discovered:
    df = pd.read_csv(pred_p, encoding="utf-8")
    r2s, mses, maes, prs, vitems = [], [], [], [], []
    for v in C.VAR_IDS:
        y, yp = df[f"{v}_true"].values.astype(float), df[f"{v}_pred"].values.astype(float)
        m = ~np.isnan(y)
        r2 = float(1 - np.sum((y[m]-yp[m])**2)/np.sum((y[m]-y[m].mean())**2))
        r2s.append(r2); mses.append(np.mean((y[m]-yp[m])**2)); maes.append(np.mean(np.abs(y[m]-yp[m])))
        prs.append(pearsonr(y[m], yp[m])[0] if np.std(yp[m]) > 1e-8 else 0.0)
        vitems.append({"var": v, "desc": VAR_DESC.get(v, ""), "family": FAM_MAP.get(v, "Other"), "r2": round(r2, 4)})
    mean_r2 = round(float(np.nanmean(r2s)), 4)
    yt, yp = df[[f"{v}_true" for v in C.VAR_IDS]].values.ravel(), df[[f"{v}_pred" for v in C.VAR_IDS]].values.ravel()
    ok = ~np.isnan(yt) & ~np.isnan(yp)
    qwk_rnd = round(float(cohen_kappa_score(np.clip(np.round(yt[ok]*4).astype(int),0,4), np.clip(np.round(yp[ok]*4).astype(int),0,4), weights="quadratic")), 4)
    kl_v = acc_v = qwk_m = None
    if os.path.exists(dist_p):
        z = np.load(dist_p)
        pda, tda = z["pred_dist"].astype(float), z["target_dist"].astype(float)
        kl_v = round(float(np.mean(np.sum(tda*(np.log(tda+1e-9)-np.log(pda+1e-9)), axis=-1))), 4)
        pc, tc = pda.argmax(-1).ravel(), tda.argmax(-1).ravel()
        acc_v = round(float(np.mean(pc == tc)), 4)
        qwk_m = round(float(cohen_kappa_score(tc, pc, weights="quadratic")), 4)
    neural_rows.append({"Platform": plat, "Architecture": arch, "Seed": seed, "Mean R²": mean_r2, "MSE": round(float(np.nanmean(mses)),4), "MAE": round(float(np.nanmean(maes)),4), "Pearson": round(float(np.nanmean(prs)),4), "KL": kl_v, "Argmax Acc": acc_v, "QWK_mode": qwk_m, "QWK_rounded": qwk_rnd})
    per_var_data[f"{plat} — {arch} ({seed} | {'COLLAPSED' if mean_r2<=0.5 else 'Converged'} | R²={mean_r2:.4f})"] = vitems

res_df = pd.DataFrame(neural_rows)
print(f"\n=== ALL {len(res_df)} NEURAL RUNS ===\n", res_df.to_string(index=False))
res_df.to_csv(f"{PLOT_MOE}/moe_summary_table_final.csv", index=False, encoding="utf-8")

agg_rows = []
for (plat, arch), g in res_df.groupby(["Platform", "Architecture"], sort=False):
    n, r2v = len(g), g["Mean R²"].values
    cv = r2v[r2v > 0.5]
    agg_rows.append({"Platform": plat, "Architecture": arch, "Seeds (n)": n, "All-Seed R² (Mean ± SD)": f"{np.mean(r2v):.4f} ± {np.std(r2v):.4f}" if n>1 else f"{r2v[0]:.4f}", "Median R²": f"{np.median(r2v):.4f}", "Converged R² (>0.5)": f"{np.mean(cv):.4f} ± {np.std(cv):.4f} ({len(cv)}/{n})" if len(cv)>1 else (f"{cv[0]:.4f} ({len(cv)}/{n})" if len(cv)==1 else f"0/{n}"), "Median Pearson": f"{np.median(g['Pearson']):.4f}", "Median KL": f"{np.median(g['KL'].dropna()):.4f}", "Median QWK_rnd": f"{np.median(g['QWK_rounded']):.4f}"})
agg_df = pd.DataFrame(agg_rows)
print("\n=== AGGREGATED SUMMARY ===\n", agg_df.to_string(index=False))
agg_df.to_csv(f"{PLOT_MOE}/moe_aggregated_summary.csv", index=False, encoding="utf-8")

for df_p, title, out_png, w in [(res_df, f"Complete All-Seed Summary ({len(res_df)} Runs)", "00_moe_summary_table_final.png", 14.5), (agg_df, "Aggregated Multi-Seed Summary", "00_moe_aggregated_summary.png", 15.5)]:
    disp = df_p.copy()
    for c in disp.columns:
        if disp[c].dtype == float: disp[c] = disp[c].map(lambda x: f"{x:.4f}")
    fig, ax = plt.subplots(figsize=(w, 0.44*len(disp)+1.5)); ax.axis("off")
    tbl = ax.table(cellText=disp.values, colLabels=disp.columns, cellLoc="center", loc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(8.5); tbl.auto_set_column_width(col=list(range(len(disp.columns)))); tbl.scale(1.12, 1.45)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0: cell.set_facecolor("#1e3a8a"); cell.get_text().set_color("white"); cell.get_text().set_weight("bold")
    plt.title(title, fontsize=12, fontweight="bold", pad=10); plt.savefig(f"{PLOT_MOE}/{out_png}", dpi=180, bbox_inches="tight"); plt.close()

base_rows = []
if os.path.exists(f"{PLOT_C}/regime_c_summary_table.csv"):
    for _, r in pd.read_csv(f"{PLOT_C}/regime_c_summary_table.csv", encoding="utf-8").iterrows():
        mn = str(r["Model / Head"])
        if mn in ["Soft (Primary)", "Two-Part (Ablation)", "Two-Part (Seed 123)"]: continue
        ib = mn.startswith("Baseline:")
        base_rows.append({"Platform": r["Platform"], "Architecture": mn if ib else f"Regime C: {mn}", "Seed": "det" if ib else f"s{r['Seed']}", "Mean R²": None if pd.isna(r["Mean R²"]) else round(float(r["Mean R²"]),4), "MSE": None if pd.isna(r["MSE"]) else round(float(r["MSE"]),4), "MAE": None if pd.isna(r["MAE"]) else round(float(r["MAE"]),4), "Pearson": None if pd.isna(r["Pearson"]) else round(float(r["Pearson"]),4), "KL": None if pd.isna(r["KL"]) else round(float(r["KL"]),4), "Argmax Acc": None if pd.isna(r["Argmax Acc"]) else round(float(r["Argmax Acc"]),4), "QWK_mode": None, "QWK_rounded": None if pd.isna(r["QWK"]) else round(float(r["QWK"]),4)})

all_runs = base_rows + res_df.where(pd.notnull(res_df), None).to_dict(orient="records")
FAMS = ["Reasoning (17)", "Conflict (12)", "Epistemic (7)", "Interaction (8)", "Democratic (12)"]
GREN = {**{f"task_{i}": FAMS[i] for i in range(5)}, **{f"L0_task_{i}": FAMS[i] for i in range(5)}}
gates_json = {}
for plat, split, arch, seed, folder, _, _ in discovered:
    gp = f"{folder}/gate_utilization.csv"
    if not os.path.exists(gp): continue
    r2v = [x["Mean R²"] for x in neural_rows if x["Platform"]==plat and x["Architecture"]==arch and x["Seed"]==seed][0]
    df_g = pd.read_csv(gp)
    if "CGC" in arch: df_g = df_g[df_g["gate"].str.startswith("L0_task_") & (df_g["expert"] < 8)]
    piv = df_g.pivot(index="gate", columns="expert", values="mean_weight").fillna(0.0)
    gates_json[f"{plat} — {arch} ({seed} | R²={r2v:.4f})"] = {"gates": [GREN.get(g,g) for g in piv.index], "experts": [f"Private {c}" if ("CGC" in arch and int(c)<4) else f"Shared {c}" for c in piv.columns], "z": np.round(piv.values,4).tolist()}

html = open(OUT_HTML, encoding="utf-8").read()
html = re.sub(r"const RUNS = .*?;", lambda _: f"const RUNS = {json.dumps(all_runs)};", html, count=1, flags=re.S)
html = re.sub(r"const VARS_DATA = .*?;", lambda _: f"const VARS_DATA = {json.dumps(per_var_data)};", html, count=1, flags=re.S)
html = re.sub(r"const GATES = .*?;", lambda _: f"const GATES = {json.dumps(gates_json)};", html, count=1, flags=re.S)
open(OUT_HTML, "w", encoding="utf-8").write(html)
print(f"\nDONE! Updated HTML with {len(all_runs)} runs, {len(per_var_data)} 56-var models, {len(gates_json)} heatmaps.")
