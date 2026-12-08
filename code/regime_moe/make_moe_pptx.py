#!/usr/bin/env python3
"""
make_moe_pptx.py — build a PPTX summary of Regime C + Regime MoE.

Reuses plot_moe_summary.py (data collection + figures), then assembles slides with
embedded speaker notes.

Install:  uv pip install python-pptx
Run:      python make_moe_pptx.py            # writes <OUT>/Regime_MoE_summary.pptx

Slides: title · setup · results table · seed stability · architecture bars ·
        failure modes · recommendation · caveats.  Each slide has speaker notes.
"""
import argparse
import os

try:
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.dml.color import RGBColor
    from pptx.enum.text import PP_ALIGN
except ImportError:
    raise SystemExit("python-pptx not installed. Run:  uv pip install python-pptx")

import pandas as pd
import plot_moe_summary as P

NAVY = RGBColor(0x1F, 0x3B, 0x57)
BLUE = RGBColor(0x2E, 0x86, 0xC1)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREY = RGBColor(0x55, 0x55, 0x55)


def add_title_slide(prs, title, subtitle, notes):
    s = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    tb = s.shapes.add_textbox(Inches(0.8), Inches(2.4), Inches(11.7), Inches(1.4))
    tf = tb.text_frame; tf.text = title
    tf.paragraphs[0].font.size = Pt(40); tf.paragraphs[0].font.bold = True
    tf.paragraphs[0].font.color.rgb = NAVY
    sb = s.shapes.add_textbox(Inches(0.8), Inches(3.8), Inches(11.7), Inches(1.2))
    sf = sb.text_frame; sf.text = subtitle
    sf.paragraphs[0].font.size = Pt(18); sf.paragraphs[0].font.color.rgb = GREY
    s.notes_slide.notes_text_frame.text = notes
    return s


def add_bullets(prs, title, bullets, notes):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    tb = s.shapes.add_textbox(Inches(0.7), Inches(0.5), Inches(12.0), Inches(0.9))
    tb.text_frame.text = title
    tb.text_frame.paragraphs[0].font.size = Pt(28); tb.text_frame.paragraphs[0].font.bold = True
    tb.text_frame.paragraphs[0].font.color.rgb = NAVY
    body = s.shapes.add_textbox(Inches(0.9), Inches(1.6), Inches(11.5), Inches(5.4))
    tf = body.text_frame; tf.word_wrap = True
    for i, (txt, lvl) in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = ("• " if lvl == 0 else "– ") + txt
        p.level = lvl
        p.font.size = Pt(18 if lvl == 0 else 15)
        p.font.color.rgb = NAVY if lvl == 0 else GREY
        p.space_after = Pt(6)
    s.notes_slide.notes_text_frame.text = notes
    return s


def add_image(prs, title, img, notes):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    tb = s.shapes.add_textbox(Inches(0.7), Inches(0.35), Inches(12.0), Inches(0.8))
    tb.text_frame.text = title
    tb.text_frame.paragraphs[0].font.size = Pt(26); tb.text_frame.paragraphs[0].font.bold = True
    tb.text_frame.paragraphs[0].font.color.rgb = NAVY
    if os.path.exists(img):
        s.shapes.add_picture(img, Inches(0.8), Inches(1.25), height=Inches(5.7))
    else:
        s.shapes.add_textbox(Inches(0.9), Inches(1.4), Inches(11), Inches(1)).text_frame.text = f"[missing {img}]"
    s.notes_slide.notes_text_frame.text = notes
    return s


def add_table(prs, title, df, notes):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    tb = s.shapes.add_textbox(Inches(0.7), Inches(0.35), Inches(12.0), Inches(0.8))
    tb.text_frame.text = title
    tb.text_frame.paragraphs[0].font.size = Pt(26); tb.text_frame.paragraphs[0].font.bold = True
    tb.text_frame.paragraphs[0].font.color.rgb = NAVY
    rows, cols = df.shape[0] + 1, df.shape[1]
    tbl = s.shapes.add_table(rows, cols, Inches(0.5), Inches(1.3), Inches(12.3), Inches(0.4 * rows)).table
    for c, name in enumerate(df.columns):
        cell = tbl.cell(0, c); cell.text = str(name)
        cell.text_frame.paragraphs[0].font.size = Pt(11); cell.text_frame.paragraphs[0].font.bold = True
        cell.text_frame.paragraphs[0].font.color.rgb = WHITE
        cell.fill.solid(); cell.fill.fore_color.rgb = BLUE
    for r in range(df.shape[0]):
        for c in range(cols):
            cell = tbl.cell(r + 1, c)
            v = df.iloc[r, c]
            cell.text = f"{v:.4f}" if isinstance(v, float) else str(v)
            cell.text_frame.paragraphs[0].font.size = Pt(10)
    s.notes_slide.notes_text_frame.text = notes
    return s


def fmt(agg, plat, arch):
    r = agg[(agg["Platform"] == plat) & (agg["Architecture"] == arch)]
    if r.empty:
        return None
    r = r.iloc[0]
    return f"{r['median_R2']:.3f} median (all-seed {r['mean_R2']:.3f}±{r['sd_R2']:.3f}; {r['converged']} converged)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_root", default=os.environ.get("RUN_ROOT", "/data/nfs/larry/runs_time/56_dims_reditts"))
    ap.add_argument("--out", default=os.environ.get("OUT", "/home/larry/56_dims_reditts/plots_regime_moe"))
    ap.add_argument("--pptx", default=None)
    ap.add_argument("--title", default="Regime C + Regime MoE — consensus discourse-quality prediction")
    ap.add_argument("--only_moe", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pptx_path = args.pptx or os.path.join(args.out, "Regime_MoE_summary.pptx")

    runs = P.DEFAULT_RUNS
    if args.only_moe:
        runs = [r for r in runs if r[1] == "M"]
    df = P.collect(args.runs_root, runs)
    if df.empty:
        raise SystemExit("no runs found — check --runs_root")
    agg = P.aggregate(df)

    # ensure the figures exist (regenerate if needed)
    try:
        P.fig_seed_stability(df, agg, args.out)
        P.fig_bars(agg, args.out)
        P.fig_table(agg, args.out)
    except Exception as e:
        print("figure generation warning:", e)

    # table for the slide (trim to readable columns)
    tbl = agg[["Platform", "Architecture", "seeds", "median_R2", "mean_R2", "sd_R2", "min_R2", "max_R2", "converged"]].copy()

    prs = Presentation()
    prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)

    add_title_slide(
        prs, args.title,
        "One classifier · 56 consensus variables · soft 5-bin target · Regime C (Flat Soft, Two-Part) vs Regime MoE (MMoE, CGC, PLE)",
        "Goal: compare a flat linear head, a two-part head, and three mixture-of-experts heads on the\n"
        "consensus discourse-quality target, across two platforms (Reddit 57k, Bluesky 360k) and seeds.\n"
        "Headline: gated MoE helps on the large corpus and is stable there; on the small corpus it raises\n"
        "the median but occasionally collapses; the flat head is the robust baseline; PLE adds no gain.")

    add_bullets(
        prs, "Setup",
        [("Target: 56 variables, each a soft distribution over {0, 0.25, 0.5, 0.75, 1}; per-variable softmax.", 0),
         ("Head reported score = expectation (Σ p·bin); disagreement preserved in training.", 0),
         ("Regime C: Flat Soft (primary) + Two-Part (presence×intensity ablation).", 0),
         ("Regime MoE: MMoE / CGC / PLE, tasks = 5 codebook families.", 0),
         ("Same harness: DeBERTa-v3-large, fp32 + TF32, batch 8, AdamW 2e-5, cosine, 4 epochs.", 0),
         ("Convergence criterion (a priori): final test R² > 0.5. Report median + all-seed sd.", 0)],
        "Setup talking points:\n"
        "- The consensus target keeps rater disagreement as a 5-bin distribution; the reported number is its expectation.\n"
        "- Regime C is the primary; Regime MoE is the architectural comparison.\n"
        "- Everything else is held fixed so differences are attributable to the head.\n"
        "- State the convergence criterion up front (R²>0.5) so the subsetting is not post hoc.")

    add_table(
        prs, "Aggregated results (median, all-seed sd, convergence)", tbl,
        "Walk the table:\n"
        "- Reddit: Flat Soft is seed-invariant; MMoE/CGC have higher medians but 1/3 seeds collapses.\n"
        "- Bluesky: MMoE and CGC are stable (3/3) and above the flat head.\n"
        "- PLE ≈ flat on both → progressive layering adds nothing.\n"
        "- Emphasise median + all-seed sd; the converged-subset column is supporting detail.")

    add_image(
        prs, "Seed stability (points = seeds; black = median; red = collapsed)",
        os.path.join(args.out, "01_seed_stability.png"),
        "The key slide.\n"
        "- Each dot is a seed; the black line is the median.\n"
        "- Red dots are collapsed runs (R² ≤ 0.5).\n"
        "- Reddit: Flat Soft tight; MMoE/CGC bimodal (one collapse each).\n"
        "- Bluesky: MMoE/CGC tight around ~0.67.\n"
        "- Message: the gated heads are stable on the large corpus, unstable on the small one.")

    add_image(
        prs, "Architecture comparison (median; error bar = all-seed sd)",
        os.path.join(args.out, "02_architecture_bars.png"),
        "Bars show the median; error bars are the all-seed sd (large for Reddit MoE because of the collapses).\n"
        "- Bluesky: CGC ≥ MMoE > PLE ≈ Flat.\n"
        "- Reddit: CGC/MMoE medians above Flat, but with large variance; Flat is the reliable choice.\n"
        "- PLE never wins.")

    add_bullets(
        prs, "Failure modes (the novel bit)",
        [("CGC collapse — shared-expert abandonment: task gates stop using the 4 shared experts (shared ≈0.03, private ≈0.22).", 0),
         ("MMoE collapse — backbone collapse to the mean predictor: Pearson ≈ 0, val R² → −0.69, while gate entropy stays healthy (~1.99) → not a gate collapse.", 0),
         ("Same signature as the Regime C Two-Part collapse (R² = −0.06, Pearson ≈ 0).", 0),
         ("Interpretation (hypothesis): nonlinear/gated capacity between [CLS] and the outputs can destabilise the pretrained encoder on small corpora.", 0)],
        "Failure modes:\n"
        "- Two distinct signatures — one routing-side (CGC), one encoder-side (MMoE).\n"
        "- The MMoE case is instructive: gates are healthy, so it is not expert collapse — the encoder itself collapses to a constant.\n"
        "- Flag that the mechanistic explanation is a hypothesis pending a representation-collapse diagnostic and a frozen-backbone-warmup intervention.")

    add_bullets(
        prs, "Recommendation",
        [("Large corpora (Bluesky, 360k): gated MoE is safe and better; CGC or MMoE both fine.", 0),
         ("Small corpora (Reddit, 57k): prefer the flat head, or MoE + validation-based multi-seed selection.", 0),
         ("Optional mitigation: frozen-backbone warmup / lower encoder LR to prevent the collapses.", 0),
         ("Progressive PLE (2-layer): not justified at this scale.", 0)],
        "Recommendation:\n"
        "- The decision is corpus-size dependent.\n"
        "- On small data, MoE needs a selection protocol (multi-seed) or a warmup; otherwise use the flat head.\n"
        "- PLE's progressive routing is not earning its keep here.")

    add_bullets(
        prs, "Caveats",
        [("Bluesky Flat Soft and PLE are single-seed (0.6591 / 0.6593) — the Bluesky MoE>flat margin is provisional.", 0),
         ("Reddit Flat Soft has 2 seeds; report median and all-seed sd, not the converged subset alone.", 0),
         ("Consensus-regime R² only — not comparable to per-labeller R².", 0),
         ("Mechanism is a hypothesis; confirm with a representation-collapse diagnostic + warmup intervention.", 0)],
        "Caveats to state explicitly:\n"
        "- The single-seed Bluesky flat baseline is the main limitation; multi-seed baselines are planned.\n"
        "- Keep the consensus-vs-per-labeller R² distinction.\n"
        "- Do not overclaim the mechanism.")

    prs.save(pptx_path)
    print("saved", pptx_path)


if __name__ == "__main__":
    main()
