# Regime M — PLE/MoE head on the consensus ground truth

Source read: `papers/Progressive Layered Extraction (PLE)-5-7.pdf` (Sections 4.1–4.3) and the
full PLE paper; plus `MOEs/H-PLE_...pdf` (Xue et al., 2025).

## 1. What PLE actually is (the parts that matter)

**CGC (4.1)** — one extraction layer. Experts split into *task-specific* and *shared*. Task k's
gate softmaxes over **its own experts + the shared experts**:
```
g_k(x) = w_k(x) · S_k(x),   w_k(x) = Softmax(W_k x),
S_k(x) = [E_{k,1..m_k} ; E_{s,1..m_s}]          (selected experts only)
y_k(x) = t_k( g_k(x) )
```

**PLE (4.2)** — stack extraction layers; the key "progressive" trick is that a higher layer's
gate uses the **previous layer's gated output as its query**, not the raw input:
```
g_{k,j}(x) = w_{k,j}( g_{k,j-1}(x) ) · S_{k,j}(x)
y_k(x)     = t_k( g_{k,N}(x) )
```
The **shared module's** selected matrix is *all* experts in the layer (all shared + all
task-specific) — that is what lets shared knowledge aggregate across tasks.

**Joint loss (4.3)** — `L = Σ_k λ_k L_k` with (i) masking for heterogeneous sample spaces
(Eq 9) and (ii) **dynamic task weights** `λ_k^(t) = λ_{k,0}·γ_k^t` (Eq 10).

The paper's motivation is exactly the *seesaw / negative transfer* effect — the same pattern we
observed between labellers in the original Bluesky Task C.

## 2. Mapping PLE onto the consensus target (Regime C)

Backbone unchanged: `DeBERTa-v3-large → [CLS] (1024) → PLE extraction layer(s) → per-task towers`.
Target unchanged: the **soft 5-bin distribution** per variable; per-variable `softmax` over the
grid, loss = soft CE (Regime C found λ_MSE = 0 optimal).

The only new decision: **what is a "task"?**

| task definition | #tasks | interpretability | data need | verdict |
|---|---:|---|---|---|
| **Codebook families** (reasoning / conflict / epistemic / interaction / democratic) | 5 | high | moderate | **recommended** |
| Hostility vs Deliberation | 2 | high | low | simple variant (mirrors Reddit-v1 PLE) |
| Presence vs Intensity | 2 | high | low | mirrors the codebook's two-step |
| All 56 variables | 56 | low | very high | stress test; overfit risk |
| The 5 labellers | 5 | high | — | not aligned (Regime C has no labeller output) |

Head shape: PLE over **5 family tasks**; each task tower outputs `(n_vars_in_task × 5)` logits
→ per-variable softmax → 56 distributions. (If you wanted the scalar target instead, towers
output scalars + MSE — but the soft distribution is the better-justified target.)

## 3. Will it work? Honest assessment

**Arguments for:** the 56 variables share lexical/structural signal but some are conceptually
opposed (`A3+` vs `A3−`, hostility vs deliberation). PLE explicitly separates shared vs
task-specific experts, so it is *motivated* by real negative transfer. It also yields a nice
interpretability story via **gate/expert analysis** per family.

**Arguments against (be realistic):**
- PLE is **data-hungry** — the paper used hundreds of millions of interactions. At Reddit's
  ~57k rows it may underperform; Bluesky's ~360k is more favourable. (This is the same
  data-scaling pattern that sank the Reddit twopart head.)
- The **flat soft head is already strong and calibrated** (R² 0.62/0.66, ECE 0.0036). PLE must
  beat that to justify its complexity; expect *similar or marginal* gains, not a blowout.
- **Gate collapse / routing instability** is a real risk — you already hit "MoE routing collapse"
  in the earlier Reddit 8D PLE run.

**Mitigations:**
1. **Load-balancing auxiliary loss** (GShard/Switch/DeepSeekMoE; or the router z-loss from
   ST-MoE) — add to the soft CE. Monitor **gate entropy / expert utilization** each eval.
2. **Base-rate init** for gate biases (Regime C's two-part lesson: init sensitivity is real).
3. Keep it small: **1–2 extraction layers, 4 shared + 2–4 task experts**, expert width 256.
4. Early stopping, dropout, and **≥3 seeds** — report mean ± std (as we did for the heads).

**Pragmatic expectation:** run it on **Bluesky first** (more data) with families as tasks, compare
to the flat soft head on the same split. Treat Regime M as the *MoE comparison*, not a
replacement for the primary — consistent with how Regime C already frames flat-soft as best.

## 4. Better / alternative MoE designs (and papers)

| Model | Paper | Why it's relevant |
|---|---|---|
| **MMoE** | Ma et al., KDD 2018, *Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts* | The canonical MTL-MoE baseline; PLE generalises it. Cheapest comparison. |
| **CGC** | Tang et al., RecSys 2020 (this paper, §4.1) | One-layer PLE; simpler ablation. |
| **PLE** | Tang et al., RecSys 2020 (§4.2) | Progressive routing; your Regime M. |
| **H-PLE** | Xue, Yang & Suzuki, 2025 (in your `MOEs/`) | Hierarchical PLE targeting negative transfer + **extreme label imbalance** + calibration — directly relevant to your zero-inflated targets. Best "newer" candidate to try. |
| **DeepSeekMoE** | Dai et al., 2024, *Towards Ultimate Expert Specialization* | Fine-grained expert segmentation + **shared-expert isolation**; strong routing design. |
| **Switch Transformer** | Fedus et al., 2021 | Top-1 routing + load-balancing; the routing recipe. |
| **GShard** | Lepikhin et al., 2020 | Top-2 routing + auxiliary loss. |
| **ST-MoE** | Zoph et al., 2022 | **Router z-loss** for stability; useful given your collapse history. |
| **DeepSeek-V3** | DeepSeek-AI, 2024 | **Auxiliary-loss-free** load balancing (expert bias) — avoids the aux-loss trade-off. |
| **Soft MoE** | Puigcerver et al., 2023 | Fully-differentiable sparse MoE (no discrete routing collapse). |

**If I had to pick one alternative to PLE**, it's **H-PLE** — it is the newest, explicitly targets
label imbalance (which is your dominant data pathology) and routing stability, and it is already
in your reading folder. If you want something cleaner/simpler for the thesis ablation, use
**MMoE vs CGC vs PLE** (same family, controlled).

## 5. Proposed Regime M run matrix

| id | head | tasks | platform | seeds | purpose |
|---|---|---|---|---|---|
| M0 | CGC (1 layer) | families (5) | bluesky | 42,123,2024 | simplest MoE |
| M1 | PLE (2 layers) | families (5) | bluesky | 42,123,2024 | main MoE |
| M1b | PLE | hostility/deliberation (2) | bluesky | 42 | task-granularity ablation |
| M2 | PLE | families (5) | reddit | 42,123,2024 | data-scaling check |
| — | flat soft (Regime C) | — | both | 42,2024 | baseline (already done) |

Same harness: fp32 + TF32, batch 8, AdamW 2e-5/wd 0.01, cosine, clip 1.0, log 50 / eval 500,
soft-CE target, CSV + W&B + `best_model.pt`/`checkpoint_epoch_*` on NFS.

**Metrics/plots:** same as Regime C (R²/MSE/MAE/Pearson/KL/QWK_mode/QWK_rounded) **plus**
gate-entropy and expert-utilization curves — that's the additional value PLE brings.

## 6. Recommendation

- **Yes, it can work**, and it is well-motivated, but be honest that the flat soft head is a
  tough baseline — frame Regime M as the *MoE/negative-transfer comparison*, not a replacement.
- **Tasks = codebook families (5)**, with lobility/deliberation (2) as a granularity ablation.
- Add a **load-balancing aux loss** and report **gate/expert utilization** (given your prior
  routing collapse).
- Try on **Bluesky first** (data), then Reddit.
- Run **MMoE and CGC as controls** alongside PLE (cheap, controlled), and consider **H-PLE** as
  the newer contender.
- Keep the flat soft (Regime C) as the thesis primary.
