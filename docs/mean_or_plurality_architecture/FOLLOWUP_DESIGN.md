# Follow-up design — soft-distribution ground truth (Design B)

Decision context: the supervisor wants **one classifier producing one prediction per variable
(56 outputs)**. The codebook author asked for an aggregated ground truth. We keep the
disagreement by making the **target a distribution**, not a scalar.

---

## 1. The soft target (per variable, per example)

The stored score is on the 5-point grid `{0, 0.25, 0.5, 0.75, 1}`. For variable `v` and
example `i`, take the `n_models` non-missing labeller scores and build a **5-bin histogram**:

```
p_{v,k} = count(score == grid_k) / n_models(i, v)        # sums to 1
```

Worked example (D1a): scores `[0, 0.75, 0.75, 0, 0.75]` →
```
grid     = [0,    0.25, 0.5,  0.75, 1.0]
p_D1a    = [0.4,  0.0,  0.0,  0.6,  0.0]
```

Everything the old design cared about is recoverable from `p`:
- **mean** = expectation `Σ p_k · grid_k = 0.45`
- **plurality** = argmax = `0.75`
- **disagreement** = entropy / sd = high here

So mean and plurality are **derived quantities**, not competing targets — and ties are moot.

## 2. Design B — how it works

### Model
```
DeBERTa-v3-large
  → [CLS] (1024)
  → Linear(1024→512) → GELU → Dropout(0.1)
  → Linear(512→256)  → GELU → Dropout(0.1)
  → Linear(256→56×5)                       # 280 logits
  → reshape (B, 56, 5) → softmax(dim=-1)   # 56 distributions
```
One classifier. Internally 280 logits; the **prediction** is the 56 expectations (§metrics).

### Loss
Soft cross-entropy between target `p` and predicted `y` (equals KL up to a constant):
```
L_ce = - mean_{v,i} Σ_k  p_{v,k} · log y_{v,k}
```
Optionally add an expectation term so training aligns with the primary metric:
```
ŝ_{v,i} = Σ_k grid_k · y_{v,k}                         # predicted mean
L_mse  = MSE( ŝ , mean target )
L      = L_ce + λ · L_mse                              # λ ≈ 0.5–1.0, tune on val
```
Optional ordinal term: penalise mass placed far from the target bins (respects the 0–4 scale).

### Prediction (one score per variable)
```
ŝ_v = Σ_k grid_k · y_{v,k}      # 56 continuous scores in [0,1]   ← the "one output per variable"
argmax_k y_{v,k}                # optional: plurality class
y_{v,:}                         # optional: full distribution / uncertainty
```

### PyTorch sketch
```python
GRID = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])

class SoftHead(nn.Module):
    def __init__(self, d_in=1024, n_vars=56, n_bins=5):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(d_in, 512), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(512, 256),  nn.GELU(), nn.Dropout(0.1))
        self.out = nn.Linear(256, n_vars * n_bins)
        self.n_vars, self.n_bins = n_vars, n_bins
    def forward(self, x):
        return self.out(self.trunk(x)).view(-1, self.n_vars, self.n_bins)   # logits

logits = model(cls)                       # (B,56,5)
logp   = F.log_softmax(logits, dim=-1)
loss_ce = -(target * logp).sum(-1).mean()
s_hat   = (logp.exp() * GRID).sum(-1)     # (B,56) expected scores
loss    = loss_ce + lam * F.mse_loss(s_hat, mean_target)
```

## 3. Presence / intensity structure (the codebook's two-step design)

The codebook scores in two steps: **presence** (is it there? 0/1), then **intensity** (1–4).
Note the algebra, for D1a:
```
mean = presence_rate × mean_intensity_given_present = 0.6 × 0.75 = 0.45
```

Two ways to encode this in the head:

| | flat 5-way (recommended default) | two-part presence+intensity |
|---|---|---|
| head | 56 × 5 softmax | 56 presence logits + 56 × 4 intensity logits |
| combination | — | `P(0)=1−p̂`; `P(v_k)=p̂·q̂_k` |
| loss | soft CE on the 5-bin target | BCE(presence) + soft CE(intensity) |
| pro | simple, strong baseline | mirrors how labels were generated; often better calibrated |
| con | ignores the special 0-mass | more moving parts |

**Recommendation:** ship the **flat 5-way soft distribution** as the primary model, and run
the **two-part head as an ablation**. It is a small code change and answers the author's
question directly with evidence.

**Edge case (two-part head):** when all labellers score 0 for a cell, the presence target is 0
and the **intensity target is undefined** — mask the intensity loss for those cells. Keep the
presence loss.

## 4. Metrics

Primary (same family as the per-labeller runs):
- per-variable **R² / MSE / MAE / Pearson** of `ŝ_v` against the empirical **mean**.

Secondary:
- **KL / soft-CE** of `y_{v,:}` against `p_{v,:}`;
- **argmax accuracy** vs plurality;
- **ordinal QWK** / off-by-one accuracy;
- calibration (reliability diagram).

**Fair bridge to the 5-labeller models** (this is how we honour "keep the comparison"):
- evaluate the single consensus model's `ŝ_v` against **each labeller's column** `L_{v}` →
  `R²(ŝ_v, L_v)`;
- compare with the dedicated per-labeller model's `R²(ŝ^L_v, L_v)`.
Same `y`, so the comparison is apples-to-apples, and it answers "does one consensus model
emulate labeller X as well as a dedicated model?"

**Caveat:** the aggregate R² is **not comparable** to the per-labeller R² — averaging the
target shrinks its variance, so R² rises for free. Report it as a separate regime.

## 5. Ties and `n_models < 5`

- **Ties:** not applicable to soft targets. If reporting plurality-accuracy, count any argmax
  as correct.
- **`n_models < 5`:** normalise by `n_models` (`p_k = count_k / n_models`); never impute
  missing as 0. Use `nanmean` for the mean target. Set a floor (e.g. require `n_models ≥ 3`,
  else drop the cell) and document it. Missingness is negligible (gptoss scored 99.65 %).

## 6. Recommendation summary

1. **Aggregation rule:** the soft distribution; its **expectation** is the single reported
   score (= the mean), its **argmax** is the plurality, its **entropy** is the disagreement.
2. **Structure:** flat 5-way primary; two-part presence+intensity as an ablation.
3. **Loss:** soft CE + λ·MSE on the expectation.
4. **Metrics:** R²/MSE/MAE/Pearson vs mean (primary) + KL/argmax/QWK (secondary) + per-labeller bridge.
5. **Keep** the per-labeller architecture as the comparison condition.

## 7. λ selection protocol (agreed)

Sweep **λ ∈ {0.0, 0.5, 1.0}** on the validation set; select the smallest λ that clears a
pre-registered bar, then report test results for that single λ.

- **λ = 0.0** (default): pure soft CE. Strictly proper scoring rule → recovers the conditional
  expectation `E[Y|X]`; no extra hyperparameter to justify; predicted distributions undistorted.
- **λ = 0.5**: mild guidance toward the mean.
- **λ = 1.0**: stronger push for the reported score `ŝ`.

Selection rule (state in the thesis):
1. Default to **λ = 0.0**.
2. Adopt λ = 0.5 or 1.0 only if it improves mean **val R²** by > 0.005 **and** keeps val **KL**
   within +5 % of λ = 0.
3. If λ = 0 and λ = 0.5 are within noise, keep **λ = 0** (simpler, no distribution distortion).

Notes:
- Report both loss components during the sweep: `L_ce` (order ~0.5–1) and `λ·MSE` (order ~10⁻²),
  so a nominal λ = 1.0 may still not dominate. If a genuinely "strong" arm is wanted, extend the
  grid upward (e.g. λ = 5, 10) or normalise the MSE term.
- λ is chosen on the same val set used for early stopping → mild selection bias; note it.
- If compute allows, run 2–3 seeds for the λ = 0 vs 0.5 comparison only.
- Expect small differences: CE and MSE both target the mean, so λ>0 mostly trades distributional
  calibration for a marginal R² change.
