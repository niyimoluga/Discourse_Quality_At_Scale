# MMoE, CGC, PLE — explained simply

All three put **experts** (small MLPs) between the shared DeBERTa representation and the
per-task towers, and use **gates** (softmax) to mix them. They differ in *which experts a task
may use* and *how many layers* do the mixing.

---

## MMoE (Multi-gate Mixture-of-Experts) — Ma et al., KDD 2018

A **panel of N shared experts**. Every task reads the **whole panel**, with its own gate:

```
E_1(x) … E_N(x)                                  # shared by all tasks
g_k(x) = Softmax(W_k · x) ∈ R^N                  # task-specific weights
y_k    = tower_k( Σ_i g_{k,i}(x) · E_i(x) )
```

- **One layer**, one gate per task, **no task-specific experts**.
- Intuition: *everyone draws from the same toolbox; each task learns its own mix.*
- **+** simple, flexible, strong baseline. **−** no dedicated per-task capacity; gates can
  collapse; tasks can still interfere.

## CGC (Customized Gate Control) — Tang et al., RecSys 2020 (the PLE paper, §4.1)

Experts are split into **shared** and **task-specific**. Task k's gate selects only over
**its own experts + the shared ones**:

```
g_k(x) = Softmax(W_k · x) over [ own task-k experts ; shared experts ]
y_k    = tower_k( g_k(x) · [ ... ] )
```

- **One layer**, but **explicit separation** of shared vs task-specific knowledge.
- Intuition: *each task gets its own specialists plus the common pool.*
- **+** isolates task-specific signal. **−** separation happens too early for some tasks.

## PLE (Progressive Layered Extraction) — Tang et al., RecSys 2020 (§4.2)

**Stack CGC layers**, and the key trick: a higher layer's gate uses the **previous layer's
gated output as its query** (not the raw input) — "progressive separation":

```
g_{k,j}(x) = Softmax(W_{k,j} · g_{k,j-1}(x)) over the layer-j experts
y_k        = tower_k( g_{k,N}(x) )
```

The **shared module** in each layer selects over **all** experts (shared + all task-specific).

- **Multi-layer**, task-specific capacity grows in upper layers only.
- Intuition: *separate gradually, not all at once.*
- **+** models expert interactions; targets the **seesaw / negative transfer**. **−** data-hungry
  (the paper used ~10^8 interactions), more hyper-parameters.

---

## Side by side

| | experts | task gate selects over | layers | separates shared/specific |
|---|---|---|---|---|
| **MMoE** | all shared | all | 1 | no |
| **CGC** | shared + task-specific | own + shared | 1 | yes (early) |
| **PLE** | shared + task-specific per layer | own + shared, query = prev. layer | 2+ | yes (progressive) |

## How this maps to our project
- "Tasks" = the **5 codebook families** (reasoning / conflict / epistemic / interaction / democratic).
- "Experts" operate on the **pooled DeBERTa [CLS]** representation; towers output
  `(variables_in_family × 5)` logits → per-variable softmax over `[0, 0.25, 0.5, 0.75, 1.0]`.
- **Control logic:** if **MMoE ≈ PLE**, the progressive machinery isn't earning its keep.
  If **PLE > MMoE/CGC**, negative transfer between families is real and separation helps.

## Practical cautions (learned from Regime C)
- **Gate collapse is real** — add a load-balancing auxiliary loss and monitor gate entropy.
- **Init sensitivity is real** — base-rate-init the gates; run a seed sweep only if results are erratic.
- **Data hunger** — prefer Bluesky (360k) for the first PLE run; Reddit (57k) is the harder test.
- Borrow stability tricks if needed: **ST-MoE router z-loss**, **DeepSeekMoE** fine-grained experts +
  shared-expert isolation, **DeepSeek-V3** auxiliary-loss-free balancing.
