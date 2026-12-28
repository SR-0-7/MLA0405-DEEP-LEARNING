# Task 8 — Optimizers Compared

**A M RAKESH · 192424393 · B.Tech AIDS (3rd Year)**
Department of Artificial Intelligence and Data Science
MLA0405 — Deep Learning · Assignment 1 (CO1) · Slot B · Date: 28-12-2026

Context: noisy, ill-conditioned, sparse-gradient telemetry (rare acetylene/arcing channel vs frequent temperature/load). Optimizer = how gradients become weight updates.

## Methods
- **SGD**: w ← w − η·g. Simple; one global LR; zigzags in ravines; needs standardized inputs.
- **Momentum**: v = μv + ηg (μ≈0.9); w ← w − v. Velocity smooths noise, accelerates consistent directions.
- **Nesterov**: gradient evaluated at lookahead position w − μv; less overshoot.
- **AdaGrad**: G += g²; w ← w − ηg/(√G+ε). Per-parameter LR, great for sparse channels; but G only grows → LR decays to zero, stalls.
- **RMSProp**: E = ρE + (1−ρ)g² (ρ≈0.9); w ← w − ηg/(√E+ε). Decaying average fixes AdaGrad stall.
- **Adam**: m (β1=0.9) and v (β2=0.999) moving averages + bias correction; w ← w − η·m̂/(√v̂+ε). Default η≈1e-3.
- **AdamW**: Adam + decoupled weight decay w ← w − ηλw − η·m̂/(√v̂+ε); correct regularization behaviour.

## Worked example (w0=1.0, η=0.1, gradients [0.50, 0.45, 0.40, −0.20, 0.35, 0.30])
Final weights after 6 steps: SGD **0.8200**, Momentum **0.4016**, Nesterov **0.4016**, AdaGrad **0.7347**, RMSProp **0.1191**, Adam **0.4911**, AdamW **0.4866**. Momentum rides through the noisy reversed gradient; Adam steps are steady and scale-robust.

## Recommendation for telemetry
AdamW (η=1e-3, warmup + cosine decay, weight decay 1e-4, grad clip 1.0, batch 64 class-balanced) as default; SGD+Nesterov (μ=0.9, tuned η) as challenger. Judge by validation macro-F1/per-class recall, never training loss alone. Combine with focal/class-weighted loss for imbalance.
