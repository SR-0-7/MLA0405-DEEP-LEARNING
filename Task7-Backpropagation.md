# Task 7 — Backpropagation Worked Example

**A M RAKESH · 192424393 · B.Tech AIDS (3rd Year)**
Department of Artificial Intelligence and Data Science
MLA0405 — Deep Learning · Assignment 1 (CO1) · Slot B · Date: 28-12-2026

Context: transformer fault prediction from telemetry. Backpropagation = chain rule applied output→input, reusing derivatives; cost ≈ one forward pass.

## Single neuron (x=1.5, w=0.4, b=0.1, y=1, η=0.1)
- Forward: z = 0.4×1.5+0.1 = **0.7**; p = σ(0.7) = **0.6682**; BCE loss = −ln p = **0.4032**.
- Chain rule: dL/dw = (dL/dp)(dp/dz)(dz/dw); sigmoid+BCE cancellation gives dL/dz = p − y = **-0.3318**.
- Gradients: dL/dw = (p−y)·x = **-0.4977**; dL/db = **-0.3318**.
- Update: w = **0.4498**, b = **0.1332** → p = **0.6916**, loss = **0.3687** (down from 0.4032).
- Numerical gradient check (central difference, ε=1e-5): **-0.497718** vs analytic -0.497718 — match.

## Multi-neuron example
x=[1.0,0.5], W1=[[0.4,−0.2],[0.3,0.5]], b1=[0.1,−0.1], ReLU hidden, W2=[0.7,−0.4], b2=0.05, y=1.
- h_pre=[0.65,-0.05], h=[0.65,0.00], z=0.505, p=**0.6236**, loss=**0.4722**.
- dL/dz=-0.3764; dL/dW2=[-0.2446,-0.0000]; dL/dh_pre=[-0.2635,0.0000] (ReLU mask); second column of dL/dW1 is zero → dying ReLU illustration.

## Gradient flow
- Vanishing: sigmoid derivative ≤0.25, so n layers scale gradient by ≤0.25^n (5 layers → 0.000977, 10 → 9.54e-07). Fixes: ReLU, residual connections, normalization, He/Xavier init.
- Exploding: factors >1 (recurrent unrolling over telemetry windows) → divergence. Fix: gradient clipping (norm 1.0), monitor per-layer gradient norms.
- Softmax+CCE gives dL/dz_k = p_k − y_k; focal/class weights scale per-sample gradients; dropout/L2 act inside the same backward pass.
