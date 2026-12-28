# Task 9 — Loss Functions Compared

**A M RAKESH · 192424393 · B.Tech AIDS (3rd Year)**
Department of Artificial Intelligence and Data Science
MLA0405 — Deep Learning · Assignment 1 (CO1) · Slot B · Date: 28-12-2026

Context: transformer fault prediction from telemetry (temperature, load, dissolved gases, moisture, vibration, partial discharge) into 5 classes — normal, thermal fault, arcing, insulation ageing, moisture ingress. The loss function defines what "good" means; with imbalanced data a bad loss lets the model predict "normal" almost always and miss dangerous faults.

## Mean Squared Error (MSE)
- Formula: MSE = (1/n) Σ (yᵢ − ŷᵢ)². For regression only.
- Example: true temps [80, 90, 100], predicted [75, 88, 110] → MSE = (25+4+100)/3 = **43.0 °C²**, RMSE ≈ 6.56 °C. Large errors dominate (quadratic penalty) → sensitive to sensor spikes; Huber loss is safer (10 °C error, δ=5 → 37.5 instead of 100).
- Gradient: with sigmoid output it vanishes when confidently wrong (p=0.01, y=1 → p(1−p)≈0.0099), so MSE is a poor classification loss.

## Binary Cross-Entropy (BCE)
- Formula: −[y·ln p + (1−y)·ln(1−p)], p = σ(z). Negative log-likelihood of a Bernoulli.
- Examples (y=1): p=0.99 → 0.0101; p=0.9 → 0.1054; p=0.5 → 0.6931; p=0.1 → 2.3026; p=0.01 → 4.6052.
- Gradient dL/dz = p − y: large when confidently wrong. Use for fault/no-fault screening.

## Categorical Cross-Entropy (CCE)
- Formula: −Σ yₖ ln pₖ = −ln p_true (softmax output).
- Example: p = [0.05, 0.10, 0.70 arcing, 0.10, 0.05] → CCE = −ln(0.70) = **0.3567**. Gradient per logit: pₖ − yₖ.
- Limitation: under imbalance (7000 normal vs 400 arcing of 10000), average CCE hides zero arcing recall. Fix with class weights or focal loss.

## Focal Loss
- Formula: FL(p_t) = −(1−p_t)^γ · ln p_t, γ≈2.
- γ=2: easy sample p_t=0.9 → 0.0011 (vs CE 0.1054); uncertain p_t=0.5 → 0.1733; hard fault p_t=0.1 → 1.8651 (vs CE 2.3026).
- Easy normal examples are down-weighted ~100×, so gradients concentrate on rare hard faults. Tune γ on validation; too large focuses on mislabelled outliers.

## KL Divergence
- Formula: KL(P‖Q) = Σ P(k) ln(P(k)/Q(k)) ≥ 0, asymmetric.
- Example: P=[0.7,0.3], Q=[0.5,0.5] → KL = **0.0823 nats**. Cross-entropy = H(P) + KL, so CCE is the one-hot special case.
- Use for knowledge distillation, label smoothing, VAEs.

## Recommendation
Focal loss γ=2 (tuned on validation macro-F1), or class-weighted CCE with inverse-frequency weights 0.29, 1.67, 2.50, 3.33, 5.00 for counts [7000,1200,800,600,400]. Per-class thresholds favouring arcing/thermal recall; judge by per-class recall/F1, never accuracy alone; Huber loss for any regression head; calibrate probabilities (temperature scaling) before deployment.
