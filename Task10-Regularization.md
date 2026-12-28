# Task 10 — Regularization for Noisy, Imbalanced Telemetry

**A M RAKESH · 192424393 · B.Tech AIDS (3rd Year)**
Department of Artificial Intelligence and Data Science
MLA0405 — Deep Learning · Assignment 1 (CO1) · Slot B · Date: 28-12-2026

Context: transformer telemetry is noisy (drift, spikes, dropouts) and imbalanced (~70% normal, few % arcing). Regularization prevents memorizing noise/unit identity instead of fault physics.

## Dropout
Randomly switch off hidden units (p≈0.3) each training step; inverted scaling by 1/(1−p). Example: activations [0.8, 0, 1.2, 0.5], p=0.3, mask drops unit 2 → scaled by 1.429 → [1.143, 0, 1.714, 0.714]. Input dropout can simulate a missing gas sensor.

## L1 / L2 Weight Regularization
Loss_total = Loss_data + λ·R(w); L2: Σw², L1: Σ|w|. Example w=[0.8,0.6,1.2], λ=0.001 → L2 penalty **0.00244**, L1 penalty **0.00260**. L2 (AdamW weight decay 1e-4–1e-2) keeps weights small/smooth; L1 drives some weights to exactly zero (feature selection/interpretability).

## Early Stopping
Monitor validation macro-F1, keep best checkpoint, stop after patience ≈10 epochs without improvement, restore best weights. Cheapest guard against memorizing rare faults; needs leakage-free validation.

## Batch / Layer Normalization
BN: x̂ = (x−μ_batch)/√(σ²_batch+ε), then γx̂+β. Example: μ=85, σ²=25, x=95 → x̂ ≈ **2.00**. Stabilizes training, mild regularization; but noisy with tiny/imbalanced batches → layer normalization (per-sample) is safer for small batches and sequence models.

## Data Augmentation
Sensor noise (temp ±1 °C, gas ±5%), channel masking, window time-shifts, load scaling — training split only, respecting fault chemistry (gas ratios define fault type; don't distort into another class). Caution with SMOTE on correlated telemetry.

## Class Weighting
w_k = N/(K·n_k). Counts [7000,1200,800,600,400], N=10000, K=5 → weights 0.29, 1.67, 2.50, 3.33, 5.00; one arcing sample ≈17× a normal sample. Alternatives: oversampling+augmentation, focal loss. Test set keeps natural distribution; judge by per-class recall/macro-F1.

## Label Smoothing
Soft targets with ε=0.1, K=5: true class 0.92, others 0.02. Example prediction p=[0.075,0.075,0.70,0.075,0.075] → smoothed CE = **0.5354** vs plain CCE 0.3567. Prevents overconfidence, improves calibration.

## Validation Strategy
Split by time and by transformer (group k-fold); fit preprocessing on training data only; tune hyperparameters/thresholds on validation; test once. Metrics: per-class recall/precision, macro-F1, confusion matrix, calibration — never accuracy alone.

## Practical Recipe
MLP 12→64→32→16→5, ReLU, BN/LN, dropout 0.3; focal loss γ=2 or class-weighted CCE + label smoothing 0.1; AdamW lr 1e-3 cosine decay, weight decay 1e-4, batch 64 class-balanced sampler; augmentation on training data only; early stopping on validation macro-F1 (patience 10); gradient clipping 1.0 for sequence variant.
