# MLA0405 Deep Learning (Slot B) — Assignment 1, Task 12: Backpropagation and Its Variants

**Name:** A M RAKESH | **Register Number:** 192424393 | **Programme:** B.Tech AIDS (3rd Year) | **Department:** Artificial Intelligence and Data Science | **Date:** 30-12-2026

> Note: All numerical examples are illustrative teaching examples computed by hand; not real dataset measurements.

## 1. Why backpropagation?
Gradient descent needs ∂L/∂W for every weight. Backpropagation applies the chain rule backwards, reusing intermediates, so all gradients cost about one extra forward pass.

## 2. Algorithm
Forward pass (store z, a) → output delta δ=y−t (sigmoid+BCE) → hidden deltas δ⁽ˡ⁾=(δ⁽ˡ⁺¹⁾W⁽ˡ⁺¹⁾ᵀ)⊙f′(z⁽ˡ⁾) → gradients ∂L/∂W=aᵀδ → update W←W−η·∂L/∂W.

## 3. Worked gradient calculation (illustrative, same network as Task 11)
y≈0.5528, t=1, loss≈0.5928. δ_out=−0.4472. ∂L/∂W2=[−0.1207, 0], ∂L/∂b2=−0.4472. Hidden delta=[−0.2683, 0] (ReLU blocks inactive neuron). ∂L/∂W1=[[−0.1342,0],[0.0805,0]]. SGD η=0.1: W2→[0.6121,−0.4], b2→0.0947.

## 4. Batch / SGD / mini-batch
Batch: exact gradient, slow. SGD: 1 sample, noisy, fast. Mini-batch (32–256): standard compromise, GPU-friendly.

## 5. Momentum and Adam
Momentum: v←βv−ηg, W←W+v (β≈0.9). Adam: per-parameter adaptive rate using gradient mean m and squared-gradient mean v (β1=0.9, β2=0.999); first step ≈ η in gradient-sign direction (W2→≈[0.61,−0.39] at η=0.01 in the example).

## 6. Conclusion
Mini-batch + Adam (η=0.001) as default; SGD+momentum with schedule for best generalisation. Gradient-check, overfit-one-batch test, early stopping.

**References:** Rumelhart, Hinton & Williams, *Nature*, 1986; Kingma & Ba, ICLR 2015; Goodfellow et al., *Deep Learning*, 2016.
