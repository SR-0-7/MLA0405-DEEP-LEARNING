# MLA0405 Deep Learning (Slot B) — Assignment 1, Task 11: MLP Structure and Architecture Construction

**Name:** A M RAKESH | **Register Number:** 192424393 | **Programme:** B.Tech AIDS (3rd Year) | **Department:** Artificial Intelligence and Data Science | **Date:** 30-12-2026

> Note: All numerical examples are illustrative teaching examples computed by hand; not real dataset measurements.

## 1. What is an MLP?
Feedforward fully-connected network: input → hidden layer(s) → output. Each neuron: z = Σwᵢxᵢ + b, a = f(z). Hidden layers learn representations, overcoming single-perceptron limits (e.g. XOR).

## 2. Neuron/layer anatomy
Layer form: z = xW + b, a = f(z). Activations: ReLU (hidden default), sigmoid (binary output), tanh, softmax (multi-class output). Non-linearity is essential — stacked linear layers collapse to one linear model.

## 3. Architecture construction
Design choices: depth (1–4 hidden layers typical), width (e.g. funnel 128→64→32), activations, regularisation (dropout, weight decay, batch norm), initialisation (He for ReLU). Illustrative architecture: 4 sensor features → 5 → 3 → 2 softmax classes.

## 4. Parameter count
Per layer: (n+1)×m. For 4→5→3→2: 25 + 18 + 8 = **51 parameters**. Doubling hidden widths (10, 6) gives 130. A 784→128 layer alone needs 100,480 parameters.

## 5. Forward pass (worked, illustrative)
x=[0.5,−0.3], W1=[[0.4,−0.2],[0.1,0.3]], b1=[0.1,−0.05], W2=[0.6,−0.4], b2=0.05.
z=[0.27,−0.24], ReLU h=[0.27,0], z_out=0.212, y=sigmoid(0.212)≈**0.5528**, BCE loss (target 1) ≈ **0.5928**. Total parameters: 9.

## 6. Conclusion
MLPs: simple, fast, universal approximators; limited for spatial/sequential structure and large inputs. Standardise inputs, count parameters, regularise, validate.

**References:** Goodfellow et al., *Deep Learning*, 2016; Bishop, *PRML*, 2006; Nielsen, *Neural Networks and Deep Learning*, 2015.
