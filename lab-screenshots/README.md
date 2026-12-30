# MLA0405 Deep Learning Laboratory — Experiment Screenshots

**Name:** A M RAKESH | **Register Number:** 192424393 | **B.Tech AIDS (3rd Year)**

Each PNG shows the experiment code (from the Colab notebook) and the actual output from running it on CPU (PyTorch 2.16.0+cpu, 2026-12-30). Images are rendered code+output screenshots (terminal-style), not GUI captures.

## Experiment 01: Tensor Operations using PyTorch

![Experiment 01](Experiment-01.png)

**Actual output:**
```
Device: cpu | PyTorch: 2.16.0+cpu
a=
 tensor([[1., 2., 3.],
        [4., 5., 6.]])
a+b=
 tensor([[2., 3., 4.],
        [5., 6., 7.]])
a*2=
 tensor([[ 2.,  4.,  6.],
        [ 8., 10., 12.]])
a-b=
 tensor([[0., 1., 2.],
        [3., 4., 5.]])
zeros tensor([[0., 0.],
        [0., 0.]])
randn shape torch.Size([3, 4])
arange tensor([0, 2, 4, 6, 8])
reshape tensor([[1., 2.],
        [3., 4.],
        [5., 6.]])
transpose
 tensor([[1., 4.],
        [2., 5.],
        [3., 6.]])
flatten tensor([1., 2., 3., 4., 5., 6.])
row0 tensor([1., 2., 3.])
col1 tensor([2., 5.])
slice tensor([[2., 3.],
        [5., 6.]])
sum 21.0 mean 3.5 max 6.0
matmul a@a.T=
 tensor([[14., 32.],
        [32., 77.]])
broadcast tensor([[11., 22., 33.],
        [14., 25., 36.]])
y= 15.0 dy/dx=2x+2= 8.0
w tensor([ 1.1103, -1.6898, -0.9890]) grad 2w tensor([ 2.2206, -3.3796, -1.9779])
```
Runtime: 0.3s

## Experiment 02: Linear Regression using PyTorch

![Experiment 02](Experiment-02.png)

**Actual output:**
```
Device: cpu | PyTorch: 2.16.0+cpu
Epoch 0 loss 6.1660
Epoch 50 loss 0.0713
Epoch 100 loss 0.0711
Epoch 150 loss 0.0711
Epoch 200 loss 0.0711
Learned weight 1.9973416328430176 bias 1.0513124465942383 (true 2, 1)
Test MSE 0.0909  R2 0.9761
```
Runtime: 3.5s

## Experiment 03: Logistic Regression using PyTorch

![Experiment 03](Experiment-03.png)

**Actual output:**
```
Device: cpu | PyTorch: 2.16.0+cpu
Epoch 0 loss 1.1924
Epoch 50 loss 0.0965
Epoch 100 loss 0.0749
Epoch 150 loss 0.0669
Epoch 200 loss 0.0628
Test accuracy 100.0%
```
Runtime: 0.1s

## Experiment 04: Simple Neural Network for MNIST Classification

![Experiment 04](Experiment-04.png)

**Actual output:**
```
Device: cpu | PyTorch: 2.16.0+cpu




Epoch 1 loss 0.5002 test acc 86.55%
Epoch 2 loss 0.3108 test acc 89.25%
Epoch 3 loss 0.2956 test acc 89.95%
Epoch 4 loss 0.2259 test acc 90.70%
Epoch 5 loss 0.1959 test acc 91.60%
```
Runtime: 17.1s

## Experiment 05: CNN for Image Classification

![Experiment 05](Experiment-05.png)

**Actual output:**
```
Device: cpu | PyTorch: 2.16.0+cpu
CNN(
  (net): Sequential(
    (0): Conv2d(1, 16, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
    (1): ReLU()
    (2): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
    (3): Conv2d(16, 32, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
    (4): ReLU()
    (5): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
    (6): Flatten(start_dim=1, end_dim=-1)
    (7): Linear(in_features=512, out_features=64, bias=True)
    (8): ReLU()
    (9): Linear(in_features=64, out_features=3, bias=True)
  )
)
Epoch 1 loss 0.6526 test acc 100.0%
Epoch 2 loss 0.1152 test acc 100.0%
Epoch 3 loss 0.0030 test acc 100.0%
Epoch 4 loss 0.0003 test acc 100.0%
Epoch 5 loss 0.0001 test acc 100.0%
Epoch 6 loss 0.0001 test acc 100.0%
Epoch 7 loss 0.0000 test acc 100.0%
Epoch 8 loss 0.0000 test acc 100.0%
Epoch 9 loss 0.0000 test acc 100.0%
Epoch 10 loss 0.0000 test acc 100.0%
Epoch 11 loss 0.0000 test acc 100.0%
Epoch 12 loss 0.0000 test acc 100.0%
Epoch 13 loss 0.0000 test acc 100.0%
Epoch 14 loss 0.0000 test acc 100.0%
Epoch 15 loss 0.0000 test acc 100.0%
```
Runtime: 1.2s

## Experiment 06: ResNet for Image Classification

![Experiment 06](Experiment-06.png)

**Actual output:**
```
Device: cpu | PyTorch: 2.16.0+cpu
Epoch 1 loss 0.6632 test acc 33.5%
Epoch 2 loss 0.4461 test acc 33.5%
Epoch 3 loss 0.2790 test acc 64.0%
Epoch 4 loss 0.1902 test acc 100.0%
Epoch 5 loss 0.1218 test acc 100.0%
Epoch 6 loss 0.0903 test acc 100.0%
Epoch 7 loss 0.0801 test acc 100.0%
Epoch 8 loss 0.0667 test acc 100.0%
Epoch 9 loss 0.0617 test acc 100.0%
Epoch 10 loss 0.0418 test acc 100.0%
Epoch 11 loss 0.0369 test acc 100.0%
Epoch 12 loss 0.0331 test acc 100.0%
Epoch 13 loss 0.0291 test acc 100.0%
Epoch 14 loss 0.0284 test acc 100.0%
Epoch 15 loss 0.0216 test acc 100.0%
```
Runtime: 8.6s

## Experiment 07: AlexNet for Image Classification

![Experiment 07](Experiment-07.png)

**Actual output:**
```
Device: cpu | PyTorch: 2.16.0+cpu
Epoch 1 loss 0.7513 test acc 100.0%
Epoch 2 loss 0.0129 test acc 100.0%
Epoch 3 loss 0.0089 test acc 100.0%
Epoch 4 loss 0.0000 test acc 100.0%
Epoch 5 loss 0.0000 test acc 100.0%
Epoch 6 loss 0.0000 test acc 100.0%
Epoch 7 loss 0.0000 test acc 100.0%
Epoch 8 loss 0.0002 test acc 100.0%
Epoch 9 loss 0.0000 test acc 100.0%
Epoch 10 loss 0.0000 test acc 100.0%
Epoch 11 loss 0.0000 test acc 100.0%
Epoch 12 loss 0.0000 test acc 100.0%
Epoch 13 loss 0.0000 test acc 100.0%
Epoch 14 loss 0.0000 test acc 100.0%
Epoch 15 loss 0.0000 test acc 100.0%
```
Runtime: 3.8s

## Experiment 08: RNN for Sequential Data Classification

![Experiment 08](Experiment-08.png)

**Actual output:**
```
Device: cpu | PyTorch: 2.16.0+cpu
Epoch 1 loss 0.6328 test acc 77.0%
Epoch 2 loss 0.5222 test acc 85.5%
Epoch 3 loss 0.2387 test acc 93.5%
Epoch 4 loss 0.1653 test acc 95.5%
Epoch 5 loss 0.0272 test acc 99.5%
Epoch 6 loss 0.1370 test acc 98.5%
Epoch 7 loss 0.0043 test acc 99.0%
Epoch 8 loss 0.0056 test acc 98.5%
Epoch 9 loss 0.0123 test acc 98.0%
Epoch 10 loss 0.0115 test acc 98.0%
Epoch 11 loss 0.0129 test acc 100.0%
Epoch 12 loss 0.0511 test acc 100.0%
Epoch 13 loss 0.0062 test acc 99.5%
Epoch 14 loss 0.0118 test acc 99.5%
Epoch 15 loss 0.0027 test acc 99.5%
Epoch 16 loss 0.0056 test acc 100.0%
Epoch 17 loss 0.0121 test acc 100.0%
Epoch 18 loss 0.0033 test acc 100.0%
Epoch 19 loss 0.0026 test acc 100.0%
Epoch 20 loss 0.0070 test acc 99.5%
```
Runtime: 0.8s

## Experiment 09: LSTM for Sequence Classification

![Experiment 09](Experiment-09.png)

**Actual output:**
```
Device: cpu | PyTorch: 2.16.0+cpu
Epoch 1 loss 0.6751 test acc 54.0%
Epoch 2 loss 0.6307 test acc 84.5%
Epoch 3 loss 0.5597 test acc 83.0%
Epoch 4 loss 0.0616 test acc 100.0%
Epoch 5 loss 0.0170 test acc 99.5%
Epoch 6 loss 0.0114 test acc 100.0%
Epoch 7 loss 0.0059 test acc 100.0%
Epoch 8 loss 0.0030 test acc 99.5%
Epoch 9 loss 0.0043 test acc 100.0%
Epoch 10 loss 0.0159 test acc 99.5%
Epoch 11 loss 0.0039 test acc 100.0%
Epoch 12 loss 0.0032 test acc 100.0%
Epoch 13 loss 0.0019 test acc 100.0%
Epoch 14 loss 0.0013 test acc 100.0%
Epoch 15 loss 0.0019 test acc 100.0%
Epoch 16 loss 0.0013 test acc 100.0%
Epoch 17 loss 0.0016 test acc 100.0%
Epoch 18 loss 0.0008 test acc 100.0%
Epoch 19 loss 0.0008 test acc 100.0%
Epoch 20 loss 0.0009 test acc 100.0%
```
Runtime: 0.6s

## Experiment 10: GRU for Sequence Prediction

![Experiment 10](Experiment-10.png)

**Actual output:**
```
Device: cpu | PyTorch: 2.16.0+cpu
Epoch 15 test MSE 0.00009
Epoch 30 test MSE 0.00003
Epoch 45 test MSE 0.00000
Epoch 60 test MSE 0.00000
Sample true [0.9881821870803833, 0.9935259222984314, 0.9972773790359497, 0.9994298815727234, 0.9999803304672241]
Sample pred [0.9869697093963623, 0.9923622012138367, 0.9962251782417297, 0.9985506534576416, 0.9993313550949097]
```
Runtime: 5.1s

## Experiment 11: Autoencoder for Image Reconstruction

![Experiment 11](Experiment-11.png)

**Actual output:**
```
Device: cpu | PyTorch: 2.16.0+cpu
Epoch 10 test reconstruction MSE 0.00354
Epoch 20 test reconstruction MSE 0.00335
Epoch 30 test reconstruction MSE 0.00334
```
Runtime: 0.5s

## Experiment 12: VAE for Latent Representation Learning

![Experiment 12](Experiment-12.png)

**Actual output:**
```
Device: cpu | PyTorch: 2.16.0+cpu
Epoch 10 loss 93.98 recon 86.58 KL 7.40
Epoch 20 loss 92.52 recon 87.09 KL 5.43
Epoch 30 loss 91.70 recon 87.01 KL 4.69
Generated samples shape torch.Size([5, 256]) range 0.03707119822502136 0.8769025802612305
```
Runtime: 0.7s

## Experiment 13: GAN for Image Generation

![Experiment 13](Experiment-13.png)

**Actual output:**
```
Device: cpu | PyTorch: 2.16.0+cpu
Epoch 10 D loss 0.794 G loss 1.309
Epoch 20 D loss 0.545 G loss 1.743
Epoch 30 D loss 0.420 G loss 1.969
Epoch 40 D loss 0.258 G loss 2.265
Epoch 50 D loss 0.284 G loss 2.245
Generated shape torch.Size([5, 256])
```
Runtime: 1.4s

## Experiment 14: Deep Q-Network (DQN) for Reinforcement Learning

![Experiment 14](Experiment-14.png)

**Actual output:**
```
Device: cpu | PyTorch: 2.16.0+cpu
Episode 100 reward 0.0
Episode 200 reward 1.0
Episode 300 reward 3.0
Greedy path: [(0, 0), (1, 0), (2, 0), (3, 0), (3, 1), (3, 2), (3, 3), (3, 4), (4, 4)]
```
Runtime: 10.4s

## Experiment 15: Policy Gradient Method for Reinforcement Learning

![Experiment 15](Experiment-15.png)

**Actual output:**
```
Device: cpu | PyTorch: 2.16.0+cpu
Episode 100 steps 16 reward -5.0
Episode 200 steps 8 reward 3.0
Episode 300 steps 8 reward 3.0
Episode 400 steps 8 reward 3.0
Episode 500 steps 8 reward 3.0
Greedy path: [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (3, 2), (3, 3), (3, 4), (4, 4)]
```
Runtime: 4.2s

## Experiment 16: Transformer for Sequential Data Prediction

![Experiment 16](Experiment-16.png)

**Actual output:**
```
Device: cpu | PyTorch: 2.16.0+cpu
Epoch 20 test MSE 0.00037
Epoch 40 test MSE 0.00053
Epoch 60 test MSE 0.00007
```
Runtime: 15.4s

## Experiment 17: Vision Transformer (ViT) for Image Classification

![Experiment 17](Experiment-17.png)

**Actual output:**
```
Device: cpu | PyTorch: 2.16.0+cpu
Epoch 1 loss 0.7837 test acc 100.0%
Epoch 2 loss 0.0494 test acc 100.0%
Epoch 3 loss 0.0125 test acc 100.0%
Epoch 4 loss 0.0053 test acc 100.0%
Epoch 5 loss 0.0037 test acc 100.0%
Epoch 6 loss 0.0030 test acc 100.0%
Epoch 7 loss 0.0028 test acc 100.0%
Epoch 8 loss 0.0025 test acc 100.0%
Epoch 9 loss 0.0024 test acc 100.0%
Epoch 10 loss 0.0021 test acc 100.0%
Epoch 11 loss 0.0019 test acc 100.0%
Epoch 12 loss 0.0018 test acc 100.0%
Epoch 13 loss 0.0017 test acc 100.0%
Epoch 14 loss 0.0015 test acc 100.0%
Epoch 15 loss 0.0015 test acc 100.0%
```
Runtime: 4.3s

## Experiment 18: BERT for Text Classification

![Experiment 18](Experiment-18.png)

**Actual output:**
```
Device: cpu | PyTorch: 2.16.0+cpu
Vocab size 21 sample tensor([ 1,  9,  9, 16, 14, 19]) 0
Epoch 1 loss 0.2352 test acc 100.0%
Epoch 2 loss 0.0035 test acc 100.0%
Epoch 3 loss 0.0012 test acc 100.0%
Epoch 4 loss 0.0008 test acc 100.0%
Epoch 5 loss 0.0006 test acc 100.0%
Epoch 6 loss 0.0005 test acc 100.0%
Epoch 7 loss 0.0004 test acc 100.0%
Epoch 8 loss 0.0004 test acc 100.0%
Epoch 9 loss 0.0003 test acc 100.0%
Epoch 10 loss 0.0003 test acc 100.0%
Epoch 11 loss 0.0003 test acc 100.0%
Epoch 12 loss 0.0003 test acc 100.0%
Epoch 13 loss 0.0003 test acc 100.0%
Epoch 14 loss 0.0003 test acc 100.0%
Epoch 15 loss 0.0003 test acc 100.0%
Epoch 16 loss 0.0003 test acc 100.0%
Epoch 17 loss 0.0003 test acc 100.0%
Epoch 18 loss 0.0002 test acc 100.0%
Epoch 19 loss 0.0002 test acc 100.0%
Epoch 20 loss 0.0002 test acc 100.0%
Epoch 21 loss 0.0002 test acc 100.0%
Epoch 22 loss 0.0002 test acc 100.0%
Epoch 23 loss 0.0002 test acc 100.0%
Epoch 24 loss 0.0002 test acc 100.0%
Epoch 25 loss 0.0002 test acc 100.0%
```
Runtime: 3.3s

## Experiment 19: Self-Supervised Learning on Unlabeled Data

![Experiment 19](Experiment-19.png)

**Actual output:**
```
Device: cpu | PyTorch: 2.16.0+cpu
Pretrain epoch 10 NT-Xent loss 2.7027
Pretrain epoch 20 NT-Xent loss 2.8404
Pretrain epoch 30 NT-Xent loss 2.7144
Linear probe test accuracy 100.0%
```
Runtime: 3.2s
