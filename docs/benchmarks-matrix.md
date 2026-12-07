---
title: Matrix, N-D and Tensor benchmarks
---

# Matrix, N-D and Tensor benchmarks

Heavy `Array` and `Tensor` workloads from finance, engineering, data analysis and machine learning, measured for **speed and peak memory**, against NumPy, SciPy and JAX. The [Vector / element-wise benchmarks](/benchmarks) are on their own page.

**Machine:** 2 vCPU cloud VM, Linux-6.18.44-fc-v1252-x86_64, Python 3.13.18, NumPy 2.5.5, SciPy 1.18.1, JAX 0.12.1 (CPU), default thread pools, release wheel of rmath 0.2.0. These are small-VM numbers: on a machine with more cores the picture shifts (see the second-machine table below).

## Summary

- **40 cases.** rmath is faster on **14**, ties on **3** and slower on **23** (±5 % counts as a tie). Geometric mean against NumPy/SciPy: **0.91×**.
- **Numerics agree on every case** (relative error column).
- **Memory:** rmath peaks lower on 11 cases and higher on 19. Reductions along an axis and fused statistics allocate almost nothing; operations that return a new array (transpose, pooling, point-cloud transforms, cosine similarity) peak at roughly twice the NumPy footprint.
- **Tensor autodiff is the weak spot:** 4 training-style cases, rmath is 7.49× slower than JAX's compiled gradients (a compiler fuses the whole graph; rmath runs op by op). Details below.

## At a glance

Bars are log-scale; the line marks 1× (parity); right of it rmath is faster.

<div class="bm-chart">
<div class="bm-group">Finance</div>
<div class="bm-row"><span class="bm-name">Covariance matrix of returns</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-tie" style="width:33.5%"></span></span><span class="bm-val">1.01×</span></div>
<div class="bm-row"><span class="bm-name">Correlation matrix of returns</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:0.2%"></span></span><span class="bm-val">0.10×</span></div>
<div class="bm-row"><span class="bm-name">Variance of 20k portfolios  wSw'</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:39.4%"></span></span><span class="bm-val">1.52×</span></div>
<div class="bm-row"><span class="bm-name">Correlated Monte-Carlo + VaR(5%)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:39.9%"></span></span><span class="bm-val">1.58×</span></div>
<div class="bm-row"><span class="bm-name">Min-variance weights  solve(S, mu)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:32.5%"></span></span><span class="bm-val">0.95×</span></div>
<div class="bm-row"><span class="bm-name">PCA of covariance (eigh)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:32.5%"></span></span><span class="bm-val">0.94×</span></div>
<div class="bm-row"><span class="bm-name">OLS via normal equations</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:21.8%"></span></span><span class="bm-val">0.45×</span></div>
<div class="bm-row"><span class="bm-name">Least squares via QR</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:27.3%"></span></span><span class="bm-val">0.66×</span></div>
<div class="bm-row"><span class="bm-name">Cholesky + log-determinant</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-tie" style="width:33.0%"></span></span><span class="bm-val">0.98×</span></div>
<div class="bm-group">Engineering and signals</div>
<div class="bm-row"><span class="bm-name">Dense solve, many right-hand sides</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-tie" style="width:33.4%"></span></span><span class="bm-val">1.00×</span></div>
<div class="bm-row"><span class="bm-name">Modal analysis (symmetric eigh)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:35.1%"></span></span><span class="bm-val">1.13×</span></div>
<div class="bm-row"><span class="bm-name">Matrix inverse</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:39.1%"></span></span><span class="bm-val">1.49×</span></div>
<div class="bm-row"><span class="bm-name">FFT power spectrum</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:22.3%"></span></span><span class="bm-val">0.47×</span></div>
<div class="bm-row"><span class="bm-name">FIR filter (FFT convolution)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:22.3%"></span></span><span class="bm-val">0.47×</span></div>
<div class="bm-row"><span class="bm-name">3-D point-cloud rotation</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:18.9%"></span></span><span class="bm-val">0.37×</span></div>
<div class="bm-row"><span class="bm-name">2x2 average pooling (grid coarsening)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:28.5%"></span></span><span class="bm-val">0.72×</span></div>
<div class="bm-row"><span class="bm-name">Pairwise distances (cdist)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:26.6%"></span></span><span class="bm-val">0.63×</span></div>
<div class="bm-group">Data analysis</div>
<div class="bm-row"><span class="bm-name">Column z-score</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:29.6%"></span></span><span class="bm-val">0.77×</span></div>
<div class="bm-row"><span class="bm-name">Row sums / column means</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:43.3%"></span></span><span class="bm-val">2.00×</span></div>
<div class="bm-row"><span class="bm-name">Column standard deviation</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:44.7%"></span></span><span class="bm-val">2.20×</span></div>
<div class="bm-row"><span class="bm-name">Transpose to a new contiguous array</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:31.5%"></span></span><span class="bm-val">0.88×</span></div>
<div class="bm-row"><span class="bm-name">Global median and 95th percentile</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:26.6%"></span></span><span class="bm-val">0.63×</span></div>
<div class="bm-row"><span class="bm-name">Row-wise argmax</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:17.3%"></span></span><span class="bm-val">0.33×</span></div>
<div class="bm-row"><span class="bm-name">Cosine-similarity matrix</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:29.7%"></span></span><span class="bm-val">0.78×</span></div>
<div class="bm-group">Machine learning (2-D)</div>
<div class="bm-row"><span class="bm-name">Dense layer + ReLU</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:39.6%"></span></span><span class="bm-val">1.54×</span></div>
<div class="bm-row"><span class="bm-name">Softmax cross-entropy loss</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:37.2%"></span></span><span class="bm-val">1.31×</span></div>
<div class="bm-row"><span class="bm-name">Layer normalisation</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:44.4%"></span></span><span class="bm-val">2.14×</span></div>
<div class="bm-row"><span class="bm-name">k-means assignment step</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:36.8%"></span></span><span class="bm-val">1.27×</span></div>
<div class="bm-row"><span class="bm-name">Gelu + bias on activations</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:51.9%"></span></span><span class="bm-val">3.61×</span></div>
<div class="bm-group">3-D and N-D tensors</div>
<div class="bm-row"><span class="bm-name">Batched matmul (3-D)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:31.7%"></span></span><span class="bm-val">0.89×</span></div>
<div class="bm-row"><span class="bm-name">Self-attention  softmax(QK'/sqrt d)V</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:26.5%"></span></span><span class="bm-val">0.62×</span></div>
<div class="bm-row"><span class="bm-name">Broadcast bias + GELU on 3-D activations</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:48.7%"></span></span><span class="bm-val">2.90×</span></div>
<div class="bm-row"><span class="bm-name">Token-wise mean/std over last axis (3-D)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:40.0%"></span></span><span class="bm-val">1.59×</span></div>
<div class="bm-row"><span class="bm-name">Reduce 4-D feature maps (mean, std)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:47.4%"></span></span><span class="bm-val">2.65×</span></div>
<div class="bm-row"><span class="bm-name">ReLU + scale on 4-D tensor</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:18.8%"></span></span><span class="bm-val">0.37×</span></div>
<div class="bm-row"><span class="bm-name">Reshape + transpose of 3-D batch</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:16.4%"></span></span><span class="bm-val">0.31×</span></div>
<div class="bm-group">Tensor autodiff (training)</div>
<div class="bm-row"><span class="bm-name">MLP forward + backward (2 layers)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:9.9%"></span></span><span class="bm-val">0.20×</span></div>
<div class="bm-row"><span class="bm-name">MLP training step with Adam</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:15.8%"></span></span><span class="bm-val">0.30×</span></div>
<div class="bm-row"><span class="bm-name">Softmax classifier forward + backward</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:4.8%"></span></span><span class="bm-val">0.14×</span></div>
<div class="bm-row"><span class="bm-name">Ridge regression gradient</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:0.0%"></span></span><span class="bm-val">0.04×</span></div>
</div>

## Using rmath's own API, not NumPy's

rmath is not a NumPy clone, and the cases are written the way an rmath user would write them. The differences that shaped the benchmarks:

| Task | NumPy | rmath |
|---|---|---|
| Covariance of a T×N return matrix | `np.cov(X, rowvar=False)` | `X.covariance()` (columns are variables) |
| Correlation matrix | `np.corrcoef(X)` (rows are variables) | `rm.stats.correlation_matrix(X)` (rows are variables) |
| Reduce a 3-D tensor over its last axis | `x.mean(-1)` | reshape to 2-D, then `.mean(axis=1)` (`axis=` is 2-D only) |
| Batched `Q @ K.transpose(0,2,1)` | `Q @ K.transpose(0, 2, 1)` | `Q.matmul(K.transpose())` (3-D `transpose()` swaps the last two axes) |
| Row-wise softmax on any rank | `softmax(x, -1)` | `x.softmax()` (last axis) |
| Standardise columns | `(X - X.mean(0)) / X.std(0)` | `X.normalize(X.mean(axis=0), X.std(axis=0))` |
| Gradient of a loss | `jax.grad(loss)` | `loss.backward()` then `w.grad` |
| Optimizer | `optax.adam` | `rm.Adam([w1, w2], lr=1e-3).step()` |

Every case also compares its output with the reference and records the relative error, so a faster but different answer would show up as a mismatch.

## Results

Time is the median of repeated runs after a warm-up. **Peak memory** is the resident-set high-water mark above the post-setup baseline while the operation runs once (inputs excluded, output included), measured in a fresh process per case and library. "< 5 MB" means the operation stayed below the measurement noise floor.

### Finance

| Case | Size | rmath | Ref | Speed | rmath mem | Ref mem | Memory | Error |
|---|---|---:|---:|---:|---:|---:|---|---:|
| Covariance matrix of returns | 100k days x 400 assets | 486 ms | 491 ms (numpy) | **1.01×** | 310 MB | 308 MB | same | 3e-16 |
| Correlation matrix of returns | 400 assets x 100k days | 4.96 s | 503 ms (numpy) | **0.10×** | < 5 MB | 308 MB | 83.2× less | 3e-16 |
| Variance of 20k portfolios  wSw' | 20k x 500 weights, 500x500 cov | 145 ms | 219 ms (numpy) | **1.52×** | 154 MB | 76 MB | 2.0× more | 7e-16 |
| Correlated Monte-Carlo + VaR(5%) | 400k scenarios x 250 assets | 716 ms | 1.13 s (numpy) | **1.58×** | 767 MB | 765 MB | same | 4e-16 |
| Min-variance weights  solve(S, mu) | 3000 x 3000 SPD | 406 ms | 384 ms (numpy) | **0.95×** | 216 MB | 69 MB | 3.1× more | 2e-15 |
| PCA of covariance (eigh) | 1000 x 1000 | 175 ms | 165 ms (numpy) | **0.94×** | 20 MB | 25 MB | 1.2× less | 8e-15 |
| OLS via normal equations | 200k x 200 design | 500 ms | 226 ms (numpy) | **0.45×** | 306 MB | < 5 MB | 61×+ more | 2e-14 |
| Least squares via QR | 100k x 100 design | 820 ms | 541 ms (numpy) | **0.66×** | 300 MB | 78 MB | 3.8× more | 2e-14 |
| Cholesky + log-determinant | 3000 x 3000 SPD | 649 ms | 636 ms (numpy) | **0.98×** | 148 MB | 138 MB | same | 6e-17 |

### Engineering and signals

| Case | Size | rmath | Ref | Speed | rmath mem | Ref mem | Memory | Error |
|---|---|---:|---:|---:|---:|---:|---|---:|
| Dense solve, many right-hand sides | A 2500x2500, B 2500x250 | 283 ms | 284 ms (numpy) | **1.00×** | 97 MB | 6 MB | 15.3× more | 8e-16 |
| Modal analysis (symmetric eigh) | 1500 x 1500 | 594 ms | 672 ms (numpy) | **1.13×** | 42 MB | 55 MB | 1.3× less | 5e-15 |
| Matrix inverse | 2000 x 2000 | 299 ms | 444 ms (numpy) | **1.49×** | 96 MB | 33 MB | 2.9× more | 1e-15 |
| FFT power spectrum | 2^22 samples | 125 ms | 58.3 ms (numpy) | **0.47×** | 185 MB | 96 MB | 1.9× more | 6e-16 |
| FIR filter (FFT convolution) | 4M samples * 2001 taps | 291 ms | 136 ms (scipy) | **0.47×** | 369 MB | 187 MB | 2.0× more | 1e-15 |
| 3-D point-cloud rotation | 5M points x 3 | 68.4 ms | 25.2 ms (numpy) | **0.37×** | 230 MB | 115 MB | 2.0× more | 0 |
| 2x2 average pooling (grid coarsening) | 8192 x 8192 | 605 ms | 433 ms (numpy) | **0.72×** | 770 MB | 128 MB | 6.0× more | 2e-16 |
| Pairwise distances (cdist) | 4000 x 4000 points, 3-D | 61.9 ms | 38.9 ms (numpy) | **0.63×** | 245 MB | 122 MB | 2.0× more | 0 |

### Data analysis

| Case | Size | rmath | Ref | Speed | rmath mem | Ref mem | Memory | Error |
|---|---|---:|---:|---:|---:|---:|---|---:|
| Column z-score | 20k x 2000 | 381 ms | 295 ms (numpy) | **0.77×** | 612 MB | 610 MB | same | 3e-9 |
| Row sums / column means | 8000 x 8000 | 41.3 ms | 82.5 ms (numpy) | **2.00×** | < 5 MB | < 5 MB | same | 2e-15 |
| Column standard deviation | 20k x 2000 | 78.7 ms | 173 ms (numpy) | **2.20×** | < 5 MB | 305 MB | 306.3× less | 1e-8 |
| Transpose to a new contiguous array | 8192 x 4096 | 895 ms | 791 ms (numpy) | **0.88×** | 512 MB | 256 MB | 2.0× more | 0 |
| Global median and 95th percentile | 20M values | 644 ms | 405 ms (numpy) | **0.63×** | 155 MB | 155 MB | same | 0 |
| Row-wise argmax | 10000 x 5000 | 95.7 ms | 31.6 ms (numpy) | **0.33×** | < 5 MB | < 5 MB | same | 0 |
| Cosine-similarity matrix | 6000 x 256 embeddings | 332 ms | 258 ms (numpy) | **0.78×** | 575 MB | 300 MB | 1.9× more | 1e-15 |

### Machine learning (2-D)

| Case | Size | rmath | Ref | Speed | rmath mem | Ref mem | Memory | Error |
|---|---|---:|---:|---:|---:|---:|---|---:|
| Dense layer + ReLU | batch 8192, 1024 -> 1024 | 244 ms | 375 ms (numpy) | **1.54×** | 130 MB | 145 MB | 1.1× less | 0 |
| Softmax cross-entropy loss | 65536 samples x 1000 classes | 244 ms | 319 ms (numpy) | **1.31×** | < 5 MB | 1,000 MB | 862.3× less | 2e-15 |
| Layer normalisation | 16384 x 1024 | 66.8 ms | 143 ms (numpy) | **2.14×** | 257 MB | 256 MB | same | 1e-15 |
| k-means assignment step | 200k points x 32-d, 256 centroids | 440 ms | 560 ms (numpy) | **1.27×** | 392 MB | 392 MB | same | 0 |
| Gelu + bias on activations | 1M x 64 | 1.00 s | 3.62 s (numpy) | **3.61×** | 978 MB | 1,954 MB | 2.0× less | 1e-16 |

### 3-D and N-D tensors

| Case | Size | rmath | Ref | Speed | rmath mem | Ref mem | Memory | Error |
|---|---|---:|---:|---:|---:|---:|---|---:|
| Batched matmul (3-D) | 64 x 256x256 @ 256x256 | 52.7 ms | 46.9 ms (numpy) | **0.89×** | 34 MB | 33 MB | same | 0 |
| Self-attention  softmax(QK'/sqrt d)V | batch 16, seq 512, d 64 | 88.4 ms | 55.2 ms (numpy) | **0.62×** | 66 MB | 97 MB | 1.5× less | 5e-14 |
| Broadcast bias + GELU on 3-D activations | 32 x 512 x 768 | 266 ms | 772 ms (numpy) | **2.90×** | 193 MB | 384 MB | 2.0× less | 1e-16 |
| Token-wise mean/std over last axis (3-D) | 32 x 512 x 768 | 36.8 ms | 58.4 ms (numpy) | **1.59×** | < 5 MB | 96 MB | 49.3× less | 9e-9 |
| Reduce 4-D feature maps (mean, std) | 32 x 64 x 112 x 112 (25M) | 30.1 ms | 79.7 ms (numpy) | **2.65×** | < 5 MB | 196 MB | 226.9× less | 2e-20 |
| ReLU + scale on 4-D tensor | 32 x 64 x 112 x 112 | 150 ms | 54.7 ms (numpy) | **0.37×** | 393 MB | 197 MB | 2.0× more | 0 |
| Reshape + transpose of 3-D batch | 64 x 512 x 512 | 209 ms | 65.0 ms (numpy) | **0.31×** | 256 MB | 128 MB | 2.0× more | 0 |

### Tensor autodiff (training)

| Case | Size | rmath | Ref | Speed | rmath mem | Ref mem | Memory | Error |
|---|---|---:|---:|---:|---:|---:|---|---:|
| MLP forward + backward (2 layers) | batch 4096, 1024-512-64 | 210 ms | 41.5 ms (JAX) | **0.20×** | 87 MB | 16 MB | 5.4× more | 1e-7 |
| MLP training step with Adam | batch 4096, 1024-512-64 | 169 ms | 50.2 ms (JAX) | **0.30×** | 95 MB | 24 MB | 4.0× more | 2e-8 |
| Softmax classifier forward + backward | batch 16384, 512 features, 100 classes | 207 ms | 28.8 ms (JAX) | **0.14×** | 91 MB | < 5 MB | 18×+ more | 4e-8 |
| Ridge regression gradient | 200k samples x 300 features | 620 ms | 24.1 ms (JAX) | **0.04×** | 465 MB | < 5 MB | 93×+ more | 6e-8 |

- *MLP forward + backward (2 layers):* Output compared: gradient norm of layer 1.  NumPy column is hand-written back-propagation.
- *MLP training step with Adam:* Output compared: loss of the first step.  Each repeat is one full step (forward, backward, update).
- *Softmax classifier forward + backward:* Output compared: gradient norm of the weight matrix.
- *Ridge regression gradient:* Loss = mean squared error + 0.01 * ||w||^2.  Output compared: gradient norm.

Hand-written NumPy back-propagation for the same models, for a fairer eager-mode comparison:

| Case | rmath | NumPy by hand | JAX (jit) |
|---|---:|---:|---:|
| MLP forward + backward (2 layers) | 210 ms | 179 ms | 41.5 ms |
| MLP training step with Adam | 169 ms | 200 ms | 50.2 ms |
| Softmax classifier forward + backward | 207 ms | 92.3 ms | 28.8 ms |
| Ridge regression gradient | 620 ms | 222 ms | 24.1 ms |

## A second machine: 8-thread Windows laptop

The same suite on 8 logical CPUs, Windows-11, Python 3.13.5, NumPy 2.5.2, SciPy 1.18.1 (speed only: that run predates cross-platform memory measurement). The speed-up is rmath relative to the reference, so above 1× rmath is faster.

On this machine rmath is faster on **22**, ties on **1** and is slower on **17** of 40 cases (geometric mean 1.20× against NumPy/SciPy, versus 0.91× on the 2-core VM). More cores help rmath on `solve`, `inv`, pooling and reductions. Correlation matrix, OLS normal equations, point-cloud multiply, 3-D transpose and batched matmul stay slower, and Tensor autodiff is slower than JAX on both machines.

| Case | 2-core Linux VM | 8-thread Windows laptop |
|---|---:|---:|
| Covariance matrix of returns | 1.01× | 1.10× |
| Correlation matrix of returns | 0.10× | 0.13× |
| Variance of 20k portfolios  wSw' | 1.52× | 1.27× |
| Correlated Monte-Carlo + VaR(5%) | 1.58× | 0.90× |
| Min-variance weights  solve(S, mu) | 0.95× | 0.75× |
| PCA of covariance (eigh) | 0.94× | 1.16× |
| OLS via normal equations | 0.45× | 0.22× |
| Least squares via QR | 0.66× | 0.64× |
| Cholesky + log-determinant | 0.98× | 0.99× |
| Dense solve, many right-hand sides | 1.00× | 1.22× |
| Modal analysis (symmetric eigh) | 1.13× | 1.12× |
| Matrix inverse | 1.49× | 1.15× |
| FFT power spectrum | 0.47× | 0.79× |
| FIR filter (FFT convolution) | 0.47× | 0.86× |
| 3-D point-cloud rotation | 0.37× | 0.42× |
| 2x2 average pooling (grid coarsening) | 0.72× | 1.19× |
| Pairwise distances (cdist) | 0.63× | 0.94× |
| Column z-score | 0.77× | 1.33× |
| Row sums / column means | 2.00× | 2.86× |
| Column standard deviation | 2.20× | 4.26× |
| Transpose to a new contiguous array | 0.88× | 1.10× |
| Global median and 95th percentile | 0.63× | 0.77× |
| Row-wise argmax | 0.33× | 1.89× |
| Cosine-similarity matrix | 0.78× | 1.24× |
| Dense layer + ReLU | 1.54× | 1.72× |
| Softmax cross-entropy loss | 1.31× | 7.02× |
| Layer normalisation | 2.14× | 1.75× |
| k-means assignment step | 1.27× | 1.58× |
| Gelu + bias on activations | 3.61× | 4.98× |
| Batched matmul (3-D) | 0.89× | 0.39× |
| Self-attention  softmax(QK'/sqrt d)V | 0.62× | 1.35× |
| Broadcast bias + GELU on 3-D activations | 2.90× | 2.55× |
| Token-wise mean/std over last axis (3-D) | 1.59× | 4.53× |
| Reduce 4-D feature maps (mean, std) | 2.65× | 9.51× |
| ReLU + scale on 4-D tensor | 0.37× | 0.88× |
| Reshape + transpose of 3-D batch | 0.31× | 0.26× |
| MLP forward + backward (2 layers) | 0.20× | 0.41× |
| MLP training step with Adam | 0.30× | 0.39× |
| Softmax classifier forward + backward | 0.14× | 0.15× |
| Ridge regression gradient | 0.04× | 0.02× |

## Where rmath loses

Listed in the open, worst first. These are the targets for the next release.

| Case | Speed | Memory |
|---|---:|---|
| Ridge regression gradient (Tensor autodiff (training)) | 0.04× | 465 MB vs < 5 MB |
| Correlation matrix of returns (Finance) | 0.10× | < 5 MB vs 308 MB |
| Softmax classifier forward + backward (Tensor autodiff (training)) | 0.14× | 91 MB vs < 5 MB |
| MLP forward + backward (2 layers) (Tensor autodiff (training)) | 0.20× | 87 MB vs 16 MB |
| MLP training step with Adam (Tensor autodiff (training)) | 0.30× | 95 MB vs 24 MB |
| Reshape + transpose of 3-D batch (3-D and N-D tensors) | 0.31× | 256 MB vs 128 MB |
| Row-wise argmax (Data analysis) | 0.33× | < 5 MB vs < 5 MB |
| ReLU + scale on 4-D tensor (3-D and N-D tensors) | 0.37× | 393 MB vs 197 MB |
| 3-D point-cloud rotation (Engineering and signals) | 0.37× | 230 MB vs 115 MB |
| OLS via normal equations (Finance) | 0.45× | 306 MB vs < 5 MB |
| FFT power spectrum (Engineering and signals) | 0.47× | 185 MB vs 96 MB |
| FIR filter (FFT convolution) (Engineering and signals) | 0.47× | 369 MB vs 187 MB |
| Self-attention  softmax(QK'/sqrt d)V (3-D and N-D tensors) | 0.62× | 66 MB vs 97 MB |
| Global median and 95th percentile (Data analysis) | 0.63× | 155 MB vs 155 MB |
| Pairwise distances (cdist) (Engineering and signals) | 0.63× | 245 MB vs 122 MB |
| Least squares via QR (Finance) | 0.66× | 300 MB vs 78 MB |
| 2x2 average pooling (grid coarsening) (Engineering and signals) | 0.72× | 770 MB vs 128 MB |
| Column z-score (Data analysis) | 0.77× | 612 MB vs 610 MB |
| Cosine-similarity matrix (Data analysis) | 0.78× | 575 MB vs 300 MB |
| Transpose to a new contiguous array (Data analysis) | 0.88× | 512 MB vs 256 MB |
| Batched matmul (3-D) (3-D and N-D tensors) | 0.89× | 34 MB vs 33 MB |
| PCA of covariance (eigh) (Finance) | 0.94× | 20 MB vs 25 MB |
| Min-variance weights  solve(S, mu) (Finance) | 0.95× | 216 MB vs 69 MB |

The pattern: rmath leads where the work is a reduction, a statistic or a fused element-wise pass, and where it calls into its own factorisation kernels at large sizes. It trails NumPy on memory-bound copies (transpose, pooling, point-cloud multiply), FFT and FFT-based convolution, the correlation matrix, and normal-equation style `XᵀX` products. Tensor autodiff trails JAX by a wide margin.

## Notes and limits

- **Tensor linear algebra is not differentiable yet.** `Tensor.solve`, `inv`, `cholesky` and `slogdet` return plain arrays or floats with no gradient, so a Gaussian-process style loss cannot be back-propagated through them. The Tensor cases use matmul, activations and loss functions, which are differentiable.
- **Single machine, 2 cores.** Results on a laptop or server with more cores will differ: a run of the Vector suite on an 8-thread Windows laptop shows larger rmath leads on element-wise and reduction work than this VM does. Re-run on your own hardware before drawing conclusions for it.
- **Memory is a peak over one call**, not a profile; allocator behaviour differs by platform.
- JAX runs jit-compiled on CPU with its compile step excluded from timing and memory.

## Reproduce

```bash
pip install rmath-py numpy scipy jax
cd benchmarks/heavy
python run_matrix.py --out results.json            # about 10 minutes
python run_matrix.py --scale 0.05 --out smoke.json  # quick check
python make_report_matrix.py --main results.json [--second other_machine.json] --out report.md
```

<style>
.bm-chart{margin:16px 0;font-size:13px}
.bm-group{margin:18px 0 6px;font-weight:600;color:var(--vp-c-text-1)}
.bm-row{display:grid;grid-template-columns:minmax(120px,38%) 1fr 64px;align-items:center;gap:10px;padding:2px 0}
.bm-name{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:var(--vp-c-text-2)}
.bm-track{position:relative;display:block;height:10px;background:var(--vp-c-bg-soft);border-radius:5px}
.bm-bar{position:absolute;left:0;top:0;bottom:0;border-radius:5px}
.bm-mid{position:absolute;left:33.33%;top:-3px;bottom:-3px;width:1px;background:var(--vp-c-text-3);z-index:1}
.bm-win{background:#2da44e}.bm-tie{background:#8b949e}.bm-loss{background:#e8710a}
.bm-val{text-align:right;font-variant-numeric:tabular-nums;color:var(--vp-c-text-1)}
</style>
