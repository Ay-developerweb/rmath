---
title: Matrix, N-D and Tensor benchmarks
---

# Matrix, N-D and Tensor benchmarks

Heavy `Array` and `Tensor` workloads from finance, engineering, data analysis and machine learning, measured for **speed and peak memory**, against NumPy, SciPy and JAX. The [Vector / element-wise benchmarks](/benchmarks) are on their own page.

**Machine:** Intel Core i5-8365U (4 cores, 8 threads) laptop, 8 logical CPUs, Linux-7.2.15-200.fc44.x86_64-x86_64, Python 3.14.10, NumPy 2.5.5, SciPy 1.18.1, JAX 0.12.2 (CPU), default thread pools, the rmath 0.2.0 release wheel. Every case ran in 2 separate full runs and the table shows the mean of those runs. Results on a machine with a different core count will differ.

## Summary

- **40 cases.** rmath is faster on **26**, ties on **2** and slower on **12** (±5 % counts as a tie). Geometric mean against NumPy/SciPy: **1.47×**.
- **Numerics agree on every case** (relative error column).
- **Memory:** rmath peaks lower on 12 cases and higher on 17. Reductions along an axis and fused statistics allocate almost nothing; operations that return a new array (transpose, pooling, point-cloud transforms, cosine similarity) peak at roughly twice the NumPy footprint.
- **Tensor autodiff is the weak spot:** 4 training-style cases, rmath is 2.63× slower than JAX's compiled gradients (a compiler fuses the whole graph; rmath runs op by op). Details below.

## At a glance

Bars are log-scale; the line marks 1× (parity); right of it rmath is faster.

<div class="bm-chart">
<div class="bm-group">Finance</div>
<div class="bm-row"><span class="bm-name">Covariance matrix of returns</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:38.9%"></span></span><span class="bm-val">1.47×</span></div>
<div class="bm-row"><span class="bm-name">Correlation matrix of returns</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-tie" style="width:33.5%"></span></span><span class="bm-val">1.01×</span></div>
<div class="bm-row"><span class="bm-name">Variance of 20k portfolios  wSw'</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:37.8%"></span></span><span class="bm-val">1.36×</span></div>
<div class="bm-row"><span class="bm-name">Correlated Monte-Carlo + VaR(5%)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:35.1%"></span></span><span class="bm-val">1.13×</span></div>
<div class="bm-row"><span class="bm-name">Min-variance weights  solve(S, mu)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:26.5%"></span></span><span class="bm-val">0.62×</span></div>
<div class="bm-row"><span class="bm-name">PCA of covariance (eigh)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:30.2%"></span></span><span class="bm-val">0.81×</span></div>
<div class="bm-row"><span class="bm-name">OLS via normal equations</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:29.2%"></span></span><span class="bm-val">0.75×</span></div>
<div class="bm-row"><span class="bm-name">Least squares via QR</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:36.1%"></span></span><span class="bm-val">1.21×</span></div>
<div class="bm-row"><span class="bm-name">Cholesky + log-determinant</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:29.3%"></span></span><span class="bm-val">0.76×</span></div>
<div class="bm-group">Engineering and signals</div>
<div class="bm-row"><span class="bm-name">Dense solve, many right-hand sides</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:28.2%"></span></span><span class="bm-val">0.70×</span></div>
<div class="bm-row"><span class="bm-name">Modal analysis (symmetric eigh)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:40.8%"></span></span><span class="bm-val">1.68×</span></div>
<div class="bm-row"><span class="bm-name">Matrix inverse</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-tie" style="width:33.9%"></span></span><span class="bm-val">1.04×</span></div>
<div class="bm-row"><span class="bm-name">FFT power spectrum</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:34.1%"></span></span><span class="bm-val">1.05×</span></div>
<div class="bm-row"><span class="bm-name">FIR filter (FFT convolution)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:38.7%"></span></span><span class="bm-val">1.45×</span></div>
<div class="bm-row"><span class="bm-name">3-D point-cloud rotation</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:35.3%"></span></span><span class="bm-val">1.15×</span></div>
<div class="bm-row"><span class="bm-name">2x2 average pooling (grid coarsening)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:38.9%"></span></span><span class="bm-val">1.47×</span></div>
<div class="bm-row"><span class="bm-name">Pairwise distances (cdist)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:29.7%"></span></span><span class="bm-val">0.78×</span></div>
<div class="bm-group">Data analysis</div>
<div class="bm-row"><span class="bm-name">Column z-score</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:44.0%"></span></span><span class="bm-val">2.08×</span></div>
<div class="bm-row"><span class="bm-name">Row sums / column means</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:40.9%"></span></span><span class="bm-val">1.69×</span></div>
<div class="bm-row"><span class="bm-name">Column standard deviation</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:47.6%"></span></span><span class="bm-val">2.68×</span></div>
<div class="bm-row"><span class="bm-name">Transpose to a new contiguous array</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:37.6%"></span></span><span class="bm-val">1.34×</span></div>
<div class="bm-row"><span class="bm-name">Global median and 95th percentile</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:43.8%"></span></span><span class="bm-val">2.06×</span></div>
<div class="bm-row"><span class="bm-name">Row-wise argmax</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:38.5%"></span></span><span class="bm-val">1.43×</span></div>
<div class="bm-row"><span class="bm-name">Cosine-similarity matrix</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:30.9%"></span></span><span class="bm-val">0.85×</span></div>
<div class="bm-group">Machine learning (2-D)</div>
<div class="bm-row"><span class="bm-name">Dense layer + ReLU</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:38.4%"></span></span><span class="bm-val">1.42×</span></div>
<div class="bm-row"><span class="bm-name">Softmax cross-entropy loss</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:58.9%"></span></span><span class="bm-val">5.84×</span></div>
<div class="bm-row"><span class="bm-name">Layer normalisation</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:46.3%"></span></span><span class="bm-val">2.46×</span></div>
<div class="bm-row"><span class="bm-name">k-means assignment step</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:42.1%"></span></span><span class="bm-val">1.83×</span></div>
<div class="bm-row"><span class="bm-name">Gelu + bias on activations</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:64.7%"></span></span><span class="bm-val">8.70×</span></div>
<div class="bm-group">3-D and N-D tensors</div>
<div class="bm-row"><span class="bm-name">Batched matmul (3-D)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:42.1%"></span></span><span class="bm-val">1.83×</span></div>
<div class="bm-row"><span class="bm-name">Self-attention  softmax(QK'/sqrt d)V</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:43.1%"></span></span><span class="bm-val">1.96×</span></div>
<div class="bm-row"><span class="bm-name">Broadcast bias + GELU on 3-D activations</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:45.5%"></span></span><span class="bm-val">2.32×</span></div>
<div class="bm-row"><span class="bm-name">Token-wise mean/std over last axis (3-D)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:46.4%"></span></span><span class="bm-val">2.47×</span></div>
<div class="bm-row"><span class="bm-name">Reduce 4-D feature maps (mean, std)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:50.4%"></span></span><span class="bm-val">3.26×</span></div>
<div class="bm-row"><span class="bm-name">ReLU + scale on 4-D tensor</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:25.0%"></span></span><span class="bm-val">0.56×</span></div>
<div class="bm-row"><span class="bm-name">Reshape + transpose of 3-D batch</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:36.8%"></span></span><span class="bm-val">1.27×</span></div>
<div class="bm-group">Tensor autodiff (training)</div>
<div class="bm-row"><span class="bm-name">MLP forward + backward (2 layers)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:20.7%"></span></span><span class="bm-val">0.42×</span></div>
<div class="bm-row"><span class="bm-name">MLP training step with Adam</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:24.1%"></span></span><span class="bm-val">0.53×</span></div>
<div class="bm-row"><span class="bm-name">Softmax classifier forward + backward</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:16.2%"></span></span><span class="bm-val">0.31×</span></div>
<div class="bm-row"><span class="bm-name">Ridge regression gradient</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:16.4%"></span></span><span class="bm-val">0.31×</span></div>
</div>

## Using rmath's own API, not NumPy's

rmath is not a NumPy clone, and the cases are written the way an rmath user would write them. The differences that shaped the benchmarks:

| Task | NumPy | rmath |
|---|---|---|
| Covariance of a T×N return matrix | `np.cov(X, rowvar=False)` | `X.covariance()` (columns are variables) |
| Correlation matrix | `np.corrcoef(X)` (rows are variables) | `rm.stats.correlation_matrix(X)` (rows are variables) |
| Reduce a 3-D tensor over its last axis | `x.mean(-1)` | reshape to 2-D, then `.mean(axis=1)` (`axis=` is 2-D only) |
| Batched `Q @ K.transpose(0,2,1)` | `Q @ K.transpose(0, 2, 1)` | `Q.matmul(K.mT)` (`.mT` swaps the last two axes; `transpose()` reverses all axes, as in NumPy) |
| Row-wise softmax on any rank | `softmax(x, -1)` | `x.softmax()` (last axis) |
| Standardise columns | `(X - X.mean(0)) / X.std(0)` | `X.normalize(X.mean(axis=0), X.std(axis=0))` |
| Gradient of a loss | `jax.grad(loss)` | `loss.backward()` then `w.grad` |
| Optimizer | `optax.adam` | `rm.Adam([w1, w2], lr=1e-3).step()` |

Every case also compares its output with the reference and records the relative error, so a faster but different answer would show up as a mismatch.

## Results

Time is the median of repeated runs after a warm-up. **Speed** is end-to-end: rmath's result is converted to a NumPy array, which is what you pay when every call feeds a NumPy, pandas or scikit-learn pipeline. **Native** excludes that conversion, which is what a chain of rmath operations pays (the conversion happens once, at the end); "same" means the conversion is under 3 % of the time, as for reductions, and "view" marks operations that only return a lazy view (transpose), where the real copy happens inside the conversion and would otherwise be hidden. **Peak memory** is the resident-set high-water mark above the post-setup baseline while the operation runs once (inputs excluded, output included), measured in a fresh process per case and library. "< 5 MB" means the operation stayed below the measurement noise floor.

### Finance

| Case | Size | rmath | Ref | Speed | Native | rmath mem | Ref mem | Memory | Error |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| Covariance matrix of returns | 100k days x 400 assets | 1.10 s | 1.62 s (numpy) | **1.47×** | same | 315 MB | 308 MB | same | 4e-16 |
| Correlation matrix of returns | 400 assets x 100k days | 1.35 s | 1.36 s (numpy) | **1.01×** | same | 313 MB | 308 MB | same | 2e-16 |
| Variance of 20k portfolios  wSw' | 20k x 500 weights, 500x500 cov | 354 ms | 482 ms (numpy) | **1.36×** | same | 157 MB | 196 MB | 1.3× less | 6e-16 |
| Correlated Monte-Carlo + VaR(5%) | 400k scenarios x 250 assets | 1.69 s | 1.91 s (numpy) | **1.13×** | same | 771 MB | 1,010 MB | 1.3× less | 5e-16 |
| Min-variance weights  solve(S, mu) | 3000 x 3000 SPD | 1.21 s | 758 ms (numpy) | **0.62×** | same | 211 MB | 72 MB | 2.9× more | 2e-15 |
| PCA of covariance (eigh) | 1000 x 1000 | 779 ms | 628 ms (numpy) | **0.81×** | same | 29 MB | 33 MB | 1.2× less | 1e-14 |
| OLS via normal equations | 200k x 200 design | 760 ms | 570 ms (numpy) | **0.75×** | same | 7 MB | < 5 MB | 1×+ more | 2e-14 |
| Least squares via QR | 100k x 100 design | 1.86 s | 2.26 s (numpy) | **1.21×** | same | 250 MB | 79 MB | 3.2× more | 3e-15 |
| Cholesky + log-determinant | 3000 x 3000 SPD | 1.87 s | 1.41 s (numpy) | **0.76×** | same | 144 MB | 140 MB | same | 0 |

### Engineering and signals

| Case | Size | rmath | Ref | Speed | Native | rmath mem | Ref mem | Memory | Error |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| Dense solve, many right-hand sides | A 2500x2500, B 2500x250 | 1.02 s | 714 ms (numpy) | **0.70×** | same | 160 MB | 62 MB | 2.6× more | 8e-16 |
| Modal analysis (symmetric eigh) | 1500 x 1500 | 1.91 s | 3.20 s (numpy) | **1.68×** | same | 55 MB | 73 MB | 1.3× less | 6e-15 |
| Matrix inverse | 2000 x 2000 | 951 ms | 987 ms (numpy) | **1.04×** | same | 127 MB | 68 MB | 1.9× more | 1e-15 |
| FFT power spectrum | 2^22 samples | 305 ms | 321 ms (numpy) | **1.05×** | same | 128 MB | 96 MB | 1.3× more | 6e-16 |
| FIR filter (FFT convolution) | 4M samples * 2001 taps | 576 ms | 833 ms (scipy) | **1.45×** | same | 279 MB | 186 MB | 1.5× more | 2e-15 |
| 3-D point-cloud rotation | 5M points x 3 | 172 ms | 197 ms (numpy) | **1.15×** | 1.80× | 232 MB | 119 MB | 2.0× more | 2e-16 |
| 2x2 average pooling (grid coarsening) | 8192 x 8192 | 1.00 s | 1.48 s (numpy) | **1.47×** | 1.56× | 747 MB | 128 MB | 5.8× more | 2e-16 |
| Pairwise distances (cdist) | 4000 x 4000 points, 3-D | 186 ms | 145 ms (numpy) | **0.78×** | 1.19× | 246 MB | 122 MB | 2.0× more | 0 |

### Data analysis

| Case | Size | rmath | Ref | Speed | Native | rmath mem | Ref mem | Memory | Error |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| Column z-score | 20k x 2000 | 814 ms | 1.70 s (numpy) | **2.08×** | 2.50× | 614 MB | 610 MB | same | 9e-15 |
| Row sums / column means | 8000 x 8000 | 133 ms | 225 ms (numpy) | **1.69×** | same | 6 MB | < 5 MB | 1×+ more | 2e-15 |
| Column standard deviation | 20k x 2000 | 134 ms | 360 ms (numpy) | **2.68×** | same | < 5 MB | 305 MB | 92.0× less | 1e-14 |
| Transpose to a new contiguous array | 8192 x 4096 | 675 ms | 906 ms (numpy) | **1.34×** | view | 258 MB | 256 MB | same | 0 |
| Global median and 95th percentile | 20M values | 780 ms | 1.61 s (numpy) | **2.06×** | same | 154 MB | 155 MB | same | 0 |
| Row-wise argmax | 10000 x 5000 | 62.2 ms | 88.7 ms (numpy) | **1.43×** | 1.49× | < 5 MB | < 5 MB | same | 0 |
| Cosine-similarity matrix | 6000 x 256 embeddings | 785 ms | 664 ms (numpy) | **0.85×** | 1.02× | 579 MB | 306 MB | 1.9× more | 1e-15 |

### Machine learning (2-D)

| Case | Size | rmath | Ref | Speed | Native | rmath mem | Ref mem | Memory | Error |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| Dense layer + ReLU | batch 8192, 1024 -> 1024 | 604 ms | 855 ms (numpy) | **1.42×** | 1.50× | 137 MB | 152 MB | 1.1× less | 0 |
| Softmax cross-entropy loss | 65536 samples x 1000 classes | 459 ms | 2.68 s (numpy) | **5.84×** | same | < 5 MB | 1,000 MB | 365.6× less | 2e-15 |
| Layer normalisation | 16384 x 1024 | 147 ms | 361 ms (numpy) | **2.46×** | 4.47× | 258 MB | 256 MB | same | 1e-15 |
| k-means assignment step | 200k points x 32-d, 256 centroids | 1.23 s | 2.26 s (numpy) | **1.83×** | same | 397 MB | 392 MB | same | 0 |
| Gelu + bias on activations | 1M x 64 | 2.31 s | 20.10 s (numpy) | **8.70×** | 11.4× | 980 MB | 1,953 MB | 2.0× less | 1e-16 |

### 3-D and N-D tensors

| Case | Size | rmath | Ref | Speed | Native | rmath mem | Ref mem | Memory | Error |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| Batched matmul (3-D) | 64 x 256x256 @ 256x256 | 96.6 ms | 177 ms (numpy) | **1.83×** | 2.25× | 71 MB | 34 MB | 2.1× more | 0 |
| Self-attention  softmax(QK'/sqrt d)V | batch 16, seq 512, d 64 | 195 ms | 382 ms (numpy) | **1.96×** | same | 73 MB | 97 MB | 1.3× less | 5e-14 |
| Broadcast bias + GELU on 3-D activations | 32 x 512 x 768 | 702 ms | 1.63 s (numpy) | **2.32×** | 2.50× | 195 MB | 384 MB | 2.0× less | 1e-16 |
| Token-wise mean/std over last axis (3-D) | 32 x 512 x 768 | 55.7 ms | 137 ms (numpy) | **2.47×** | same | < 5 MB | 96 MB | 24.3× less | 2e-15 |
| Reduce 4-D feature maps (mean, std) | 32 x 64 x 112 x 112 (25M) | 75.2 ms | 245 ms (numpy) | **3.26×** | same | < 5 MB | 196 MB | 105.6× less | 4e-20 |
| ReLU + scale on 4-D tensor | 32 x 64 x 112 x 112 | 313 ms | 176 ms (numpy) | **0.56×** | 0.83× | 394 MB | 392 MB | same | 0 |
| Reshape + transpose of 3-D batch | 64 x 512 x 512 | 153 ms | 193 ms (numpy) | **1.27×** | view | 130 MB | 128 MB | same | 0 |

### Tensor autodiff (training)

| Case | Size | rmath | Ref | Speed | Native | rmath mem | Ref mem | Memory | Error |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| MLP forward + backward (2 layers) | batch 4096, 1024-512-64 | 432 ms | 181 ms (JAX) | **0.42×** | same | 94 MB | 24 MB | 3.9× more | 1e-7 |
| MLP training step with Adam | batch 4096, 1024-512-64 | 357 ms | 188 ms (JAX) | **0.53×** | same | 93 MB | 39 MB | 2.4× more | 2e-8 |
| Softmax classifier forward + backward | batch 16384, 512 features, 100 classes | 260 ms | 79.5 ms (JAX) | **0.31×** | same | 42 MB | < 5 MB | 8×+ more | 4e-8 |
| Ridge regression gradient | 200k samples x 300 features | 267 ms | 82.9 ms (JAX) | **0.31×** | same | 11 MB | < 5 MB | 2×+ more | 6e-8 |

- *MLP forward + backward (2 layers):* Output compared: gradient norm of layer 1.  NumPy column is hand-written back-propagation.
- *MLP training step with Adam:* Output compared: loss of the first step.  Each repeat is one full step (forward, backward, update).
- *Softmax classifier forward + backward:* Output compared: gradient norm of the weight matrix.
- *Ridge regression gradient:* Loss = mean squared error + 0.01 * ||w||^2.  Output compared: gradient norm.

Hand-written NumPy back-propagation for the same models, for a fairer eager-mode comparison:

| Case | rmath | NumPy by hand | JAX (jit) |
|---|---:|---:|---:|
| MLP forward + backward (2 layers) | 432 ms | 476 ms | 181 ms |
| MLP training step with Adam | 357 ms | 596 ms | 188 ms |
| Softmax classifier forward + backward | 260 ms | 325 ms | 79.5 ms |
| Ridge regression gradient | 267 ms | 441 ms | 82.9 ms |

## Where rmath loses

Listed in the open, worst first. These are the targets for the next release.

| Case | Speed | Memory |
|---|---:|---|
| Softmax classifier forward + backward (Tensor autodiff (training)) | 0.31× | 42 MB vs < 5 MB |
| Ridge regression gradient (Tensor autodiff (training)) | 0.31× | 11 MB vs < 5 MB |
| MLP forward + backward (2 layers) (Tensor autodiff (training)) | 0.42× | 94 MB vs 24 MB |
| MLP training step with Adam (Tensor autodiff (training)) | 0.53× | 93 MB vs 39 MB |
| ReLU + scale on 4-D tensor (3-D and N-D tensors) | 0.56× | 394 MB vs 392 MB |
| Min-variance weights  solve(S, mu) (Finance) | 0.62× | 211 MB vs 72 MB |
| Dense solve, many right-hand sides (Engineering and signals) | 0.70× | 160 MB vs 62 MB |
| OLS via normal equations (Finance) | 0.75× | 7 MB vs < 5 MB |
| Cholesky + log-determinant (Finance) | 0.76× | 144 MB vs 140 MB |
| Pairwise distances (cdist) (Engineering and signals) | 0.78× | 246 MB vs 122 MB |
| PCA of covariance (eigh) (Finance) | 0.81× | 29 MB vs 33 MB |
| Cosine-similarity matrix (Data analysis) | 0.85× | 579 MB vs 306 MB |

Where rmath is slower: **Tensor autodiff (training)**: Softmax classifier forward + backward, Ridge regression gradient, MLP forward + backward (2 layers), MLP training step with Adam; **3-D and N-D tensors**: ReLU + scale on 4-D tensor; **Finance**: Min-variance weights  solve(S, mu), OLS via normal equations, Cholesky + log-determinant, PCA of covariance (eigh); **Engineering and signals**: Dense solve, many right-hand sides, Pairwise distances (cdist); **Data analysis**: Cosine-similarity matrix. Everywhere else it ties or leads; the largest leads are reductions, statistics and fused element-wise passes (softmax cross-entropy, GELU, column statistics, layer normalisation).

## Notes and limits

- **Tensor linear algebra is not differentiable yet.** `Tensor.solve`, `inv`, `cholesky` and `slogdet` return plain arrays or floats with no gradient, so a Gaussian-process style loss cannot be back-propagated through them. The Tensor cases use matmul, activations and loss functions, which are differentiable.
- **Single machine.** Results on a laptop or server with a different core count will differ. Re-run on your own hardware before drawing conclusions for it.
- **Run-to-run spread.** 12 of 40 cases changed by more than 30 % between the 2 runs, so treat their exact speed-up as approximate: Covariance matrix of returns (1.07× to 1.94×); PCA of covariance (eigh) (0.67× to 0.95×); OLS via normal equations (0.60× to 0.92×); Cholesky + log-determinant (0.65× to 0.86×); Modal analysis (symmetric eigh) (1.19× to 2.22×); 3-D point-cloud rotation (0.76× to 1.58×); Pairwise distances (cdist) (0.66× to 0.89×); Column z-score (0.92× to 3.44×); Column standard deviation (2.30× to 3.09×); Row-wise argmax (1.27× to 1.65×); Softmax cross-entropy loss (4.37× to 7.31×); Self-attention  softmax(QK'/sqrt d)V (1.67× to 2.26×). Most of the spread comes from the reference library's time, not rmath's.
- **Memory is a peak over one call**, not a profile; allocator behaviour differs by platform.
- JAX runs jit-compiled on CPU with its compile step excluded from timing and memory.

## Reproduce

```bash
pip install rmath-py numpy scipy jax
cd benchmarks/heavy
python run_matrix.py --out results.json            # about 20 to 40 minutes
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
