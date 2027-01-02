---
title: Benchmarks
---

# Benchmarks

Heavy-workload measurements of rmath `Array` and `Vector` against NumPy, SciPy and plain Python, including the cases where rmath is **not** faster. Every row was produced by [`benchmarks/heavy/run_heavy.py`](https://github.com/Ay-developerweb/rmath/blob/main/benchmarks/heavy/run_heavy.py), and every row first checks that rmath returns the same answer as the reference (the last column is the largest relative error).

**Scoreboard (64 cases):** rmath is faster on **54**, within ±5 % on **4**, slower on **6**. Geometric-mean speed-up over NumPy/SciPy: **2.27×**; over plain Python: **67.5×**.

**Biggest wins over NumPy/SciPy:** skewness (16.9×); kurtosis (14.2×); pearson correlation (13.5×); gelu (tanh form) (11.9×); var (9.11×).

**Biggest gaps:** eigh (0.53×); topk(100) (0.54×); inv (0.63×); linear regression (0.85×); slogdet (0.88×). They are listed again below.

::: info How to read the numbers
**Speed-up = reference time ÷ rmath time.** 3× means rmath finished in a third of the time; 0.5× means it took twice as long. Bars are on a log scale from 0.1× to 100×; the thin line marks 1×. Green = faster, grey = tie (±5 %), orange = slower.
:::

## Test machine and method

| | |
|---|---|
| CPU | Intel64 Family 6 Model 142 Stepping 12, GenuineIntel |
| Threads | 8 logical CPUs, default thread pools for every library |
| OS / Python | Windows 11, Python 3.13.5 |
| NumPy / SciPy | 2.6.0 / 1.18.1 (BLAS: scipy-openblas 0.3.34.481.7) |
| rmath | 0.2.5, **release profile built exactly as the published wheels are** (no `target-cpu=native`; AVX2/FMA are picked at run time) |

- Inputs are created, and converted into rmath types, **outside** the timed region. Conversion cost is measured separately in the interop table.
- Each case runs once to warm up, then repeatedly (about 1.2 s of timing per library, 3 to 15 repetitions). The table shows the **median**; the garbage collector is off while timing.
- Both libraries return a new object each call, so allocation is part of the measurement for both.
- This is one run on one machine. Timings move between runs, so treat close results as ties; parallel speed-ups depend on the number of cores.

## Overview

<div class="bm-chart">
<div class="bm-group">Element-wise math</div>
<div class="bm-row"><span class="bm-name">sin</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:58.9%"></span></span><span class="bm-val">5.84×</span></div>
<div class="bm-row"><span class="bm-name">exp</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:51.2%"></span></span><span class="bm-val">3.43×</span></div>
<div class="bm-row"><span class="bm-name">log</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:55.3%"></span></span><span class="bm-val">4.58×</span></div>
<div class="bm-row"><span class="bm-name">tanh</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:56.7%"></span></span><span class="bm-val">5.03×</span></div>
<div class="bm-row"><span class="bm-name">sqrt</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:43.3%"></span></span><span class="bm-val">2.00×</span></div>
<div class="bm-row"><span class="bm-name">abs</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:39.0%"></span></span><span class="bm-val">1.48×</span></div>
<div class="bm-row"><span class="bm-name">sigmoid</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:51.7%"></span></span><span class="bm-val">3.55×</span></div>
<div class="bm-row"><span class="bm-name">gelu (tanh form)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:69.2%"></span></span><span class="bm-val">11.9×</span></div>
<div class="bm-row"><span class="bm-name">A * 2 + 1  (eager)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:40.3%"></span></span><span class="bm-val">1.62×</span></div>
<div class="bm-group">Fused chains (rmath lazy engine)</div>
<div class="bm-row"><span class="bm-name">(x*2+1)*3  (lazy)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:42.7%"></span></span><span class="bm-val">1.91×</span></div>
<div class="bm-row"><span class="bm-name">exp(sin(x*2))  (lazy)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:58.5%"></span></span><span class="bm-val">5.67×</span></div>
<div class="bm-row"><span class="bm-name">sigmoid(x*2+1)  (lazy)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:59.0%"></span></span><span class="bm-val">5.90×</span></div>
<div class="bm-group">Reductions and softmax</div>
<div class="bm-row"><span class="bm-name">sum</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:52.6%"></span></span><span class="bm-val">3.78×</span></div>
<div class="bm-row"><span class="bm-name">mean</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:50.5%"></span></span><span class="bm-val">3.27×</span></div>
<div class="bm-row"><span class="bm-name">std</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:65.2%"></span></span><span class="bm-val">9.01×</span></div>
<div class="bm-row"><span class="bm-name">var</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:65.3%"></span></span><span class="bm-val">9.11×</span></div>
<div class="bm-row"><span class="bm-name">min</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:44.5%"></span></span><span class="bm-val">2.17×</span></div>
<div class="bm-row"><span class="bm-name">max</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:43.0%"></span></span><span class="bm-val">1.95×</span></div>
<div class="bm-row"><span class="bm-name">argmax</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:43.0%"></span></span><span class="bm-val">1.94×</span></div>
<div class="bm-row"><span class="bm-name">cumsum</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:44.2%"></span></span><span class="bm-val">2.12×</span></div>
<div class="bm-row"><span class="bm-name">sum(axis=0)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:45.6%"></span></span><span class="bm-val">2.33×</span></div>
<div class="bm-row"><span class="bm-name">sum(axis=1)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:50.2%"></span></span><span class="bm-val">3.20×</span></div>
<div class="bm-row"><span class="bm-name">std(axis=0)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:56.4%"></span></span><span class="bm-val">4.93×</span></div>
<div class="bm-row"><span class="bm-name">softmax (rows)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:45.6%"></span></span><span class="bm-val">2.33×</span></div>
<div class="bm-group">Sorting, order statistics, unique</div>
<div class="bm-row"><span class="bm-name">sort</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:38.3%"></span></span><span class="bm-val">1.41×</span></div>
<div class="bm-row"><span class="bm-name">median</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:43.0%"></span></span><span class="bm-val">1.95×</span></div>
<div class="bm-row"><span class="bm-name">percentile(95)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:37.9%"></span></span><span class="bm-val">1.38×</span></div>
<div class="bm-row"><span class="bm-name">topk(100)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:24.4%"></span></span><span class="bm-val">0.54×</span></div>
<div class="bm-row"><span class="bm-name">unique (1000 distinct)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:37.9%"></span></span><span class="bm-val">1.37×</span></div>
<div class="bm-group">Masks and filtering</div>
<div class="bm-row"><span class="bm-name">x > 0.5  (mask)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:45.2%"></span></span><span class="bm-val">2.27×</span></div>
<div class="bm-row"><span class="bm-name">where(mask, x, 0)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:34.6%"></span></span><span class="bm-val">1.09×</span></div>
<div class="bm-row"><span class="bm-name">x[x > 0.5]  (filter)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:58.6%"></span></span><span class="bm-val">5.73×</span></div>
<div class="bm-row"><span class="bm-name">nonzero(x > 0.5)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:39.6%"></span></span><span class="bm-val">1.54×</span></div>
<div class="bm-group">Random number generation</div>
<div class="bm-row"><span class="bm-name">randn</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:39.2%"></span></span><span class="bm-val">1.50×</span></div>
<div class="bm-row"><span class="bm-name">uniform [0,1)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:42.7%"></span></span><span class="bm-val">1.91×</span></div>
<div class="bm-row"><span class="bm-name">permutation</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:40.7%"></span></span><span class="bm-val">1.66×</span></div>
<div class="bm-group">Matrix multiplication</div>
<div class="bm-row"><span class="bm-name">matmul 1024</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-tie" style="width:33.5%"></span></span><span class="bm-val">1.01×</span></div>
<div class="bm-row"><span class="bm-name">matmul 2048</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:31.5%"></span></span><span class="bm-val">0.88×</span></div>
<div class="bm-group">Linear algebra</div>
<div class="bm-row"><span class="bm-name">solve (8 rhs)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-tie" style="width:33.1%"></span></span><span class="bm-val">0.98×</span></div>
<div class="bm-row"><span class="bm-name">inv</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:26.7%"></span></span><span class="bm-val">0.63×</span></div>
<div class="bm-row"><span class="bm-name">cholesky</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:38.8%"></span></span><span class="bm-val">1.46×</span></div>
<div class="bm-row"><span class="bm-name">slogdet</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:31.5%"></span></span><span class="bm-val">0.88×</span></div>
<div class="bm-row"><span class="bm-name">qr</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:47.2%"></span></span><span class="bm-val">2.61×</span></div>
<div class="bm-row"><span class="bm-name">svd</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:36.3%"></span></span><span class="bm-val">1.22×</span></div>
<div class="bm-row"><span class="bm-name">eigh</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:24.2%"></span></span><span class="bm-val">0.53×</span></div>
<div class="bm-group">Statistics</div>
<div class="bm-row"><span class="bm-name">pearson correlation</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:71.0%"></span></span><span class="bm-val">13.5×</span></div>
<div class="bm-row"><span class="bm-name">linear regression</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:31.0%"></span></span><span class="bm-val">0.85×</span></div>
<div class="bm-row"><span class="bm-name">t-test (Welch)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:44.3%"></span></span><span class="bm-val">2.13×</span></div>
<div class="bm-row"><span class="bm-name">skewness</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:74.2%"></span></span><span class="bm-val">16.9×</span></div>
<div class="bm-row"><span class="bm-name">kurtosis</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:71.8%"></span></span><span class="bm-val">14.2×</span></div>
<div class="bm-row"><span class="bm-name">correlation matrix (16 vars)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:34.1%"></span></span><span class="bm-val">1.05×</span></div>
<div class="bm-row"><span class="bm-name">covariance (16 vars)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:36.9%"></span></span><span class="bm-val">1.28×</span></div>
<div class="bm-group">Vector vs NumPy and vs plain Python lists</div>
<div class="bm-row"><span class="bm-name">sin  vs numpy</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:54.8%"></span></span><span class="bm-val">4.41×</span></div>
<div class="bm-row"><span class="bm-name">sin  vs python list</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:78.9%"></span></span><span class="bm-val">23.4×</span></div>
<div class="bm-row"><span class="bm-name">sum  vs python sum()</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:72.9%"></span></span><span class="bm-val">15.4×</span></div>
<div class="bm-row"><span class="bm-name">mean+std  vs statistics</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:100.0%"></span></span><span class="bm-val">1194×</span></div>
<div class="bm-row"><span class="bm-name">sort  vs sorted()</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:77.2%"></span></span><span class="bm-val">20.7×</span></div>
<div class="bm-row"><span class="bm-name">dot  vs sum(a*b)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:100.0%"></span></span><span class="bm-val">157×</span></div>
<div class="bm-row"><span class="bm-name">dot  vs numpy</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:36.2%"></span></span><span class="bm-val">1.22×</span></div>
<div class="bm-row"><span class="bm-name">cumulative sum  vs numpy</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-tie" style="width:33.0%"></span></span><span class="bm-val">0.98×</span></div>
<div class="bm-row"><span class="bm-name">construct from list  vs numpy.array</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:58.0%"></span></span><span class="bm-val">5.49×</span></div>
<div class="bm-group">NumPy interop</div>
<div class="bm-row"><span class="bm-name">numpy -> rmath Array</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-tie" style="width:33.2%"></span></span><span class="bm-val">0.99×</span></div>
<div class="bm-row"><span class="bm-name">rmath Array -> numpy</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:34.2%"></span></span><span class="bm-val">1.06×</span></div>
<div class="bm-group">End-to-end pipeline</div>
<div class="bm-row"><span class="bm-name">standardise > filter > features > stats</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:38.2%"></span></span><span class="bm-val">1.40×</span></div>
</div>

## Results in detail

### Element-wise math

| Case | Size | rmath | Reference | Speed-up | Max rel. error |
|---|---|---:|---:|---:|---:|
| sin | 10,000,000 f64 | 25.7 ms | 150 ms (NumPy) | **5.84×** | 2e-14 |
| exp | 10,000,000 f64 | 24.5 ms | 84.3 ms (NumPy) | **3.43×** | 2e-13 |
| log | 10,000,000 f64 | 20.1 ms | 92.0 ms (NumPy) | **4.58×** | 2e-16 |
| tanh | 10,000,000 f64 | 29.2 ms | 147 ms (NumPy) | **5.03×** | 1e-13 |
| sqrt | 10,000,000 f64 | 15.7 ms | 31.3 ms (NumPy) | **2.00×** | 0 (identical) |
| abs | 10,000,000 f64 | 19.1 ms | 28.2 ms (NumPy) | **1.48×** | 0 (identical) |
| sigmoid | 10,000,000 f64 | 46.8 ms | 166 ms (NumPy) | **3.55×** | 7e-14 |
| gelu (tanh form) | 10,000,000 f64 | 57.5 ms | 686 ms (NumPy) | **11.9×** | 2e-16 |
| A * 2 + 1  (eager) | 10,000,000 f64 | 37.7 ms | 61.1 ms (NumPy) | **1.62×** | 0 (identical) |

- *gelu (tanh form)*: rmath uses the tanh approximation of GELU; the reference is the same formula in NumPy

### Fused chains (rmath lazy engine)

| Case | Size | rmath | Reference | Speed-up | Max rel. error |
|---|---|---:|---:|---:|---:|
| (x*2+1)*3  (lazy) | 10,000,000 f64 | 45.0 ms | 85.9 ms (NumPy) | **1.91×** | 0 (identical) |
| exp(sin(x*2))  (lazy) | 10,000,000 f64 | 44.9 ms | 255 ms (NumPy) | **5.67×** | 2e-13 |
| sigmoid(x*2+1)  (lazy) | 10,000,000 f64 | 43.4 ms | 256 ms (NumPy) | **5.90×** | 7e-14 |

### Reductions and softmax

| Case | Size | rmath | Reference | Speed-up | Max rel. error |
|---|---|---:|---:|---:|---:|
| sum | 10,000,000 f64 | 3.44 ms | 13.0 ms (NumPy) | **3.78×** | 5e-16 |
| mean | 10,000,000 f64 | 4.07 ms | 13.3 ms (NumPy) | **3.27×** | 6e-16 |
| std | 10,000,000 f64 | 7.53 ms | 67.9 ms (NumPy) | **9.01×** | 0 (identical) |
| var | 10,000,000 f64 | 7.39 ms | 67.3 ms (NumPy) | **9.11×** | 0 (identical) |
| min | 10,000,000 f64 | 3.89 ms | 8.42 ms (NumPy) | **2.17×** | 0 (identical) |
| max | 10,000,000 f64 | 3.35 ms | 6.55 ms (NumPy) | **1.95×** | 0 (identical) |
| argmax | 10,000,000 f64 | 4.22 ms | 8.20 ms (NumPy) | **1.94×** | 0 (identical) |
| cumsum | 10,000,000 f64 | 22.5 ms | 47.7 ms (NumPy) | **2.12×** | 9e-14 |
| sum(axis=0) | 4000x2500 f64 | 3.36 ms | 7.82 ms (NumPy) | **2.33×** | 4e-15 |
| sum(axis=1) | 4000x2500 f64 | 4.39 ms | 14.0 ms (NumPy) | **3.20×** | 1e-15 |
| std(axis=0) | 4000x2500 f64 | 14.6 ms | 71.8 ms (NumPy) | **4.93×** | 4e-15 |
| softmax (rows) | 4000x2500 f64 | 78.7 ms | 184 ms (NumPy) | **2.33×** | 7e-14 |

- *std*: rmath std is the sample std (ddof=1)

### Sorting, order statistics, unique

| Case | Size | rmath | Reference | Speed-up | Max rel. error |
|---|---|---:|---:|---:|---:|
| sort | 5,000,000 f64 | 90.6 ms | 128 ms (NumPy) | **1.41×** | 0 (identical) |
| median | 5,000,000 f64 | 38.7 ms | 75.4 ms (NumPy) | **1.95×** | 0 (identical) |
| percentile(95) | 5,000,000 f64 | 35.4 ms | 48.7 ms (NumPy) | **1.38×** | 0 (identical) |
| topk(100) | 5,000,000 f64 | 69.0 ms | 37.2 ms (NumPy) | **0.54×** | 0 (identical) |
| unique (1000 distinct) | 5,000,000 f64 | 59.0 ms | 81.0 ms (NumPy) | **1.37×** | 0 (identical) |

- *topk(100)*: NumPy: partition, then sort the k largest (values only; rmath also returns indices)

### Masks and filtering

| Case | Size | rmath | Reference | Speed-up | Max rel. error |
|---|---|---:|---:|---:|---:|
| x > 0.5  (mask) | 10,000,000 f64 | 4.35 ms | 9.89 ms (NumPy) | **2.27×** | 0 (identical) |
| where(mask, x, 0) | 10,000,000 f64 | 27.9 ms | 30.5 ms (NumPy) | **1.09×** | 0 (identical) |
| x[x > 0.5]  (filter) | 10,000,000 f64 | 13.5 ms | 77.3 ms (NumPy) | **5.73×** | 0 (identical) |
| nonzero(x > 0.5) | 10,000,000 f64 | 8.63 ms | 13.3 ms (NumPy) | **1.54×** | 0 (identical) |

### Random number generation

| Case | Size | rmath | Reference | Speed-up | Max rel. error |
|---|---|---:|---:|---:|---:|
| randn | 10,000,000 f64 | 43.0 ms | 64.7 ms (NumPy) | **1.50×** | 4e-4 |
| uniform [0,1) | 10,000,000 f64 | 28.0 ms | 53.4 ms (NumPy) | **1.91×** | 2e-4 |
| permutation | 5,000,000 | 202 ms | 336 ms (NumPy) | **1.66×** | 0 (identical) |

- *randn*: different generators: checks that the sample is ~N(0,1), not bitwise equality
- *uniform [0,1)*: different generators: checks the sample mean is ~0.5
- *permutation*: checks the result is a true permutation

### Matrix multiplication

| Case | Size | rmath | Reference | Speed-up | Max rel. error |
|---|---|---:|---:|---:|---:|
| matmul 1024 | 1024x1024 f64 | 25.9 ms | 26.1 ms (NumPy) | **1.01×** | 9e-16 |
| matmul 2048 | 2048x2048 f64 | 219 ms | 193 ms (NumPy) | **0.88×** | 8e-16 |

- *matmul 1024*: NumPy calls multi-threaded OpenBLAS
- *matmul 2048*: NumPy calls multi-threaded OpenBLAS

### Linear algebra

| Case | Size | rmath | Reference | Speed-up | Max rel. error |
|---|---|---:|---:|---:|---:|
| solve (8 rhs) | 1000x1000 f64 | 48.9 ms | 48.1 ms (NumPy) | **0.98×** | 5e-16 |
| inv | 1000x1000 f64 | 105 ms | 66.8 ms (NumPy) | **0.63×** | 1e-15 |
| cholesky | 1000x1000 f64 | 35.7 ms | 52.1 ms (NumPy) | **1.46×** | 6e-16 |
| slogdet | 1000x1000 f64 | 50.2 ms | 44.3 ms (NumPy) | **0.88×** | 0 (identical) |
| qr | 600x600 f64 | 35.8 ms | 93.4 ms (NumPy) | **2.61×** | 3e-15 |
| svd | 600x600 f64 | 159 ms | 195 ms (NumPy) | **1.22×** | 7e-15 |
| eigh | 600x600 f64 | 172 ms | 91.5 ms (NumPy) | **0.53×** | 5e-15 |

- *slogdet*: log|det| compared
- *qr*: checks Q@R reconstructs the input
- *svd*: checks singular values
- *eigh*: checks eigenvalues

### Statistics

| Case | Size | rmath | Reference | Speed-up | Max rel. error |
|---|---|---:|---:|---:|---:|
| pearson correlation | 5,000,000 f64 | 6.49 ms | 87.9 ms (NumPy) | **13.5×** | 1e-15 |
| linear regression | 5,000,000 f64 | 93.9 ms | 79.9 ms (SciPy) | **0.85×** | 2e-13 |
| t-test (Welch) | 5,000,000 f64 | 77.0 ms | 164 ms (SciPy) | **2.13×** | 7e-15 |
| skewness | 5,000,000 f64 | 16.2 ms | 273 ms (SciPy) | **16.9×** | 3e-14 |
| kurtosis | 5,000,000 f64 | 19.7 ms | 280 ms (SciPy) | **14.2×** | 7e-12 |
| correlation matrix (16 vars) | 16 x 1,000,000 | 117 ms | 123 ms (NumPy) | **1.05×** | 5e-15 |
| covariance (16 vars) | 1,000,000 x 16 | 92.1 ms | 117 ms (NumPy) | **1.28×** | 6e-15 |

- *t-test (Welch)*: statistic compared; test variant (Welch) confirmed against SciPy
- *skewness*: rmath returns the bias-corrected sample skewness
- *covariance (16 vars)*: Array.covariance expects variables in columns

### Vector vs NumPy and vs plain Python lists

| Case | Size | rmath | Reference | Speed-up | Max rel. error |
|---|---|---:|---:|---:|---:|
| sin  vs numpy | 1,000,000 f64 | 2.80 ms | 12.4 ms (NumPy) | **4.41×** | 2e-14 |
| sin  vs python list | 1,000,000 f64 | 5.12 ms | 120 ms (Python) | **23.4×** | 2e-14 |
| sum  vs python sum() | 1,000,000 f64 | 0.67 ms | 10.3 ms (Python) | **15.4×** | 2e-14 |
| mean+std  vs statistics | 1,000,000 f64 | 0.72 ms | 857 ms (Python) | **1194×** | 4e-16 |
| sort  vs sorted() | 1,000,000 f64 | 18.3 ms | 379 ms (Python) | **20.7×** | 0 (identical) |
| dot  vs sum(a*b) | 1,000,000 f64 | 0.34 ms | 53.7 ms (Python) | **157×** | 5e-16 |
| dot  vs numpy | 1,000,000 f64 | 0.40 ms | 0.49 ms (NumPy) | **1.22×** | 3e-16 |
| cumulative sum  vs numpy | 1,000,000 f64 | 5.36 ms | 5.24 ms (NumPy) | **0.98×** | 0 (identical) |
| construct from list  vs numpy.array | 1,000,000 f64 | 9.83 ms | 53.9 ms (NumPy) | **5.49×** | 0 (identical) |

- *construct from list  vs numpy.array*: cost of building the container from a Python list

### NumPy interop

| Case | Size | rmath | Reference | Speed-up | Max rel. error |
|---|---|---:|---:|---:|---:|
| numpy -> rmath Array | 10,000,000 f64 | 27.3 ms | 27.1 ms (NumPy) | **0.99×** | 0 (identical) |
| rmath Array -> numpy | 10,000,000 f64 | 26.5 ms | 28.1 ms (NumPy) | **1.06×** | 0 (identical) |

- *numpy -> rmath Array*: reference is a plain NumPy copy of the same data
- *rmath Array -> numpy*: reference is a plain NumPy copy of the same data

### End-to-end pipeline

| Case | Size | rmath | Reference | Speed-up | Max rel. error |
|---|---|---:|---:|---:|---:|
| standardise > filter > features > stats | 5,000,000 rows | 271 ms | 381 ms (NumPy) | **1.40×** | 8e-14 |

- *standardise > filter > features > stats*: 7 chained steps; see the benchmark page for the exact pipeline

## Where rmath loses

These cases are slower than the reference on this machine. They are listed so you do not have to find them yourself:

| Case | Reference | Speed-up |
|---|---|---:|
| linalg: eigh | numpy | 0.53× |
| sorting: topk(100) | numpy | 0.54× |
| linalg: inv | numpy | 0.63× |
| stats: linear regression | scipy | 0.85× |
| linalg: slogdet | numpy | 0.88× |
| matmul: matmul 2048 | numpy | 0.88× |

## Numerical accuracy

Absolute error against `math.fsum`, which is exactly rounded. Smaller is better.

| Case | rmath error | NumPy error |
|---|---:|---:|
| sum, values ~ N(0,1) | 2.82e-11 | 0 |
| sum, 1e8 + N(0,1)  (large offset) | 2.38 | 0 |
| sum, alternating +-1e12 with 1.0 tail | 0 | 0 |
| variance, 1e9 + N(0,1)  (catastrophic cancellation for naive formulas) | 2.39e-12 | 2e-15 |

## The pipeline benchmark

```python
# rmath                                       # NumPy
m, sd = v.mean(), v.std_dev()                 z = (x - x.mean()) / x.std(ddof=1)
z = (v - m) / sd                              kept = z[(z > -3) & (z < 3)]
kept = z.filter_gt(-3.0).filter_lt(3.0)       f1 = np.tanh(kept)
f1 = kept.tanh(); f2 = kept * kept            f2 = kept * kept
e = f1 * f2 + kept                            e = f1 * f2 + kept
e.mean(), e.std_dev(), correlation(f1, f2),   e.mean(), e.std(ddof=1), np.corrcoef(f1, f2)[0, 1],
e.percentile(95)                              np.percentile(e, 95)
```

## Reproduce it

```bash
pip install rmath-py numpy scipy
git clone https://github.com/Ay-developerweb/rmath && cd rmath/benchmarks/heavy
python run_heavy.py --out results.json                 # default threads
python run_heavy.py --threads 1 --out results_1t.json  # everything pinned to 1 thread
python make_report.py --main results.json --single results_1t.json --out report.md
```

`--scale 0.1` runs a ten-times-smaller version in about a minute. The raw results behind this page are committed next to the script (`benchmarks/heavy/results/`), measured in 2 minutes of wall-clock time.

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
