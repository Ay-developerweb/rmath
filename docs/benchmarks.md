---
title: Benchmarks
---

# Benchmarks

Heavy-workload measurements of rmath `Array` and `Vector` against NumPy, SciPy and plain Python, including the cases where rmath is **not** faster. Every row was produced by [`benchmarks/heavy/run_heavy.py`](https://github.com/Ay-developerweb/rmath/blob/main/benchmarks/heavy/run_heavy.py), and every row first checks that rmath returns the same answer as the reference (the last column is the largest relative error).

**Scoreboard (64 cases):** rmath is faster on **34**, within ±5 % on **6**, slower on **24**. Geometric-mean speed-up over NumPy/SciPy: **1.25×**; over plain Python: **59.9×**.

**Biggest wins over NumPy/SciPy:** skewness (41.2×); sin  vs numpy (13.0×); construct from list  vs numpy.array (7.52×); std (7.15×); x[x > 0.5]  (filter) (7.08×).

**Biggest gaps:** nonzero(x > 0.5) (0.06×); (x*2+1)*3  (lazy) (0.24×); sigmoid(x*2+1)  (lazy) (0.34×); A * 2 + 1  (eager) (0.40×); argmax (0.40×). These are real performance gaps, not noise, and are listed again below.

::: info How to read the numbers
**Speed-up = reference time ÷ rmath time.** 3× means rmath finished in a third of the time; 0.5× means it took twice as long. Bars are on a log scale from 0.1× to 100×; the thin line marks 1×. Green = faster, grey = tie (±5 %), orange = slower.
:::

## Test machine and method

| | |
|---|---|
| CPU | Intel(R) Xeon(R) Processor |
| Threads | 2 logical CPUs, default thread pools for every library |
| Memory | 8.4 GB |
| OS / Python | Linux 6.18.44-fc-v1252, Python 3.13.18 |
| NumPy / SciPy | 2.5.5 / 1.18.1 (BLAS: scipy-openblas 0.3.34.237.2) |
| rmath | 0.2.0, **release profile built exactly as the published wheels are** (no `target-cpu=native`; AVX2/FMA are picked at run time) |

- Inputs are created, and converted into rmath types, **outside** the timed region. Conversion cost is measured separately in the interop table.
- Each case runs once to warm up, then repeatedly (about 1.2 s of timing per library, 3 to 15 repetitions). The table shows the **median**; the garbage collector is off while timing.
- Both libraries return a new object each call, so allocation is part of the measurement for both.
- This is a small 2-core virtual machine. NumPy's BLAS and rmath's Rayon pool both see only 2 cores here, so parallel speed-ups are modest compared with a many-core workstation.

## Overview

<div class="bm-chart">
<div class="bm-group">Element-wise math</div>
<div class="bm-row"><span class="bm-name">sin</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:48.2%"></span></span><span class="bm-val">2.79×</span></div>
<div class="bm-row"><span class="bm-name">exp</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:23.3%"></span></span><span class="bm-val">0.50×</span></div>
<div class="bm-row"><span class="bm-name">log</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:29.2%"></span></span><span class="bm-val">0.75×</span></div>
<div class="bm-row"><span class="bm-name">tanh</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:31.6%"></span></span><span class="bm-val">0.89×</span></div>
<div class="bm-row"><span class="bm-name">sqrt</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:23.9%"></span></span><span class="bm-val">0.52×</span></div>
<div class="bm-row"><span class="bm-name">abs</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:28.6%"></span></span><span class="bm-val">0.72×</span></div>
<div class="bm-row"><span class="bm-name">sigmoid</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:29.1%"></span></span><span class="bm-val">0.74×</span></div>
<div class="bm-row"><span class="bm-name">gelu (tanh form)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:56.5%"></span></span><span class="bm-val">4.96×</span></div>
<div class="bm-row"><span class="bm-name">A * 2 + 1  (eager)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:20.0%"></span></span><span class="bm-val">0.40×</span></div>
<div class="bm-group">Fused chains (rmath lazy engine)</div>
<div class="bm-row"><span class="bm-name">(x*2+1)*3  (lazy)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:12.4%"></span></span><span class="bm-val">0.24×</span></div>
<div class="bm-row"><span class="bm-name">exp(sin(x*2))  (lazy)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:20.3%"></span></span><span class="bm-val">0.41×</span></div>
<div class="bm-row"><span class="bm-name">sigmoid(x*2+1)  (lazy)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:17.5%"></span></span><span class="bm-val">0.34×</span></div>
<div class="bm-group">Reductions and softmax</div>
<div class="bm-row"><span class="bm-name">sum</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:42.0%"></span></span><span class="bm-val">1.82×</span></div>
<div class="bm-row"><span class="bm-name">mean</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:42.9%"></span></span><span class="bm-val">1.93×</span></div>
<div class="bm-row"><span class="bm-name">std</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:61.8%"></span></span><span class="bm-val">7.15×</span></div>
<div class="bm-row"><span class="bm-name">var</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:55.2%"></span></span><span class="bm-val">4.53×</span></div>
<div class="bm-row"><span class="bm-name">min</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:35.8%"></span></span><span class="bm-val">1.18×</span></div>
<div class="bm-row"><span class="bm-name">max</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-tie" style="width:33.3%"></span></span><span class="bm-val">1.00×</span></div>
<div class="bm-row"><span class="bm-name">argmax</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:20.0%"></span></span><span class="bm-val">0.40×</span></div>
<div class="bm-row"><span class="bm-name">cumsum</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:36.3%"></span></span><span class="bm-val">1.22×</span></div>
<div class="bm-row"><span class="bm-name">sum(axis=0)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:38.8%"></span></span><span class="bm-val">1.45×</span></div>
<div class="bm-row"><span class="bm-name">sum(axis=1)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:45.7%"></span></span><span class="bm-val">2.34×</span></div>
<div class="bm-row"><span class="bm-name">std(axis=0)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:46.7%"></span></span><span class="bm-val">2.51×</span></div>
<div class="bm-row"><span class="bm-name">softmax (rows)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:21.7%"></span></span><span class="bm-val">0.45×</span></div>
<div class="bm-group">Sorting, order statistics, unique</div>
<div class="bm-row"><span class="bm-name">sort</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:22.6%"></span></span><span class="bm-val">0.48×</span></div>
<div class="bm-row"><span class="bm-name">median</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:43.1%"></span></span><span class="bm-val">1.96×</span></div>
<div class="bm-row"><span class="bm-name">percentile(95)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:20.5%"></span></span><span class="bm-val">0.41×</span></div>
<div class="bm-row"><span class="bm-name">topk(100)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:39.3%"></span></span><span class="bm-val">1.51×</span></div>
<div class="bm-row"><span class="bm-name">unique (1000 distinct)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:24.7%"></span></span><span class="bm-val">0.55×</span></div>
<div class="bm-group">Masks and filtering</div>
<div class="bm-row"><span class="bm-name">x > 0.5  (mask)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:37.2%"></span></span><span class="bm-val">1.31×</span></div>
<div class="bm-row"><span class="bm-name">where(mask, x, 0)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:35.2%"></span></span><span class="bm-val">1.14×</span></div>
<div class="bm-row"><span class="bm-name">x[x > 0.5]  (filter)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:61.7%"></span></span><span class="bm-val">7.08×</span></div>
<div class="bm-row"><span class="bm-name">nonzero(x > 0.5)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:0.0%"></span></span><span class="bm-val">0.06×</span></div>
<div class="bm-group">Random number generation</div>
<div class="bm-row"><span class="bm-name">randn</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:44.0%"></span></span><span class="bm-val">2.09×</span></div>
<div class="bm-row"><span class="bm-name">uniform [0,1)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:27.5%"></span></span><span class="bm-val">0.67×</span></div>
<div class="bm-row"><span class="bm-name">permutation</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:41.5%"></span></span><span class="bm-val">1.75×</span></div>
<div class="bm-group">Matrix multiplication</div>
<div class="bm-row"><span class="bm-name">matmul 1024</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:41.0%"></span></span><span class="bm-val">1.70×</span></div>
<div class="bm-row"><span class="bm-name">matmul 2048</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:41.2%"></span></span><span class="bm-val">1.72×</span></div>
<div class="bm-group">Linear algebra</div>
<div class="bm-row"><span class="bm-name">solve (8 rhs)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-tie" style="width:33.1%"></span></span><span class="bm-val">0.98×</span></div>
<div class="bm-row"><span class="bm-name">inv</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:39.1%"></span></span><span class="bm-val">1.49×</span></div>
<div class="bm-row"><span class="bm-name">cholesky</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:34.7%"></span></span><span class="bm-val">1.10×</span></div>
<div class="bm-row"><span class="bm-name">slogdet</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:31.8%"></span></span><span class="bm-val">0.90×</span></div>
<div class="bm-row"><span class="bm-name">qr</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-tie" style="width:33.7%"></span></span><span class="bm-val">1.03×</span></div>
<div class="bm-row"><span class="bm-name">svd</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:30.5%"></span></span><span class="bm-val">0.82×</span></div>
<div class="bm-row"><span class="bm-name">eigh</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:26.1%"></span></span><span class="bm-val">0.61×</span></div>
<div class="bm-group">Statistics</div>
<div class="bm-row"><span class="bm-name">pearson correlation</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:51.2%"></span></span><span class="bm-val">3.44×</span></div>
<div class="bm-row"><span class="bm-name">linear regression</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:22.6%"></span></span><span class="bm-val">0.48×</span></div>
<div class="bm-row"><span class="bm-name">t-test (Welch)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:60.0%"></span></span><span class="bm-val">6.29×</span></div>
<div class="bm-row"><span class="bm-name">skewness</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:87.2%"></span></span><span class="bm-val">41.2×</span></div>
<div class="bm-row"><span class="bm-name">kurtosis</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:58.3%"></span></span><span class="bm-val">5.62×</span></div>
<div class="bm-row"><span class="bm-name">correlation matrix (16 vars)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:26.7%"></span></span><span class="bm-val">0.63×</span></div>
<div class="bm-row"><span class="bm-name">covariance (16 vars)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:28.7%"></span></span><span class="bm-val">0.73×</span></div>
<div class="bm-group">Vector vs NumPy and vs plain Python lists</div>
<div class="bm-row"><span class="bm-name">sin  vs numpy</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:70.5%"></span></span><span class="bm-val">13.0×</span></div>
<div class="bm-row"><span class="bm-name">sin  vs python list</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:94.7%"></span></span><span class="bm-val">69.3×</span></div>
<div class="bm-row"><span class="bm-name">sum  vs python sum()</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:76.8%"></span></span><span class="bm-val">20.2×</span></div>
<div class="bm-row"><span class="bm-name">mean+std  vs statistics</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:100.0%"></span></span><span class="bm-val">693×</span></div>
<div class="bm-row"><span class="bm-name">sort  vs sorted()</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:69.3%"></span></span><span class="bm-val">12.0×</span></div>
<div class="bm-row"><span class="bm-name">dot  vs sum(a*b)</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:94.1%"></span></span><span class="bm-val">66.4×</span></div>
<div class="bm-row"><span class="bm-name">dot  vs numpy</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-tie" style="width:33.2%"></span></span><span class="bm-val">0.99×</span></div>
<div class="bm-row"><span class="bm-name">cumulative sum  vs numpy</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:48.7%"></span></span><span class="bm-val">2.89×</span></div>
<div class="bm-row"><span class="bm-name">construct from list  vs numpy.array</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-win" style="width:62.5%"></span></span><span class="bm-val">7.52×</span></div>
<div class="bm-group">NumPy interop</div>
<div class="bm-row"><span class="bm-name">numpy -> rmath Array</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-loss" style="width:22.0%"></span></span><span class="bm-val">0.46×</span></div>
<div class="bm-row"><span class="bm-name">rmath Array -> numpy</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-tie" style="width:33.9%"></span></span><span class="bm-val">1.04×</span></div>
<div class="bm-group">End-to-end pipeline</div>
<div class="bm-row"><span class="bm-name">standardise > filter > features > stats</span><span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-tie" style="width:33.1%"></span></span><span class="bm-val">0.98×</span></div>
</div>

## Results in detail

### Element-wise math

| Case | Size | rmath | Reference | Speed-up | Max rel. error |
|---|---|---:|---:|---:|---:|
| sin | 10,000,000 f64 | 34.7 ms | 96.7 ms (NumPy) | **2.79×** | 2e-14 |
| exp | 10,000,000 f64 | 39.1 ms | 19.5 ms (NumPy) | **0.50×** | 2e-13 |
| log | 10,000,000 f64 | 40.2 ms | 30.3 ms (NumPy) | **0.75×** | 2e-16 |
| tanh | 10,000,000 f64 | 44.0 ms | 39.1 ms (NumPy) | **0.89×** | 1e-13 |
| sqrt | 10,000,000 f64 | 31.7 ms | 16.5 ms (NumPy) | **0.52×** | 0 (identical) |
| abs | 10,000,000 f64 | 19.2 ms | 13.8 ms (NumPy) | **0.72×** | 0 (identical) |
| sigmoid | 10,000,000 f64 | 70.5 ms | 52.5 ms (NumPy) | **0.74×** | 7e-14 |
| gelu (tanh form) | 10,000,000 f64 | 115 ms | 569 ms (NumPy) | **4.96×** | 2e-16 |
| A * 2 + 1  (eager) | 10,000,000 f64 | 44.8 ms | 17.8 ms (NumPy) | **0.40×** | 0 (identical) |

- *gelu (tanh form)*: rmath uses the tanh approximation of GELU; the reference is the same formula in NumPy

### Fused chains (rmath lazy engine)

| Case | Size | rmath | Reference | Speed-up | Max rel. error |
|---|---|---:|---:|---:|---:|
| (x*2+1)*3  (lazy) | 10,000,000 f64 | 78.7 ms | 18.6 ms (NumPy) | **0.24×** | 0 (identical) |
| exp(sin(x*2))  (lazy) | 10,000,000 f64 | 391 ms | 159 ms (NumPy) | **0.41×** | 2e-13 |
| sigmoid(x*2+1)  (lazy) | 10,000,000 f64 | 197 ms | 66.0 ms (NumPy) | **0.34×** | 7e-14 |

### Reductions and softmax

| Case | Size | rmath | Reference | Speed-up | Max rel. error |
|---|---|---:|---:|---:|---:|
| sum | 10,000,000 f64 | 2.94 ms | 5.37 ms (NumPy) | **1.82×** | 1e-16 |
| mean | 10,000,000 f64 | 2.71 ms | 5.23 ms (NumPy) | **1.93×** | 0 (identical) |
| std | 10,000,000 f64 | 5.37 ms | 38.4 ms (NumPy) | **7.15×** | 0 (identical) |
| var | 10,000,000 f64 | 7.68 ms | 34.8 ms (NumPy) | **4.53×** | 2e-16 |
| min | 10,000,000 f64 | 4.25 ms | 5.03 ms (NumPy) | **1.18×** | 0 (identical) |
| max | 10,000,000 f64 | 3.86 ms | 3.86 ms (NumPy) | **1.00×** | 0 (identical) |
| argmax | 10,000,000 f64 | 20.0 ms | 7.99 ms (NumPy) | **0.40×** | 0 (identical) |
| cumsum | 10,000,000 f64 | 28.1 ms | 34.4 ms (NumPy) | **1.22×** | 1e-13 |
| sum(axis=0) | 4000x2500 f64 | 3.66 ms | 5.33 ms (NumPy) | **1.45×** | 4e-15 |
| sum(axis=1) | 4000x2500 f64 | 2.98 ms | 6.98 ms (NumPy) | **2.34×** | 1e-15 |
| std(axis=0) | 4000x2500 f64 | 13.0 ms | 32.7 ms (NumPy) | **2.51×** | 1e-8 |
| softmax (rows) | 4000x2500 f64 | 155 ms | 69.7 ms (NumPy) | **0.45×** | 7e-14 |

- *std*: rmath std is the sample std (ddof=1)

### Sorting, order statistics, unique

| Case | Size | rmath | Reference | Speed-up | Max rel. error |
|---|---|---:|---:|---:|---:|
| sort | 5,000,000 f64 | 91.6 ms | 43.7 ms (NumPy) | **0.48×** | 0 (identical) |
| median | 5,000,000 f64 | 32.7 ms | 64.3 ms (NumPy) | **1.96×** | 0 (identical) |
| percentile(95) | 5,000,000 f64 | 98.3 ms | 40.6 ms (NumPy) | **0.41×** | 0 (identical) |
| topk(100) | 5,000,000 f64 | 29.0 ms | 43.8 ms (NumPy) | **1.51×** | 0 (identical) |
| unique (1000 distinct) | 5,000,000 f64 | 44.2 ms | 24.4 ms (NumPy) | **0.55×** | 0 (identical) |

- *topk(100)*: reference sorts everything; an argpartition is faster in NumPy but returns no order

### Masks and filtering

| Case | Size | rmath | Reference | Speed-up | Max rel. error |
|---|---|---:|---:|---:|---:|
| x > 0.5  (mask) | 10,000,000 f64 | 3.50 ms | 4.58 ms (NumPy) | **1.31×** | 0 (identical) |
| where(mask, x, 0) | 10,000,000 f64 | 31.1 ms | 35.4 ms (NumPy) | **1.14×** | 0 (identical) |
| x[x > 0.5]  (filter) | 10,000,000 f64 | 6.75 ms | 47.8 ms (NumPy) | **7.08×** | 0 (identical) |
| nonzero(x > 0.5) | 10,000,000 f64 | 104 ms | 6.09 ms (NumPy) | **0.06×** | 0 (identical) |

### Random number generation

| Case | Size | rmath | Reference | Speed-up | Max rel. error |
|---|---|---:|---:|---:|---:|
| randn | 10,000,000 f64 | 51.1 ms | 107 ms (NumPy) | **2.09×** | 4e-4 |
| uniform [0,1) | 10,000,000 f64 | 43.0 ms | 28.7 ms (NumPy) | **0.67×** | 5e-5 |
| permutation | 5,000,000 | 62.6 ms | 110 ms (NumPy) | **1.75×** | 0 (identical) |

- *randn*: different generators: checks that the sample is ~N(0,1), not bitwise equality
- *uniform [0,1)*: different generators: checks the sample mean is ~0.5
- *permutation*: checks the result is a true permutation

### Matrix multiplication

| Case | Size | rmath | Reference | Speed-up | Max rel. error |
|---|---|---:|---:|---:|---:|
| matmul 1024 | 1024x1024 f64 | 24.2 ms | 41.1 ms (NumPy) | **1.70×** | 0 (identical) |
| matmul 2048 | 2048x2048 f64 | 188 ms | 322 ms (NumPy) | **1.72×** | 0 (identical) |

- *matmul 1024*: NumPy calls multi-threaded OpenBLAS
- *matmul 2048*: NumPy calls multi-threaded OpenBLAS
- These ratios are specific to this 2-core VM. On a 4-core laptop (i5-8365U) the same product is at parity with NumPy: at 2000 x 2000 f64, 361 vs 367 ms on one thread and 186 vs 183 ms on four. See [2D vs NumPy and PyTorch](/benchmarks-2d).

### Linear algebra

| Case | Size | rmath | Reference | Speed-up | Max rel. error |
|---|---|---:|---:|---:|---:|
| solve (8 rhs) | 1000x1000 f64 | 18.1 ms | 17.8 ms (NumPy) | **0.98×** | 4e-16 |
| inv | 1000x1000 f64 | 42.7 ms | 63.6 ms (NumPy) | **1.49×** | 9e-16 |
| cholesky | 1000x1000 f64 | 11.0 ms | 12.2 ms (NumPy) | **1.10×** | 6e-16 |
| slogdet | 1000x1000 f64 | 18.4 ms | 16.6 ms (NumPy) | **0.90×** | 0 (identical) |
| qr | 600x600 f64 | 19.1 ms | 19.6 ms (NumPy) | **1.03×** | 3e-15 |
| svd | 600x600 f64 | 119 ms | 97.7 ms (NumPy) | **0.82×** | 7e-15 |
| eigh | 600x600 f64 | 66.2 ms | 40.3 ms (NumPy) | **0.61×** | 2e-15 |

- *slogdet*: log|det| compared
- *qr*: checks Q@R reconstructs the input
- *svd*: checks singular values
- *eigh*: checks eigenvalues

### Statistics

| Case | Size | rmath | Reference | Speed-up | Max rel. error |
|---|---|---:|---:|---:|---:|
| pearson correlation | 5,000,000 f64 | 13.0 ms | 44.8 ms (NumPy) | **3.44×** | 1e-14 |
| linear regression | 5,000,000 f64 | 72.3 ms | 34.5 ms (SciPy) | **0.48×** | 2e-13 |
| t-test (Welch) | 5,000,000 f64 | 8.44 ms | 53.1 ms (SciPy) | **6.29×** | 2e-15 |
| skewness | 5,000,000 f64 | 6.56 ms | 270 ms (SciPy) | **41.2×** | 3e-14 |
| kurtosis | 5,000,000 f64 | 48.2 ms | 271 ms (SciPy) | **5.62×** | 4e-11 |
| correlation matrix (16 vars) | 16 x 1,000,000 | 96.4 ms | 60.9 ms (NumPy) | **0.63×** | 4e-15 |
| covariance (16 vars) | 1,000,000 x 16 | 82.3 ms | 59.8 ms (NumPy) | **0.73×** | 2e-16 |

- *t-test (Welch)*: statistic compared; test variant (Welch) confirmed against SciPy
- *skewness*: rmath returns the bias-corrected sample skewness
- *covariance (16 vars)*: Array.covariance expects variables in columns

### Vector vs NumPy and vs plain Python lists

| Case | Size | rmath | Reference | Speed-up | Max rel. error |
|---|---|---:|---:|---:|---:|
| sin  vs numpy | 1,000,000 f64 | 0.68 ms | 8.79 ms (NumPy) | **13.0×** | 2e-14 |
| sin  vs python list | 1,000,000 f64 | 0.70 ms | 48.3 ms (Python) | **69.3×** | 2e-14 |
| sum  vs python sum() | 1,000,000 f64 | 0.16 ms | 3.19 ms (Python) | **20.2×** | 7e-15 |
| mean+std  vs statistics | 1,000,000 f64 | 0.50 ms | 347 ms (Python) | **693×** | 2e-15 |
| sort  vs sorted() | 1,000,000 f64 | 16.3 ms | 195 ms (Python) | **12.0×** | 0 (identical) |
| dot  vs sum(a*b) | 1,000,000 f64 | 0.29 ms | 19.1 ms (Python) | **66.4×** | 3e-15 |
| dot  vs numpy | 1,000,000 f64 | 0.28 ms | 0.28 ms (NumPy) | **0.99×** | 5e-15 |
| cumulative sum  vs numpy | 1,000,000 f64 | 0.81 ms | 2.34 ms (NumPy) | **2.89×** | 0 (identical) |
| construct from list  vs numpy.array | 1,000,000 f64 | 3.12 ms | 23.5 ms (NumPy) | **7.52×** | 0 (identical) |

- *construct from list  vs numpy.array*: cost of building the container from a Python list

### NumPy interop

| Case | Size | rmath | Reference | Speed-up | Max rel. error |
|---|---|---:|---:|---:|---:|
| numpy -> rmath Array | 10,000,000 f64 | 38.9 ms | 17.7 ms (NumPy) | **0.46×** | 0 (identical) |
| rmath Array -> numpy | 10,000,000 f64 | 20.0 ms | 20.7 ms (NumPy) | **1.04×** | 0 (identical) |

- *numpy -> rmath Array*: reference is a plain NumPy copy of the same data
- *rmath Array -> numpy*: reference is a plain NumPy copy of the same data

### End-to-end pipeline

| Case | Size | rmath | Reference | Speed-up | Max rel. error |
|---|---|---:|---:|---:|---:|
| standardise > filter > features > stats | 5,000,000 rows | 164 ms | 162 ms (NumPy) | **0.98×** | 3e-14 |

- *standardise > filter > features > stats*: 7 chained steps; see the benchmark page for the exact pipeline

## Where rmath loses

These cases are slower than the reference on this machine. They are listed so you do not have to find them yourself:

| Case | Reference | Speed-up |
|---|---|---:|
| masks: nonzero(x > 0.5) | numpy | 0.06× |
| fused: (x*2+1)*3  (lazy) | numpy | 0.24× |
| fused: sigmoid(x*2+1)  (lazy) | numpy | 0.34× |
| elementwise: A * 2 + 1  (eager) | numpy | 0.40× |
| reductions: argmax | numpy | 0.40× |
| fused: exp(sin(x*2))  (lazy) | numpy | 0.41× |
| sorting: percentile(95) | numpy | 0.41× |
| reductions: softmax (rows) | numpy | 0.45× |
| interop: numpy -> rmath Array | numpy | 0.46× |
| sorting: sort | numpy | 0.48× |
| stats: linear regression | scipy | 0.48× |
| elementwise: exp | numpy | 0.50× |
| elementwise: sqrt | numpy | 0.52× |
| sorting: unique (1000 distinct) | numpy | 0.55× |
| linalg: eigh | numpy | 0.61× |
| stats: correlation matrix (16 vars) | numpy | 0.63× |
| random: uniform [0,1) | numpy | 0.67× |
| elementwise: abs | numpy | 0.72× |
| stats: covariance (16 vars) | numpy | 0.73× |
| elementwise: sigmoid | numpy | 0.74× |
| elementwise: log | numpy | 0.75× |
| linalg: svd | numpy | 0.82× |
| elementwise: tanh | numpy | 0.89× |
| linalg: slogdet | numpy | 0.90× |

## Does it scale with threads?

Same suite, once with every library left on its default thread pool and once with Rayon, OpenBLAS and OpenMP **pinned to 1 thread**. Speed-up is rmath vs the reference at the same thread count.

| Case | 1 thread | default threads |
|---|---:|---:|
| elementwise: sin | 1.27× | 2.79× |
| elementwise: exp | 0.32× | 0.50× |
| elementwise: log | 0.37× | 0.75× |
| elementwise: tanh | 0.45× | 0.89× |
| elementwise: sqrt | 0.33× | 0.52× |
| elementwise: abs | 0.44× | 0.72× |
| elementwise: sigmoid | 0.90× | 0.74× |
| elementwise: gelu (tanh form) | 2.79× | 4.96× |
| elementwise: A * 2 + 1  (eager) | 0.28× | 0.40× |
| fused: (x*2+1)*3  (lazy) | 0.24× | 0.24× |
| fused: exp(sin(x*2))  (lazy) | 0.23× | 0.41× |
| fused: sigmoid(x*2+1)  (lazy) | 0.21× | 0.34× |
| reductions: sum | 0.73× | 1.82× |
| reductions: mean | 0.72× | 1.93× |
| reductions: std | 2.00× | 7.15× |
| reductions: var | 1.77× | 4.53× |
| reductions: min | 0.60× | 1.18× |
| reductions: max | 0.62× | 1.00× |
| reductions: argmax | 0.21× | 0.40× |
| reductions: cumsum | 0.97× | 1.22× |
| reductions: sum(axis=0) | 0.81× | 1.45× |
| reductions: sum(axis=1) | 1.05× | 2.34× |
| reductions: std(axis=0) | 1.06× | 2.51× |
| reductions: softmax (rows) | 0.26× | 0.45× |
| sorting: sort | 0.20× | 0.48× |
| sorting: median | 2.44× | 1.96× |
| sorting: percentile(95) | 0.25× | 0.41× |
| sorting: topk(100) | 1.29× | 1.51× |
| sorting: unique (1000 distinct) | 0.34× | 0.55× |
| masks: x > 0.5  (mask) | 0.62× | 1.31× |
| masks: where(mask, x, 0) | 1.20× | 1.14× |
| masks: x[x > 0.5]  (filter) | 2.96× | 7.08× |
| masks: nonzero(x > 0.5) | 0.06× | 0.06× |
| random: randn | 1.11× | 2.09× |
| random: uniform [0,1) | 0.41× | 0.67× |
| random: permutation | 1.43× | 1.75× |
| matmul: matmul 1024 | 0.90× | 1.70× |
| matmul: matmul 2048 | 0.95× | 1.72× |
| linalg: solve (8 rhs) | 0.74× | 0.98× |
| linalg: inv | 1.03× | 1.49× |
| linalg: cholesky | 0.92× | 1.10× |
| linalg: slogdet | 0.77× | 0.90× |
| linalg: qr | 0.88× | 1.03× |
| linalg: svd | 0.75× | 0.82× |
| linalg: eigh | 0.58× | 0.61× |
| stats: pearson correlation | 2.00× | 3.44× |
| stats: linear regression | 0.66× | 0.48× |
| stats: t-test (Welch) | 3.74× | 6.29× |
| stats: skewness | 15.5× | 41.2× |
| stats: kurtosis | 2.95× | 5.62× |
| stats: correlation matrix (16 vars) | 0.37× | 0.63× |
| stats: covariance (16 vars) | 0.60× | 0.73× |
| vector: sin  vs numpy | 6.57× | 13.0× |
| vector: sin  vs python list | 36.5× | 69.3× |
| vector: sum  vs python sum() | 11.9× | 20.2× |
| vector: mean+std  vs statistics | 249× | 693× |
| vector: sort  vs sorted() | 6.40× | 12.0× |
| vector: dot  vs sum(a*b) | 44.4× | 66.4× |
| vector: dot  vs numpy | 0.79× | 0.99× |
| vector: cumulative sum  vs numpy | 3.16× | 2.89× |
| vector: construct from list  vs numpy.array | 7.88× | 7.52× |
| pipeline: standardise > filter > features > stats | 0.74× | 0.98× |

Geometric mean: **1.10×** on 1 thread, **1.75×** with default threads.

## Numerical accuracy

Absolute error against `math.fsum`, which is exactly rounded. Smaller is better.

| Case | rmath error | NumPy error |
|---|---:|---:|
| sum, values ~ N(0,1) | 1.76e-10 | 0 |
| sum, 1e8 + N(0,1)  (large offset) | 8.75 | 0 |
| sum, alternating +-1e12 with 1.0 tail | 0 | 0 |
| variance, 1e9 + N(0,1)  (catastrophic cancellation for naive formulas) | 9.1e-11 | 2e-15 |

## Memory

Peak resident memory of the standardise → filter → features → stats pipeline on 5,000,000 rows, each library in a fresh process. "Extra" is the growth after the input was already loaded.

| | Before pipeline | Peak | Extra |
|---|---:|---:|---:|
| rmath Vector | 172 MB | 339 MB | 167 MB |
| NumPy | 172 MB | 302 MB | 130 MB |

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
