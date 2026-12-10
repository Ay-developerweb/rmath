---
title: 3D benchmarks against NumPy and PyTorch
---

# 3D benchmarks against NumPy and PyTorch

37 operations on batches of matrices (batch × rows × columns, float64) from 8x100x100 to 64x1024x1024 (67 million elements), comparing `rmath.Array` and `rmath.Tensor` with NumPy and PyTorch (CPU). Produced by [`benchmarks/comparisons_3d/run_all.py`](https://github.com/Ay-developerweb/rmath/blob/main/benchmarks/comparisons_3d/run_all.py).

**Machine:** 8-thread Windows laptop, rmath used **8 threads**, other libraries at their default thread counts. One full run (the `axis=2` reductions were re-run on their own after a harness fix and merged in), and laptop timings move by tens of percent between runs, so anything within ±10 % counts as a tie.

**Correctness first.** Before timing, every backend's output is compared with NumPy on small non-cubic arrays (`std` and `var` as sample statistics, `ddof=1`, which is what rmath and PyTorch compute). A result that does not match is never counted as a speed-up.

## Summary

### `Array` against NumPy

| Size | rmath faster | tie | rmath slower | Geometric-mean speed-up |
|---|---:|---:|---:|---:|
| 8x100x100 | 18 | 4 | 15 | 1.56× |
| 16x256x256 | 33 | 0 | 4 | 3.41× |
| 32x512x512 | 31 | 0 | 6 | 3.20× |
| 64x1024x1024 | 30 | 2 | 5 | 3.58× |

### `Array` against PyTorch

| Size | rmath faster | tie | rmath slower | Geometric-mean speed-up |
|---|---:|---:|---:|---:|
| 8x100x100 | 20 | 2 | 15 | 1.39× |
| 16x256x256 | 24 | 1 | 12 | 1.65× |
| 32x512x512 | 24 | 3 | 10 | 1.73× |
| 64x1024x1024 | 25 | 4 | 8 | 2.13× |

## Notes

- **`rmath.Tensor`** matches `Array` on matmul, element-wise ops, whole-array reductions and `std`/`var`, with gradients. Its `axis=` reductions only support 2-D inputs, so they are not benchmarked here.
- **Axis reductions on `Array`** work along any axis of an N-D array. Reductions over a non-last axis stream across rows and are the biggest wins; `max`, `min` and `argmax` over the last axis are slower than NumPy and PyTorch.
- **Memory-bound element-wise math** (`exp`, `add`, `mul`, `abs`) is limited by memory bandwidth at these sizes, where PyTorch is ahead.
- **Batched matmul** is ahead of NumPy at the smallest sizes and behind it (about 0.7-0.9×) at the two largest; against PyTorch it is mixed. The 64 × 1024² case is long enough for the laptop to throttle, so treat that row as indicative.

## Speed-up by operation

Time of the other library divided by rmath's time for `Array`. Above 1× rmath is faster; **bold** means rmath is slower by more than 10 %; a dash means that library or operation is not available. The last three columns are absolute times at 64x1024x1024.

### Batched matrix multiply

| Operation | NumPy 8x100x100 | NumPy 16x256x256 | NumPy 32x512x512 | NumPy 64x1024x1024 | PyTorch 8x100x100 | PyTorch 16x256x256 | PyTorch 32x512x512 | PyTorch 64x1024x1024 | rmath | NumPy | PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `matmul` | 2.44× | 1.39× | **0.86×** | **0.69×** | 1.10× | **0.75×** | **0.79×** | 1.07× | 2.66 s | 1.85 s | 2.85 s |

### Element-wise math

| Operation | NumPy 8x100x100 | NumPy 16x256x256 | NumPy 32x512x512 | NumPy 64x1024x1024 | PyTorch 8x100x100 | PyTorch 16x256x256 | PyTorch 32x512x512 | PyTorch 64x1024x1024 | rmath | NumPy | PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sin()` | 9.77× | 7.44× | 7.30× | 4.84× | 0.98× | **0.76×** | **0.84×** | 1.01× | 165.4 ms | 800.1 ms | 166.7 ms |
| `cos()` | 12.5× | 8.33× | 7.40× | 6.99× | **0.88×** | **0.46×** | **0.79×** | 0.90× | 130.9 ms | 915.1 ms | 118.0 ms |
| `exp()` | 5.74× | 8.11× | 4.39× | 4.40× | **0.56×** | **0.35×** | **0.49×** | **0.56×** | 131.6 ms | 579.1 ms | 74.1 ms |
| `log()` | 15.9× | 10.6× | 10.0× | 9.51× | 7.03× | 3.96× | 4.89× | 5.61× | 194.3 ms | 1.85 s | 1.09 s |
| `tanh()` | 9.03× | 6.99× | 6.39× | 5.48× | 1.08× | **0.71×** | **0.62×** | 1.22× | 190.1 ms | 1.04 s | 231.4 ms |
| `sqrt()` | 1.12× | 1.54× | 1.89× | 1.61× | 10.9× | 5.32× | 8.10× | 7.09× | 122.1 ms | 196.7 ms | 865.7 ms |
| `abs()` | 0.92× | 1.90× | 1.52× | 1.48× | **0.56×** | **0.44×** | **0.62×** | **0.75×** | 101.6 ms | 150.1 ms | 76.3 ms |

### Arithmetic

| Operation | NumPy 8x100x100 | NumPy 16x256x256 | NumPy 32x512x512 | NumPy 64x1024x1024 | PyTorch 8x100x100 | PyTorch 16x256x256 | PyTorch 32x512x512 | PyTorch 64x1024x1024 | rmath | NumPy | PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `add` | **0.86×** | 1.94× | 1.48× | 1.36× | **0.52×** | **0.52×** | **0.77×** | **0.73×** | 141.5 ms | 192.1 ms | 102.7 ms |
| `mul` | 0.99× | 1.50× | 1.45× | 1.50× | **0.67×** | **0.53×** | **0.82×** | **0.75×** | 131.6 ms | 197.4 ms | 98.4 ms |

### Reductions (whole array)

| Operation | NumPy 8x100x100 | NumPy 16x256x256 | NumPy 32x512x512 | NumPy 64x1024x1024 | PyTorch 8x100x100 | PyTorch 16x256x256 | PyTorch 32x512x512 | PyTorch 64x1024x1024 | rmath | NumPy | PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sum()` | 3.16× | 5.07× | 6.38× | 6.00× | 1.42× | 1.23× | 1.27× | 1.19× | 20.0 ms | 120.0 ms | 23.7 ms |
| `mean()` | 2.57× | 4.49× | 6.69× | 5.41× | 3.43× | 1.16× | 1.21× | 0.96× | 22.1 ms | 119.4 ms | 21.3 ms |
| `max()` | **0.43×** | 2.91× | 1.91× | 1.30× | **0.39×** | 1.12× | 1.01× | **0.87×** | 24.9 ms | 32.4 ms | 21.5 ms |
| `min()` | **0.66×** | 1.39× | 1.98× | 1.55× | **0.65×** | **0.78×** | 1.10× | 1.11× | 21.5 ms | 33.3 ms | 23.9 ms |
| `std()` | 2.18× | 18.4× | 11.4× | 9.73× | 1.29× | 1.81× | 1.38× | 1.40× | 43.6 ms | 424.3 ms | 61.1 ms |
| `var()` | 2.26× | 19.4× | 10.5× | 10.0× | 1.54× | 2.17× | 1.17× | 1.33× | 43.4 ms | 434.0 ms | 57.5 ms |

### Reductions along an axis

| Operation | NumPy 8x100x100 | NumPy 16x256x256 | NumPy 32x512x512 | NumPy 64x1024x1024 | PyTorch 8x100x100 | PyTorch 16x256x256 | PyTorch 32x512x512 | PyTorch 64x1024x1024 | rmath | NumPy | PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sum(axis=0)` | **0.63×** | 3.20× | 2.20× | 2.80× | **0.62×** | 1.50× | 2.16× | 3.66× | 22.2 ms | 62.1 ms | 81.2 ms |
| `sum(axis=1)` | **0.86×** | 1.89× | 2.42× | 1.70× | **0.56×** | 1.59× | 1.85× | 2.11× | 21.3 ms | 36.2 ms | 44.9 ms |
| `sum(axis=2)` | **0.86×** | 2.47× | 2.93× | 4.98× | **0.79×** | 0.98× | 1.15× | 1.13× | 19.5 ms | 97.1 ms | 22.0 ms |
| `mean(axis=0)` | 1.16× | 2.87× | 2.25× | 2.93× | 1.40× | 2.05× | 2.21× | 3.74× | 22.2 ms | 65.1 ms | 83.1 ms |
| `mean(axis=1)` | 1.72× | 2.12× | 2.43× | 1.74× | **0.81×** | 1.33× | 1.67× | 2.24× | 21.3 ms | 37.1 ms | 47.7 ms |
| `mean(axis=2)` | 1.01× | 2.24× | 2.90× | 2.71× | **0.69×** | **0.78×** | 1.05× | **0.59×** | 36.5 ms | 98.9 ms | 21.4 ms |
| `max(axis=0)` | **0.56×** | 1.45× | 1.60× | 1.76× | 1.41× | 3.16× | 4.68× | 6.97× | 34.3 ms | 60.3 ms | 239.0 ms |
| `max(axis=1)` | 0.99× | 2.59× | 2.25× | 1.91× | 1.37× | 4.08× | 3.11× | 11.7× | 21.3 ms | 40.6 ms | 248.5 ms |
| `max(axis=2)` | **0.61×** | **0.88×** | **0.76×** | **0.82×** | **0.58×** | **0.62×** | **0.78×** | **0.64×** | 49.3 ms | 40.5 ms | 31.4 ms |
| `min(axis=0)` | **0.53×** | 1.16× | 1.45× | 1.86× | 1.56× | 4.12× | 3.55× | 7.58× | 32.5 ms | 60.4 ms | 246.3 ms |
| `min(axis=1)` | **0.86×** | 2.22× | 2.06× | 1.86× | 1.13× | 4.71× | 3.56× | 12.5× | 21.1 ms | 39.1 ms | 263.6 ms |
| `min(axis=2)` | **0.87×** | 1.11× | **0.78×** | **0.81×** | **0.49×** | **0.84×** | **0.76×** | **0.78×** | 49.2 ms | 40.0 ms | 38.3 ms |
| `argmax(axis=0)` | 2.98× | 7.10× | 4.86× | 12.6× | 10.8× | 12.8× | 6.67× | 9.37× | 68.3 ms | 860.4 ms | 640.1 ms |
| `argmax(axis=1)` | 1.51× | 5.57× | 7.75× | 15.2× | 3.70× | 3.17× | 5.12× | 11.1× | 58.6 ms | 888.8 ms | 649.1 ms |
| `argmax(axis=2)` | **0.58×** | **0.83×** | **0.82×** | **0.81×** | 1.10× | 2.13× | 2.24× | 1.97× | 52.5 ms | 42.3 ms | 103.4 ms |
| `argmin(axis=0)` | 3.69× | 9.02× | 5.40× | 10.5× | 10.5× | 11.7× | 6.63× | 4.95× | 94.9 ms | 997.8 ms | 469.5 ms |
| `argmin(axis=1)` | 1.65× | 6.19× | 5.66× | 9.72× | 3.74× | 3.72× | 3.96× | 5.21× | 81.2 ms | 789.6 ms | 423.1 ms |
| `argmin(axis=2)` | **0.42×** | 1.11× | **0.66×** | 1.07× | **0.79×** | 1.47× | 1.95× | 2.01× | 60.9 ms | 64.9 ms | 122.4 ms |

### Shape operations

| Operation | NumPy 8x100x100 | NumPy 16x256x256 | NumPy 32x512x512 | NumPy 64x1024x1024 | PyTorch 8x100x100 | PyTorch 16x256x256 | PyTorch 32x512x512 | PyTorch 64x1024x1024 | rmath | NumPy | PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `transpose` | **0.80×** | **0.69×** | 1.27× | 0.92× | 4.40× | 2.31× | 4.00× | 3.17× | 1 µs | 1 µs | 4 µs |
| `reshape` | **0.32×** | **0.50×** | **0.33×** | **0.36×** | 2.13× | 3.78× | 2.08× | 3.29× | 1 µs | 1 µs | 5 µs |
| `flatten` | 27.0× | 2667.7× | 7606.5× | 137760.3× | 3.06× | 4.36× | 1.50× | 3.40× | 1 µs | 137.8 ms | 3 µs |

## Reproduce

```bash
python benchmarks/comparisons_3d/run_all.py --out results_3d.json
python benchmarks/comparisons_3d/make_report_3d.py --in results_3d.json --out docs/benchmarks-3d.md
```

`--sizes 16x256x256`, `--only max_axis0,matmul` and `--threads N` run a subset; `--html report.html` also writes a standalone HTML report. PyTorch must be installed to include it.
