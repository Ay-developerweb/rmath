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
| 8x100x100 | 18 | 7 | 12 | 1.50× |
| 16x256x256 | 32 | 2 | 3 | 3.41× |
| 32x512x512 | 32 | 2 | 3 | 3.77× |
| 64x1024x1024 | 34 | 2 | 1 | 5.00× |

### `Array` against PyTorch

| Size | rmath faster | tie | rmath slower | Geometric-mean speed-up |
|---|---:|---:|---:|---:|
| 8x100x100 | 23 | 3 | 11 | 1.49× |
| 16x256x256 | 27 | 2 | 8 | 1.78× |
| 32x512x512 | 24 | 6 | 7 | 1.79× |
| 64x1024x1024 | 31 | 3 | 3 | 2.74× |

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
| `matmul` | 4.37× | 1.67× | **0.89×** | 1.25× | 1.61× | 1.45× | **0.81×** | 1.27× | 2.36 s | 2.94 s | 3.00 s |

### Element-wise math

| Operation | NumPy 8x100x100 | NumPy 16x256x256 | NumPy 32x512x512 | NumPy 64x1024x1024 | PyTorch 8x100x100 | PyTorch 16x256x256 | PyTorch 32x512x512 | PyTorch 64x1024x1024 | rmath | NumPy | PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sin()` | 8.96× | 6.43× | 9.49× | 13.9× | 1.04× | **0.62×** | 0.96× | 2.48× | 120.7 ms | 1.67 s | 299.8 ms |
| `cos()` | 12.5× | 11.2× | 9.48× | 11.9× | 1.55× | **0.58×** | **0.69×** | 2.04× | 146.9 ms | 1.75 s | 300.2 ms |
| `exp()` | 5.60× | 3.54× | 5.90× | 6.64× | **0.59×** | **0.30×** | **0.47×** | **0.71×** | 175.5 ms | 1.17 s | 125.4 ms |
| `log()` | 16.7× | 11.7× | 15.8× | 17.4× | 7.28× | 4.65× | 5.93× | 6.51× | 204.9 ms | 3.57 s | 1.33 s |
| `tanh()` | 7.64× | 6.84× | 10.1× | 11.0× | 1.02× | **0.67×** | 0.92× | 1.41× | 187.6 ms | 2.06 s | 265.0 ms |
| `sqrt()` | 1.07× | 1.55× | 2.01× | 2.40× | 10.9× | 5.51× | 7.65× | 8.38× | 142.4 ms | 342.3 ms | 1.19 s |
| `abs()` | 0.92× | 2.12× | 2.02× | 2.57× | **0.72×** | **0.42×** | **0.51×** | **0.79×** | 123.5 ms | 317.4 ms | 97.7 ms |

### Arithmetic

| Operation | NumPy 8x100x100 | NumPy 16x256x256 | NumPy 32x512x512 | NumPy 64x1024x1024 | PyTorch 8x100x100 | PyTorch 16x256x256 | PyTorch 32x512x512 | PyTorch 64x1024x1024 | rmath | NumPy | PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `add` | 1.02× | 1.70× | 1.92× | 2.05× | **0.56×** | **0.52×** | **0.73×** | 1.78× | 161.2 ms | 330.3 ms | 286.5 ms |
| `mul` | 0.90× | 1.41× | 1.84× | 2.11× | **0.77×** | **0.38×** | **0.80×** | 1.85× | 155.9 ms | 328.6 ms | 288.8 ms |

### Reductions (whole array)

| Operation | NumPy 8x100x100 | NumPy 16x256x256 | NumPy 32x512x512 | NumPy 64x1024x1024 | PyTorch 8x100x100 | PyTorch 16x256x256 | PyTorch 32x512x512 | PyTorch 64x1024x1024 | rmath | NumPy | PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sum()` | 1.60× | 5.19× | 4.78× | 4.16× | 1.54× | 1.13× | 1.18× | 1.02× | 33.8 ms | 140.4 ms | 34.6 ms |
| `mean()` | 1.68× | 6.97× | 4.19× | 4.94× | 2.06× | 1.58× | 1.13× | 1.07× | 31.4 ms | 155.1 ms | 33.7 ms |
| `max()` | **0.67×** | 2.32× | 2.07× | 2.02× | **0.81×** | 0.93× | 0.98× | 1.11× | 22.6 ms | 45.8 ms | 25.1 ms |
| `min()` | **0.42×** | 2.29× | 2.03× | 2.30× | **0.42×** | 1.10× | 1.22× | 1.20× | 26.5 ms | 61.0 ms | 31.8 ms |
| `std()` | 2.62× | 5.98× | 11.4× | 13.4× | 2.00× | 1.43× | 1.41× | 1.67× | 49.9 ms | 666.2 ms | 83.0 ms |
| `var()` | 2.27× | 7.18× | 8.31× | 12.8× | 1.73× | 1.56× | 1.07× | 1.63× | 51.5 ms | 661.7 ms | 84.1 ms |

### Reductions along an axis

| Operation | NumPy 8x100x100 | NumPy 16x256x256 | NumPy 32x512x512 | NumPy 64x1024x1024 | PyTorch 8x100x100 | PyTorch 16x256x256 | PyTorch 32x512x512 | PyTorch 64x1024x1024 | rmath | NumPy | PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sum(axis=0)` | **0.58×** | 2.28× | 2.61× | 3.98× | **0.84×** | 2.17× | 1.73× | 3.28× | 26.4 ms | 104.9 ms | 86.4 ms |
| `sum(axis=1)` | 1.07× | 2.48× | 2.53× | 2.20× | **0.48×** | 2.02× | 1.87× | 2.85× | 24.8 ms | 54.5 ms | 70.6 ms |
| `sum(axis=2)` | 0.92× | 3.44× | 3.82× | 3.91× | **0.56×** | 1.12× | 1.21× | 1.27× | 28.2 ms | 110.3 ms | 35.9 ms |
| `mean(axis=0)` | 1.37× | 3.88× | 2.01× | 3.54× | 1.49× | 2.38× | 1.70× | 3.12× | 31.3 ms | 111.0 ms | 97.8 ms |
| `mean(axis=1)` | 1.18× | 3.47× | 2.74× | 2.43× | 1.15× | 1.80× | 1.94× | 3.09× | 27.5 ms | 66.8 ms | 84.9 ms |
| `mean(axis=2)` | 1.09× | 2.88× | 3.44× | 4.74× | 1.35× | 1.81× | 1.03× | 1.22× | 25.8 ms | 122.1 ms | 31.4 ms |
| `max(axis=0)` | **0.38×** | 0.91× | 2.16× | 1.56× | 1.14× | 2.38× | 4.12× | 5.80× | 53.5 ms | 83.6 ms | 310.2 ms |
| `max(axis=1)` | 1.16× | 3.89× | 2.59× | 1.94× | 1.28× | 4.94× | 4.60× | 16.6× | 37.5 ms | 72.5 ms | 621.8 ms |
| `max(axis=2)` | **0.57×** | 1.11× | 0.99× | 1.06× | **0.64×** | 0.97× | **0.88×** | **0.89×** | 75.9 ms | 80.4 ms | 67.4 ms |
| `min(axis=0)` | **0.34×** | 1.27× | 1.76× | 2.88× | 1.64× | 3.40× | 4.02× | 9.22× | 30.1 ms | 86.6 ms | 277.2 ms |
| `min(axis=1)` | **0.86×** | 1.59× | 3.29× | 2.50× | 0.98× | 3.06× | 3.17× | 19.9× | 22.4 ms | 55.8 ms | 444.8 ms |
| `min(axis=2)` | **0.59×** | 0.94× | 1.40× | 1.14× | **0.52×** | **0.83×** | 0.94× | 0.92× | 50.2 ms | 57.1 ms | 46.3 ms |
| `argmax(axis=0)` | 3.12× | 6.65× | 8.76× | 15.0× | 11.8× | 13.2× | 7.47× | 8.68× | 64.6 ms | 966.5 ms | 561.1 ms |
| `argmax(axis=1)` | 1.21× | 5.20× | 7.54× | 15.8× | 2.41× | 3.44× | 5.59× | 9.49× | 79.9 ms | 1.26 s | 758.1 ms |
| `argmax(axis=2)` | **0.61×** | 1.22× | **0.80×** | 1.48× | 1.85× | 2.33× | 2.06× | 2.36× | 54.5 ms | 80.7 ms | 128.6 ms |
| `argmin(axis=0)` | 2.78× | 7.30× | 5.83× | 13.9× | 10.2× | 10.1× | 7.84× | 8.61× | 71.1 ms | 985.1 ms | 612.2 ms |
| `argmin(axis=1)` | 1.66× | 8.92× | 7.21× | 20.0× | 3.85× | 4.89× | 5.19× | 9.85× | 53.3 ms | 1.06 s | 524.3 ms |
| `argmin(axis=2)` | **0.59×** | **0.84×** | 1.15× | 1.02× | 1.66× | 1.37× | 1.66× | 1.47× | 60.2 ms | 61.3 ms | 88.3 ms |

### Shape operations

| Operation | NumPy 8x100x100 | NumPy 16x256x256 | NumPy 32x512x512 | NumPy 64x1024x1024 | PyTorch 8x100x100 | PyTorch 16x256x256 | PyTorch 32x512x512 | PyTorch 64x1024x1024 | rmath | NumPy | PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `transpose` | **0.67×** | **0.59×** | 0.91× | 1.50× | 2.27× | 4.53× | 3.14× | 2.83× | 2 µs | 4 µs | 7 µs |
| `reshape` | **0.63×** | **0.88×** | **0.32×** | **0.39×** | 2.56× | 4.12× | 2.27× | 2.93× | 3 µs | 1 µs | 8 µs |
| `flatten` | 22.1× | 3221.6× | 15155.6× | 298791.6× | 2.10× | 3.82× | 2.67× | 10.5× | 1 µs | 298.8 ms | 10 µs |

## Reproduce

```bash
python benchmarks/comparisons_3d/run_all.py --out results_3d.json
python benchmarks/comparisons_3d/make_report_3d.py --in results_3d.json --out docs/benchmarks-3d.md
```

`--sizes 16x256x256`, `--only max_axis0,matmul` and `--threads N` run a subset; `--html report.html` also writes a standalone HTML report. PyTorch must be installed to include it.
