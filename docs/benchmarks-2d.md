---
title: 2D benchmarks against NumPy and PyTorch
---

# 2D benchmarks against NumPy and PyTorch

41 operations on square matrices from 100x100 to 2000x2000, comparing `rmath.Array` and `rmath.Tensor` with NumPy and PyTorch (CPU). Each number is one call, the median of several repeats. Produced by [`benchmarks/comparisons_2d/run_all.py`](https://github.com/Ay-developerweb/rmath/blob/main/benchmarks/comparisons_2d/run_all.py). Element-wise and reduction scaling on `Vector`/`Array` is on the [Element-wise and reductions](/benchmarks-scaling) page.

**Machine:** 8-thread Windows laptop, rmath used **8 threads**, all libraries at their default thread counts. One run, and laptop timings move by tens of percent between runs, so anything within ±10 % is counted as a tie. All results agree with NumPy (allclose) on the correctness check. `solve()` is timed with an identity matrix as `A`, so it measures the factor-and-solve path, not a hard system.

## Summary

### `Array` against NumPy

| Size | rmath faster | tie | rmath slower | Geometric-mean speed-up |
|---|---:|---:|---:|---:|
| 100x100 | 25 | 4 | 12 | 1.47× |
| 500x500 | 30 | 0 | 11 | 1.70× |
| 1000x1000 | 34 | 1 | 6 | 2.21× |
| 2000x2000 | 33 | 3 | 5 | 2.38× |

Over all 164 cases `Array` is faster than NumPy in 122.

### `Array` against PyTorch

| Size | rmath faster | tie | rmath slower | Geometric-mean speed-up |
|---|---:|---:|---:|---:|
| 100x100 | 29 | 1 | 11 | 1.87× |
| 500x500 | 16 | 1 | 24 | 0.69× |
| 1000x1000 | 20 | 2 | 19 | 1.04× |
| 2000x2000 | 18 | 4 | 19 | 1.17× |

Over all 164 cases `Array` is faster than PyTorch in 83.

`Tensor` tracks `Array` closely (at 2000x2000: 33 faster than NumPy, geometric mean 2.28×).

## What stands out

- **Reductions** are the strongest area: along an axis at 2000x2000 `Array` is 2.9× faster than NumPy (geometric mean), and ahead of PyTorch in every one of these cases at 1000² and above.
- **Element-wise math** (`sin()`, `cos()`, `exp()`, `log()`, `tanh()`, ...) is 4.9× faster than NumPy at 2000x2000 but 2.0× *slower* than PyTorch, which uses vectorised kernels.
- **Matrix multiply** is not a win: at 2000x2000 `Array` is 0.93× NumPy's speed (and behind PyTorch). This is an open performance item.
- **Linear algebra** is mixed: `qr`, `svd` and `cholesky` are ahead of NumPy at most sizes, while `det`, `slogdet`, `solve` and `eigh` are behind it at some large sizes. PyTorch is ahead on most of these.
- **At 100² (10 thousand elements)** call overhead dominates: rmath is ahead on most reductions and linalg, and behind on trivial element-wise and shape operations, where every call costs a few microseconds.

## Speed-up by operation

`Array` against each library: time of the other library divided by rmath's time. Above 1× rmath is faster; **bold** is rmath slower by more than 10 %. The last three columns are absolute times at 2000x2000.

### Matrix multiply

| Operation | NumPy 100² | NumPy 500² | NumPy 1000² | NumPy 2000² | PyTorch 100² | PyTorch 500² | PyTorch 1000² | PyTorch 2000² | rmath | NumPy | PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `matmul` | 1.07× | **0.89×** | **0.87×** | 0.93× | **0.78×** | **0.77×** | **0.86×** | **0.86×** | 232.5 ms | 216.1 ms | 201.0 ms |

### Element-wise math

| Operation | NumPy 100² | NumPy 500² | NumPy 1000² | NumPy 2000² | PyTorch 100² | PyTorch 500² | PyTorch 1000² | PyTorch 2000² | rmath | NumPy | PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sin()` | 3.73× | 6.15× | 8.58× | 9.29× | **0.72×** | **0.41×** | **0.73×** | **0.72×** | 11.3 ms | 105.0 ms | 8.1 ms |
| `cos()` | 2.82× | 5.44× | 7.63× | 10.4× | **0.60×** | **0.34×** | **0.37×** | **0.79×** | 11.2 ms | 116.4 ms | 8.9 ms |
| `exp()` | 1.29× | 5.40× | 5.74× | 5.73× | **0.73×** | **0.25×** | **0.42×** | **0.39×** | 14.3 ms | 82.0 ms | 5.6 ms |
| `log()` | 2.01× | 5.00× | 7.29× | 4.69× | **0.49×** | **0.38×** | **0.49×** | **0.28×** | 16.0 ms | 75.1 ms | 4.5 ms |
| `tanh()` | 2.62× | 7.08× | 13.6× | 9.29× | **0.59×** | **0.23×** | **0.62×** | **0.67×** | 13.9 ms | 129.2 ms | 9.3 ms |
| `sqrt()` | **0.85×** | 1.36× | 1.41× | 1.81× | 2.00× | **0.33×** | **0.46×** | **0.42×** | 11.8 ms | 21.4 ms | 5.0 ms |
| `abs()` | **0.75×** | **0.86×** | 1.72× | 1.64× | 1.58× | **0.06×** | **0.31×** | **0.48×** | 11.2 ms | 18.4 ms | 5.4 ms |

### Arithmetic

| Operation | NumPy 100² | NumPy 500² | NumPy 1000² | NumPy 2000² | PyTorch 100² | PyTorch 500² | PyTorch 1000² | PyTorch 2000² | rmath | NumPy | PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `add` | **0.54×** | **0.67×** | 1.46× | 2.22× | 1.20× | **0.26×** | **0.43×** | **0.79×** | 11.6 ms | 25.7 ms | 9.2 ms |
| `mul` | **0.63×** | **0.64×** | 1.58× | 1.83× | 1.16× | **0.09×** | **0.81×** | **0.74×** | 12.1 ms | 22.1 ms | 9.0 ms |

### Reductions (whole array)

| Operation | NumPy 100² | NumPy 500² | NumPy 1000² | NumPy 2000² | PyTorch 100² | PyTorch 500² | PyTorch 1000² | PyTorch 2000² | rmath | NumPy | PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sum()` | 2.90× | 1.28× | 4.18× | 5.48× | 3.12× | 1.03× | **0.66×** | **0.71×** | 2.1 ms | 11.5 ms | 1.5 ms |
| `mean()` | 4.22× | 1.94× | 7.38× | 4.60× | 4.81× | 1.17× | 1.29× | 1.07× | 1.5 ms | 6.9 ms | 1.6 ms |
| `max()` | 1.06× | **0.56×** | 3.23× | 2.56× | 1.61× | **0.41×** | 1.35× | 0.94× | 1.6 ms | 4.1 ms | 1.5 ms |
| `min()` | 1.07× | **0.50×** | 1.54× | 2.33× | 1.51× | **0.18×** | 0.90× | 1.00× | 1.5 ms | 3.5 ms | 1.5 ms |
| `std()` | 4.85× | 6.02× | 9.17× | 12.4× | 5.18× | **0.69×** | 1.83× | 1.83× | 3.0 ms | 37.3 ms | 5.5 ms |
| `var()` | 5.46× | 5.11× | 8.09× | 13.1× | 5.30× | **0.55×** | 1.09× | 1.13× | 3.0 ms | 39.3 ms | 3.4 ms |

### Reductions along an axis

| Operation | NumPy 100² | NumPy 500² | NumPy 1000² | NumPy 2000² | PyTorch 100² | PyTorch 500² | PyTorch 1000² | PyTorch 2000² | rmath | NumPy | PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sum(axis=0)` | 1.91× | 1.47× | 2.34× | 3.67× | 2.35× | 1.14× | 1.90× | 2.27× | 1.5 ms | 5.5 ms | 3.4 ms |
| `sum(axis=1)` | 2.77× | 3.62× | 4.45× | 4.60× | 3.38× | 1.37× | 1.37× | 1.07× | 1.5 ms | 6.9 ms | 1.6 ms |
| `mean(axis=0)` | 3.13× | 1.38× | 3.19× | 2.38× | 4.36× | 1.38× | 2.17× | 2.12× | 1.6 ms | 3.8 ms | 3.4 ms |
| `mean(axis=1)` | 3.17× | 3.34× | 7.00× | 4.93× | 6.42× | 1.15× | 1.27× | 1.14× | 1.4 ms | 6.9 ms | 1.6 ms |
| `max(axis=0)` | 2.46× | **0.66×** | 1.34× | 1.29× | 6.21× | **0.87×** | 3.31× | 4.13× | 3.1 ms | 4.0 ms | 12.8 ms |
| `max(axis=1)` | 1.85× | 1.75× | 2.38× | 2.94× | 2.94× | 2.07× | 2.05× | 1.44× | 1.6 ms | 4.7 ms | 2.3 ms |
| `min(axis=0)` | 1.99× | **0.64×** | 1.68× | 1.48× | 2.68× | **0.51×** | 4.25× | 6.07× | 2.7 ms | 4.0 ms | 16.4 ms |
| `min(axis=1)` | 2.90× | 2.38× | 2.44× | 2.63× | 2.21× | 1.82× | 1.37× | 1.63× | 1.6 ms | 4.2 ms | 2.6 ms |
| `argmax(axis=0)` | 1.24× | 7.24× | 3.12× | 5.18× | 6.04× | 2.62× | 1.76× | 1.20× | 16.4 ms | 85.0 ms | 19.6 ms |
| `argmax(axis=1)` | **0.50×** | 1.23× | 2.25× | 1.96× | 3.89× | 2.47× | 2.70× | 3.30× | 2.3 ms | 4.5 ms | 7.6 ms |
| `argmin(axis=0)` | 0.93× | 6.62× | 3.33× | 5.49× | 7.67× | 2.00× | 1.24× | 1.31× | 15.0 ms | 82.3 ms | 19.6 ms |
| `argmin(axis=1)` | 1.11× | 1.30× | 2.29× | 2.35× | 4.10× | 2.93× | 4.20× | 3.17× | 2.3 ms | 5.4 ms | 7.3 ms |

### Linear algebra

| Operation | NumPy 100² | NumPy 500² | NumPy 1000² | NumPy 2000² | PyTorch 100² | PyTorch 500² | PyTorch 1000² | PyTorch 2000² | rmath | NumPy | PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `trace()` | 5.21× | 3.87× | 2.39× | 1.18× | 5.05× | 5.61× | 3.57× | 1.75× | 37 µs | 44 µs | 65 µs |
| `frobenius_norm` | 1.18× | 1.48× | 1.50× | 1.06× | 2.19× | 1.89× | 1.95× | 3.06× | 1.6 ms | 1.7 ms | 4.9 ms |
| `inv()` | 5.54× | 1.62× | 0.98× | 1.04× | **0.54×** | **0.31×** | **0.43×** | **0.51×** | 624.3 ms | 650.8 ms | 319.7 ms |
| `det()` | **0.53×** | 1.59× | **0.83×** | 1.52× | 1.02× | **0.21×** | **0.23×** | **0.50×** | 208.9 ms | 317.0 ms | 104.1 ms |
| `slogdet()` | **0.50×** | 4.33× | 1.92× | **0.63×** | 1.43× | **0.38×** | **0.33×** | **0.36×** | 246.7 ms | 155.1 ms | 90.0 ms |
| `svd()` | 1.65× | 2.24× | 1.32× | 1.22× | **0.83×** | **0.50×** | **0.73×** | **0.75×** | 5.93 s | 7.25 s | 4.47 s |
| `eigh()` | **0.72×** | 1.75× | 1.23× | **0.85×** | **0.33×** | **0.62×** | **0.58×** | **0.71×** | 2.71 s | 2.30 s | 1.93 s |
| `qr()` | 1.29× | 2.12× | 1.17× | 1.78× | **0.58×** | **0.36×** | **0.51×** | **0.76×** | 935.9 ms | 1.67 s | 708.4 ms |
| `solve()` | 4.64× | 1.17× | **0.77×** | 1.20× | **0.59×** | **0.35×** | **0.61×** | **0.73×** | 637.6 ms | 767.2 ms | 465.7 ms |
| `cholesky()` | **0.64×** | 1.18× | 1.25× | 1.53× | 1.23× | **0.22×** | **0.27×** | **0.61×** | 107.0 ms | 164.1 ms | 65.6 ms |

### Shape operations

| Operation | NumPy 100² | NumPy 500² | NumPy 1000² | NumPy 2000² | PyTorch 100² | PyTorch 500² | PyTorch 1000² | PyTorch 2000² | rmath | NumPy | PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `transpose` | **0.25×** | **0.33×** | **0.48×** | **0.50×** | 3.50× | 5.10× | 3.81× | 7.39× | 2 µs | 1 µs | 13 µs |
| `reshape` | **0.44×** | **0.26×** | **0.27×** | **0.77×** | 1.78× | 1.74× | 2.78× | 6.90× | 3 µs | 2 µs | 21 µs |
| `flatten` | **0.30×** | **0.20×** | **0.28×** | **0.64×** | 3.81× | 2.48× | 2.25× | 3.29× | 3 µs | 2 µs | 9 µs |

## Reproduce

```bash
python benchmarks/comparisons_2d/run_all.py --out results_2d.json
python benchmarks/comparisons_2d/make_report_2d.py --in results_2d.json --out docs/benchmarks-2d.md
```

`--sizes 1000,2000` and `--only matmul,inv` run a subset, `--threads N` limits rmath's threads, and `--html report.html` also writes a standalone HTML report. PyTorch must be installed to include it.
