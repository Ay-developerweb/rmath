---
title: Element-wise and reduction benchmarks
---

# Element-wise and reduction benchmarks

45 element-wise and reduction operations on `Vector` and `Array`, from 10 thousand to 10 million elements, against NumPy and plain Python lists. Each number is one call, the median of a few repeats, and the result stays an rmath or NumPy object (nothing is exported). Produced by [`benchmarks/scaling/run_scaling.py`](https://github.com/Ay-developerweb/rmath/blob/main/benchmarks/scaling/run_scaling.py). Matrix, N-D and Tensor workloads are on the [Matrix benchmarks](/benchmarks-matrix) page.

**Machine:** 8 logical CPUs (Windows-11-10.0.26300-SP0), Python 3.13.5, NumPy 2.6.0, release wheel of rmath 0.2.5. rmath used **8 threads**. NumPy's element-wise functions run on **one** thread, so a large part of rmath's lead at big sizes is parallelism: on a machine with fewer cores the lead is smaller (run with `--threads 2` to see it). One run on a laptop, so individual timings move by tens of percent between runs; treat anything within ±10 % as a tie.

## Summary: `Array` against NumPy

| Size | rmath faster | tie | rmath slower | Geometric-mean speed-up |
|---|---:|---:|---:|---:|
| 10K | 17 | 12 | 16 | 1.18× |
| 100K | 34 | 1 | 10 | 2.25× |
| 1M | 44 | 0 | 1 | 3.68× |
| 10M | 44 | 0 | 1 | 3.62× |

- **At 10 million elements** rmath is faster on 44 of 45 operations (geometric mean 3.6×). Biggest gains: `pow(3)` 24×, `exp2()` 17×, `var()` 11×, `tanh()` 10×, `std()` 10×. Slower than NumPy: `round()` (0.75×).
- **At 10 thousand elements** it is a different picture: 17 faster, 12 ties, 16 slower (slowest: `round()`, `floor()`, `ceil()`, `argmin()`). A Python call into Rust costs a few microseconds, which dominates when the work itself takes about ten. From about 100 thousand elements up, rmath is ahead on most operations.
- **Against plain Python lists** at 1 million elements, `Array` is 62× faster (geometric mean).
- **`Vector` and `Array` behave alike**: at 10 million elements `Vector` is faster than NumPy on 40 of 41 operations (geometric mean 3.8×).
- **Numerics:** every operation agrees with NumPy within 1e-5 on the sampled checks.

## Speed-up against NumPy, by operation

`Array` time divided into NumPy's time; above 1× rmath is faster, **bold** marks rmath slower than NumPy by more than 10 %. The last two columns are the absolute times at 10 million elements.

### Element-wise

| Operation | 10K | 100K | 1M | 10M | rmath at 10M | NumPy at 10M |
|---|---:|---:|---:|---:|---:|---:|
| `abs()` | **0.79×** | 1.21× | 2.88× | 2.43× | 12.0 ms | 29.2 ms |
| `neg()` | **0.72×** | **0.67×** | 2.51× | 2.41× | 10.9 ms | 26.4 ms |
| `sqrt()` | 1.03× | 1.42× | 2.19× | 2.51× | 10.6 ms | 26.6 ms |
| `exp()` | 2.09× | 5.66× | 8.67× | 6.97× | 11.2 ms | 78.1 ms |
| `log()` | 1.64× | 4.68× | 7.94× | 6.41× | 16.1 ms | 103.4 ms |
| `sin()` | 2.45× | 4.44× | 7.78× | 8.30× | 12.0 ms | 99.5 ms |
| `cos()` | 2.90× | 8.02× | 12.6× | 7.19× | 11.8 ms | 84.7 ms |
| `tan()` | 1.02× | 4.76× | 2.50× | 3.78× | 33.3 ms | 126.0 ms |
| `tanh()` | 3.06× | 12.7× | 13.1× | 10.1× | 13.7 ms | 138.1 ms |
| `sigmoid()` | 2.68× | 2.79× | 4.33× | 3.51× | 81.1 ms | 284.7 ms |
| `floor()` | **0.20×** | **0.75×** | 1.70× | 2.20× | 10.1 ms | 22.1 ms |
| `ceil()` | **0.21×** | **0.59×** | 1.94× | 2.13× | 10.1 ms | 21.5 ms |
| `round()` | **0.07×** | **0.17×** | **0.89×** | **0.75×** | 49.5 ms | 36.9 ms |
| `signum()` | 1.49× | 1.96× | 2.22× | 3.74× | 11.6 ms | 43.2 ms |
| `recip()` | 1.07× | 1.65× | 2.23× | 3.32× | 11.9 ms | 39.5 ms |
| `exp2()` | 4.40× | 17.5× | 12.4× | 16.7× | 33.7 ms | 562.3 ms |
| `log2()` | 1.04× | 3.74× | 4.31× | 3.92× | 73.1 ms | 286.3 ms |
| `log10()` | 1.01× | 4.70× | 3.45× | 3.90× | 47.7 ms | 186.4 ms |
| `log1p()` | 1.04× | 2.18× | 4.12× | 4.39× | 51.3 ms | 225.1 ms |
| `expm1()` | 1.01× | 4.05× | 4.31× | 4.79× | 53.9 ms | 258.3 ms |
| `cbrt()` | **0.53×** | 2.99× | 4.20× | 4.84× | 131.7 ms | 637.8 ms |
| `sinh()` | 1.03× | 1.90× | 3.95× | 3.66× | 35.3 ms | 129.3 ms |
| `cosh()` | 0.96× | 3.70× | 3.83× | 3.42× | 39.8 ms | 136.2 ms |
| `asin()` | 1.05× | 2.51× | 5.02× | 3.83× | 37.8 ms | 144.9 ms |
| `acos()` | 1.07× | 6.32× | 5.88× | 4.11× | 34.1 ms | 140.5 ms |
| `atan()` | 1.04× | 4.06× | 5.34× | 3.69× | 38.0 ms | 140.3 ms |
| `sort()` | **0.52×** | 1.16× | 1.26× | 1.21× | 190.7 ms | 230.9 ms |
| `pow(2)` | 4.42× | 10.00× | 3.79× | 5.26× | 10.9 ms | 57.6 ms |
| `pow(3)` | 38.5× | 65.6× | 23.5× | 24.0× | 11.6 ms | 277.3 ms |
| `pow(0.5)` | **0.52×** | 1.37× | 2.97× | 2.64× | 10.8 ms | 28.5 ms |
| `add` | **0.57×** | **0.87×** | 2.43× | 2.29× | 13.6 ms | 31.1 ms |
| `sub` | **0.64×** | **0.81×** | 2.19× | 1.86× | 15.6 ms | 29.0 ms |
| `mul` | **0.59×** | 1.00× | 1.95× | 2.05× | 14.6 ms | 30.0 ms |
| `div` | **0.86×** | 1.20× | 2.22× | 2.11× | 14.4 ms | 30.5 ms |

### Reductions

| Operation | 10K | 100K | 1M | 10M | rmath at 10M | NumPy at 10M |
|---|---:|---:|---:|---:|---:|---:|
| `sum()` | 1.82× | 1.72× | 3.97× | 4.97× | 3.1 ms | 15.7 ms |
| `mean()` | 3.67× | 2.12× | 3.50× | 4.89× | 3.2 ms | 15.7 ms |
| `min()` | **0.67×** | **0.60×** | 2.51× | 2.78× | 3.1 ms | 8.7 ms |
| `max()` | **0.79×** | **0.60×** | 2.08× | 2.11× | 3.1 ms | 6.6 ms |
| `std()` | 6.03× | 3.00× | 16.1× | 10.1× | 6.8 ms | 68.5 ms |
| `var()` | 5.75× | 2.85× | 15.9× | 10.8× | 6.5 ms | 70.3 ms |
| `argmin()` | **0.38×** | **0.34×** | 1.25× | 2.03× | 3.7 ms | 7.4 ms |
| `argmax()` | **0.42×** | **0.34×** | 2.06× | 2.20× | 3.6 ms | 7.9 ms |
| `norm()` | 2.21× | 3.75× | 1.43× | 1.25× | 4.0 ms | 5.0 ms |
| `prod()` | 1.12× | 3.66× | 3.95× | 2.51× | 8.7 ms | 21.9 ms |
| `median()` | 3.00× | 2.91× | 1.99× | 1.99× | 76.4 ms | 152.4 ms |

## Reproduce

```bash
python benchmarks/scaling/run_scaling.py --out results_scaling.json
python benchmarks/scaling/make_report_scaling.py --in results_scaling.json --out docs/benchmarks-scaling.md
```

`--threads N` limits rmath's threads (use `--threads 2` to compare against a small machine), `--sizes 1M,10M` and `--only exp,sum` run a subset. The core count is stored in the JSON next to the timings.
