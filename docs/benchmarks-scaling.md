---
title: Element-wise and reduction benchmarks
---

# Element-wise and reduction benchmarks

45 element-wise and reduction operations on `Vector` and `Array`, from 10 thousand to 10 million elements, against NumPy and plain Python lists. Each number is one call, the median of a few repeats, and the result stays an rmath or NumPy object (nothing is exported). Produced by [`benchmarks/scaling/run_scaling.py`](https://github.com/Ay-developerweb/rmath/blob/main/benchmarks/scaling/run_scaling.py). Matrix, N-D and Tensor workloads are on the [Matrix benchmarks](/benchmarks-matrix) page.

**Machine:** 8-thread Windows laptop (Windows-11-10.0.26300-SP0), Python 3.13.5, NumPy 2.5.2, release wheel of rmath 0.2.0. rmath used **8 threads**. NumPy's element-wise functions run on **one** thread, so a large part of rmath's lead at big sizes is parallelism: on a machine with fewer cores the lead is smaller (run with `--threads 2` to see it). One run on a laptop, so individual timings move by tens of percent between runs; treat anything within ±10 % as a tie.

## Summary: `Array` against NumPy

| Size | rmath faster | tie | rmath slower | Geometric-mean speed-up |
|---|---:|---:|---:|---:|
| 10K | 21 | 11 | 13 | 1.37× |
| 100K | 34 | 2 | 9 | 2.05× |
| 1M | 42 | 3 | 0 | 3.39× |
| 10M | 44 | 0 | 1 | 4.22× |

- **At 10 million elements** rmath is faster on 44 of 45 operations (geometric mean 4.2×). Biggest gains: `pow(3)` 60×, `exp2()` 21×, `cos()` 16×, `sin()` 13×, `exp()` 11×. Slower than NumPy: `norm()` (0.81×).
- **At 10 thousand elements** it is a different picture: 21 faster, 11 ties, 13 slower (slowest: `ceil()`, `floor()`, `sub`, `add`). A Python call into Rust costs a few microseconds, which dominates when the work itself takes about ten. From about 100 thousand elements up, rmath is ahead on most operations.
- **Against plain Python lists** at 1 million elements, `Array` is 68× faster (geometric mean).
- **`Vector` and `Array` behave alike**: at 10 million elements `Vector` is faster than NumPy on 43 of 45 operations (geometric mean 4.2×).
- **Numerics:** every operation agrees with NumPy within 1e-5 on the sampled checks.

## Speed-up against NumPy, by operation

`Array` time divided into NumPy's time; above 1× rmath is faster, **bold** marks rmath slower than NumPy by more than 10 %. The last two columns are the absolute times at 10 million elements.

### Element-wise

| Operation | 10K | 100K | 1M | 10M | rmath at 10M | NumPy at 10M |
|---|---:|---:|---:|---:|---:|---:|
| `abs()` | **0.84×** | 1.38× | 2.37× | 2.69× | 15.4 ms | 41.3 ms |
| `neg()` | 1.03× | **0.59×** | 2.40× | 3.47× | 12.4 ms | 42.9 ms |
| `sqrt()` | **0.64×** | 1.24× | 1.87× | 2.74× | 17.0 ms | 46.6 ms |
| `exp()` | 4.11× | 10.1× | 7.67× | 11.4× | 20.8 ms | 236.5 ms |
| `log()` | 1.61× | 4.98× | 7.78× | 8.49× | 26.6 ms | 225.6 ms |
| `sin()` | 3.18× | 8.86× | 10.1× | 12.6× | 15.9 ms | 200.6 ms |
| `cos()` | 4.15× | 9.63× | 8.07× | 15.6× | 16.3 ms | 254.4 ms |
| `tan()` | 1.00× | 2.15× | 3.58× | 5.77× | 58.2 ms | 335.5 ms |
| `tanh()` | 2.77× | 10.8× | 8.80× | 8.97× | 39.8 ms | 357.4 ms |
| `sigmoid()` | 4.81× | 4.87× | 3.77× | 2.97× | 113.3 ms | 336.4 ms |
| `floor()` | **0.25×** | **0.70×** | 1.53× | 2.49× | 16.7 ms | 41.7 ms |
| `ceil()` | **0.19×** | **0.36×** | 1.46× | 1.92× | 21.4 ms | 41.2 ms |
| `round()` | **0.54×** | **0.45×** | 1.91× | 1.98× | 21.0 ms | 41.5 ms |
| `signum()` | 1.25× | 1.22× | 3.09× | 4.11× | 12.8 ms | 52.4 ms |
| `recip()` | 1.09× | 1.24× | 1.98× | 2.55× | 11.5 ms | 29.3 ms |
| `exp2()` | 4.77× | 8.54× | 8.52× | 21.5× | 37.7 ms | 811.2 ms |
| `log2()` | 1.84× | 3.55× | 4.19× | 7.04× | 75.0 ms | 527.9 ms |
| `log10()` | 0.98× | 2.56× | 4.44× | 4.40× | 53.0 ms | 233.3 ms |
| `log1p()` | 1.02× | 2.44× | 3.00× | 3.52× | 63.2 ms | 222.4 ms |
| `expm1()` | 1.09× | 3.08× | 4.06× | 6.64× | 56.7 ms | 376.8 ms |
| `cbrt()` | **0.81×** | 1.64× | 4.09× | 4.96× | 155.5 ms | 771.6 ms |
| `sinh()` | 1.88× | 1.95× | 4.00× | 5.58× | 67.3 ms | 375.6 ms |
| `cosh()` | 1.02× | 3.40× | 3.66× | 4.12× | 77.0 ms | 317.8 ms |
| `asin()` | 1.03× | 2.26× | 4.17× | 5.27× | 62.3 ms | 328.5 ms |
| `acos()` | 1.33× | 2.74× | 2.98× | 5.69× | 63.8 ms | 362.9 ms |
| `atan()` | 1.05× | 2.43× | 4.97× | 5.14× | 63.4 ms | 325.7 ms |
| `sort()` | **0.61×** | 1.26× | 1.31× | 1.65× | 339.3 ms | 561.2 ms |
| `pow(2)` | 4.51× | 6.09× | 6.51× | 4.89× | 10.4 ms | 51.0 ms |
| `pow(3)` | 40.7× | 25.3× | 35.4× | 59.5× | 12.6 ms | 749.1 ms |
| `pow(0.5)` | **0.65×** | 1.05× | 2.10× | 3.00× | 15.5 ms | 46.4 ms |
| `add` | **0.52×** | 1.20× | 2.12× | 3.22× | 13.8 ms | 44.3 ms |
| `sub` | **0.38×** | 1.04× | 2.52× | 2.99× | 12.0 ms | 35.8 ms |
| `mul` | **0.53×** | **0.64×** | 2.57× | 2.58× | 15.5 ms | 40.1 ms |
| `div` | 0.98× | 1.35× | 2.18× | 2.80× | 12.9 ms | 36.1 ms |

### Reductions

| Operation | 10K | 100K | 1M | 10M | rmath at 10M | NumPy at 10M |
|---|---:|---:|---:|---:|---:|---:|
| `sum()` | 2.83× | 1.85× | 3.70× | 2.73× | 8.8 ms | 23.9 ms |
| `mean()` | 2.70× | 2.13× | 4.01× | 4.26× | 4.8 ms | 20.3 ms |
| `min()` | 1.19× | **0.56×** | 1.26× | 1.91× | 4.2 ms | 7.9 ms |
| `max()` | 1.05× | **0.54×** | 1.64× | 1.48× | 7.0 ms | 10.5 ms |
| `std()` | 6.10× | 3.74× | 10.7× | 9.45× | 11.1 ms | 104.6 ms |
| `var()` | 5.62× | 2.22× | 10.5× | 11.0× | 8.9 ms | 97.5 ms |
| `argmin()` | **0.55×** | **0.33×** | 0.93× | 1.89× | 7.7 ms | 14.4 ms |
| `argmax()` | **0.54×** | **0.33×** | 0.97× | 1.67× | 8.2 ms | 13.7 ms |
| `norm()` | 1.16× | 3.53× | 1.05× | **0.81×** | 6.7 ms | 5.5 ms |
| `prod()` | 1.26× | 3.97× | 3.42× | 2.90× | 9.5 ms | 27.5 ms |
| `median()` | 2.72× | 3.70× | 2.85× | 2.68× | 73.6 ms | 197.0 ms |

## Reproduce

```bash
python benchmarks/scaling/run_scaling.py --out results_scaling.json
python benchmarks/scaling/make_report_scaling.py --in results_scaling.json --out docs/benchmarks-scaling.md
```

`--threads N` limits rmath's threads (use `--threads 2` to compare against a small machine), `--sizes 1M,10M` and `--only exp,sum` run a subset. The core count is stored in the JSON next to the timings.
