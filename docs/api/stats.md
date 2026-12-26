# rmath.stats

Descriptive and inferential statistics.

```python
import rmath.stats as rs

data = [1.0, 2.0, 3.0, 4.0, 5.0]
print(rs.describe(data))    # full summary dict
print(rs.mean(data))        # 3.0
print(rs.variance(data))    # 2.5
print(rs.std_dev(data))     # 1.5811...
print(rs.median(data))      # 3.0
```

## Classes

| Class | Description |
|-------|-------------|
| `Normal` | Normal distribution |
| `StudentT` | Student's t-distribution |
| `Poisson` | Poisson distribution |
| `Exponential` | Exponential distribution |

## Namespace

| Category | Names |
|----------|-------|
| **Central Tendency** | `mean`, `median`, `mode`, `geometric_mean`, `harmonic_mean` |
| **Spread** | `variance`, `std_dev`, `iqr`, `mad` |
| **Shape** | `skewness`, `kurtosis` |
| **Descriptive** | `describe`, `sum` |
| **Correlation & Regression** | `correlation`, `correlation_matrix`, `covariance`, `spearman_correlation`, `linear_regression` |
| **Hypothesis Testing** | `t_test_independent` (alias: `t_test`), `anova_oneway` |
| **Scores** | `z_scores` |

---

## Central Tendency

### mean

```text
rs.mean(data) -> float
```

Arithmetic mean.

- **Args:**
    - `data` (list[float]): Input values.

- **Returns:**
    - `float`: Arithmetic mean.

- **Example:**

```python
import rmath.stats as rs

rs.mean([1.0, 2.0, 3.0, 4.0, 5.0])
# 3.0
```

### median

```text
rs.median(data) -> float
```

Median (middle value).

- **Args:**
    - `data` (list[float]): Input values.

- **Returns:**
    - `float`: Median value.

- **Example:**

```python
import rmath.stats as rs

rs.median([1.0, 2.0, 3.0, 4.0, 5.0])
# 3.0
```

### mode

```text
rs.mode(data) -> float
```

Mode (most frequent value).

When several values are equally frequent, including when none repeats, the one
that appears first is returned, as `statistics.mode` does.

- **Args:**
    - `data` (list[float]): Input values.

- **Returns:**
    - `float`: Most frequent value.

- **Example:**

```python
import rmath.stats as rs

rs.mode([1.0, 1.0, 2.0, 3.0])
# 1.0
```

### geometric_mean

```text
rs.geometric_mean(data) -> float
```

Geometric mean — the nth root of the product of n values. The right mean for
ratios, growth rates and log-normal data.

- **Args:**
    - `data` (list[float] | Array): Input values.

- **Returns:**
    - `float`: Geometric mean.

- **Example:**

```python
import rmath.stats as st

d = [2.0, 8.0, 12.0, 4.0]
print('data          ', d)
print('geometric_mean', st.geometric_mean(d))
```

```
data           [2.0, 8.0, 12.0, 4.0]
geometric_mean 5.26429605180997
```

Accepts plain lists (ints included) and `Array` alike:

```python
import rmath.stats as st
import rmath.array as ra

print(st.geometric_mean([2, 8]))
print(st.geometric_mean(ra.Array([2.0, 8.0])))
```

```
4.0
4.0
```

### harmonic_mean

```text
rs.harmonic_mean(data) -> float
```

Harmonic mean — the reciprocal of the arithmetic mean of reciprocals. The
right mean for rates and speeds.

- **Args:**
    - `data` (list[float] | Array): Input values.

- **Returns:**
    - `float`: Harmonic mean.

- **Example:**

```python
import rmath.stats as st

d = [2.0, 8.0, 12.0, 4.0]
print('data          ', d)
print('harmonic_mean ', st.harmonic_mean(d))
```

```
data           [2.0, 8.0, 12.0, 4.0]
harmonic_mean  4.173913043478261
```

::: tip Order always holds
For the same data the three means satisfy
`harmonic <= geometric <= arithmetic` — here `4.174 <= 5.264 <= 6.5`.
:::

---

## Spread

### variance

```text
rs.variance(data) -> float
```

Sample variance.

- **Args:**
    - `data` (list[float]): Input values.

- **Returns:**
    - `float`: Sample variance (divides by N-1).

- **Example:**

```python
import rmath.stats as rs

rs.variance([1.0, 2.0, 3.0, 4.0, 5.0])
# 2.5
```

### std_dev

```text
rs.std_dev(data) -> float
```

Sample standard deviation (divides by N-1).

- **Args:**
    - `data` (list[float]): Input values.

- **Returns:**
    - `float`: Sample standard deviation.

- **Example:**

```python
import rmath.stats as rs

rs.std_dev([1.0, 2.0, 3.0, 4.0, 5.0])
# 1.5811...
```

### iqr

```text
rs.iqr(data) -> float
```

Interquartile range (Q3 - Q1).

- **Args:**
    - `data` (list[float]): Input values.

- **Returns:**
    - `float`: Q3 - Q1.

- **Example:**

```python
import rmath.stats as rs

rs.iqr([1.0, 2.0, 3.0, 4.0, 5.0])
# 2.0
```

### mad

```text
rs.mad(data) -> float
```

Median absolute deviation.

- **Args:**
    - `data` (list[float]): Input values.

- **Returns:**
    - `float`: Median absolute deviation from the median.

- **Example:**

```python
import rmath.stats as rs

rs.mad([1.0, 2.0, 3.0, 4.0, 5.0])
# 1.0
```

---

## Shape

### skewness

```text
rs.skewness(data) -> float
```

Skewness (asymmetry of the distribution).

- **Args:**
    - `data` (list[float]): Input values.

- **Returns:**
    - `float`: Bias-corrected sample skewness (G1). Zero for symmetric or constant data. Needs at least 3 values.

- **Example:**

```python
import rmath.stats as rs

rs.skewness([1.0, 2.0, 3.0, 4.0, 5.0])
# 0.0
```

### kurtosis

```text
rs.kurtosis(data) -> float
```

Excess kurtosis (tailedness relative to normal).

- **Args:**
    - `data` (list[float]): Input values.

- **Returns:**
    - `float`: Bias-corrected sample excess kurtosis (G2). Near zero for normal data, zero for constant data. Needs at least 4 values.

- **Example:**

```python
import rmath.stats as rs

rs.kurtosis([1.0, 2.0, 3.0, 4.0, 5.0])
# -1.2
```

---

## Descriptive

### describe

```text
rs.describe(data) -> dict
```

Full summary statistics.

- **Args:**
    - `data` (list[float]): Input values.

- **Returns:**
    - `dict`: Keys: `count`, `mean`, `variance`, `std`, `skewness`, `kurtosis`.

- **Example:**

```python
import rmath.stats as rs

rs.describe([1.0, 2.0, 3.0, 4.0, 5.0])
# {'count': 5.0, 'mean': 3.0, 'variance': 2.5, 'std': 1.5811, 'skewness': 0.0, 'kurtosis': -1.2}
```

### sum

```text
rs.sum(data) -> float
```

Sum of all values.

- **Args:**
    - `data` (list[float]): Input values.

- **Returns:**
    - `float`: Sum.

- **Example:**

```python
import rmath.stats as rs

rs.sum([1.0, 2.0, 3.0, 4.0, 5.0])
# 15.0
```

---

## Correlation & Regression

### correlation

```text
rs.correlation(x, y) -> float
```

Pearson correlation coefficient.

- **Args:**
    - `x` (list[float]): First variable.
    - `y` (list[float]): Second variable.

- **Returns:**
    - `float`: Pearson r in [-1, 1], or `nan` if either input is constant.

- **Example:**

```python
import rmath.stats as rs

rs.correlation([1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 4.0, 5.0, 4.0, 5.0])
# 0.7746
```

### correlation_matrix

```text
rs.correlation_matrix(arr) -> Array
```

Pairwise Pearson correlation matrix.

- **Args:**
    - `arr` (Array): 2D array where each row is a variable.

- **Returns:**
    - `Array`: Symmetric correlation matrix.

- **Example:**

```python
import rmath as rm
import rmath.stats as rs

data = rm.Array([[1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 4.0, 5.0, 4.0, 5.0]])
print(rs.correlation_matrix(data))
```

```
Array([
       [1.0, 0.774597],
       [0.774597, 1.0]], dtype=float64)
```

### covariance

```text
rs.covariance(x, y) -> float
```

Sample covariance.

- **Args:**
    - `x` (list[float]): First variable.
    - `y` (list[float]): Second variable.

- **Returns:**
    - `float`: Sample covariance (divides by N-1).

- **Example:**

```python
import rmath.stats as rs

rs.covariance([1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 4.0, 5.0, 4.0, 5.0])
# 1.5
```

### spearman_correlation

```text
rs.spearman_correlation(x, y) -> float
```

Spearman rank correlation.

- **Args:**
    - `x` (list[float]): First variable.
    - `y` (list[float]): Second variable.

- **Returns:**
    - `float`: Spearman rho in [-1, 1].

- **Example:**

```python
import rmath.stats as rs

rs.spearman_correlation([1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 4.0, 5.0, 4.0, 5.0])
# 0.7379
```

### linear_regression

```text
rs.linear_regression(x, y) -> dict
```

Simple linear regression (y = slope * x + intercept).

- **Args:**
    - `x` (list[float]): Independent variable.
    - `y` (list[float]): Dependent variable.

- **Returns:**
    - `dict`: Keys: `slope`, `intercept`, `r_squared`.

- **Example:**

```python
import rmath.stats as rs

rs.linear_regression([1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 4.0, 5.0, 4.0, 5.0])
# {'slope': 0.6, 'intercept': 2.2, 'r_squared': 0.6}
```

---

## Hypothesis Testing

### t_test_independent

```text
rs.t_test_independent(x, y) -> tuple
```

Independent two-sample t-test (Welch's — unequal variances assumed).

::: tip Alias
`t_test` is an **alias** of `t_test_independent` — the same function object.
Both names work and return identical results.
```python
import rmath.stats as st
print(st.t_test is st.t_test_independent)   # True
```
:::

- **Args:**
    - `x` (list[float]): First sample.
    - `y` (list[float]): Second sample.

- **Returns:**
    - `tuple`: (t_statistic, p_value).

- **Example:**

```python
import rmath.stats as st

a = [2.1, 3.5, 4.0, 5.2, 6.1]
b = [3.0, 3.9, 4.4, 5.0]
r = st.t_test(a, b)
print('type', type(r).__name__)
print(r)
```

```
type tuple
(0.12960411692693663, 0.900877335636)
```

### anova_oneway

```text
rs.anova_oneway(groups) -> AnovaResult
```

One-way ANOVA.

- **Args:**
    - `groups` (list[list[float]]): List of samples.

- **Returns:**
    - `AnovaResult`: unpacks as `(statistic, df_between, df_within)`.
    - `.statistic`, `.pvalue`, `.df_between`, `.df_within` are also available by name.

- **Example:**

```python
import rmath.stats as rs

result = rs.anova_oneway([[1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 4.0, 5.0, 4.0, 5.0]])
f, df_between, df_within = result    # 1.25, 1.0, 8.0
print(result.pvalue)                 # 0.295999...
```

---

## Scores

### z_scores

```text
rs.z_scores(data) -> list
```

Standardized z-scores.

- **Args:**
    - `data` (list[float]): Input values.

- **Returns:**
    - `list`: Z-scores (mean 0, std 1). All zeros for constant input.

- **Example:**

```python
import rmath.stats as rs

rs.z_scores([1.0, 2.0, 3.0, 4.0, 5.0])
# [-1.2649, -0.6325, 0.0, 0.6325, 1.2649]
```

---

## Benchmarks

rmath is not faster than SciPy for every operation. It excels at specific workloads:

| Operation | Speedup | Why |
|-----------|---------|-----|
| `median()` | 39x | Quickselect O(n) vs Python's O(n log n) sort |
| `describe()` | 22x | Single fused loop vs SciPy multi-pass |
| `correlation()` | 10x | Single-pass with early exit |
| `iqr()` | 1.8x | Fused sort + index vs SciPy two-pass |
| `spearman()` | 2.9x | Fused ranking + correlation |
| `linear_regression()` | 1.3x | Fused slope/intercept/r² |
| `mean()` | 0.9x | NumPy is already C-optimized; comparable |
| Distribution `cdf/pdf/ppf` | 386-898x | No Python call overhead per value |

For bulk reductions over large arrays (`mean`, `sum`), NumPy is already highly optimized and rmath is comparable — the bottleneck shifts to memory bandwidth, not compute.

The biggest wins are operations that require sorting or per-element Python callbacks in SciPy, where rmath's Rust kernel avoids the overhead entirely.

Run the full benchmark yourself:

```python
import time, random
import statistics as ps
import scipy.stats as sp
import numpy as np
import rmath as rm
import rmath.stats as rs

N = 100_000
PY = [random.gauss(100, 15) for _ in range(N)]
RM = rm.Vector(PY)
NP = np.array(PY)

def bench(label, rm_fn, py_fn, n_iter=1):
    for _ in range(3):
        rm_fn(); py_fn()
    rm_times, py_times = [], []
    for _ in range(5):
        t0 = time.perf_counter_ns()
        for _ in range(n_iter): rm_fn()
        rm_times.append((time.perf_counter_ns() - t0) / n_iter)
        t0 = time.perf_counter_ns()
        for _ in range(n_iter): py_fn()
        py_times.append((time.perf_counter_ns() - t0) / n_iter)
    rm_ns = sorted(rm_times)[len(rm_times) // 2]
    py_ns = sorted(py_times)[len(py_times) // 2]
    speedup = py_ns / rm_ns if rm_ns > 0 else float("inf")
    print(f"  {label:50s}  rmath={rm_ns/1e6:7.3f} ms  ref={py_ns/1e6:7.3f} ms  {speedup:.1f}x")

bench("median() N=1e5 (vs statistics)",
      lambda: rs.median(RM), lambda: ps.median(PY))
bench("describe() N=1e5 (vs SciPy)",
      lambda: rs.describe(RM), lambda: sp.describe(NP))
bench("correlation() N=1e5 (vs SciPy)",
      lambda: rs.correlation(RM, RM), lambda: sp.pearsonr(NP, NP))
bench("iqr() N=1e5 (vs SciPy)",
      lambda: rs.iqr(RM), lambda: sp.iqr(NP))
bench("spearman() N=1e4 (vs SciPy)",
      lambda: rs.spearman_correlation(RM.head(10000), RM.head(10000)),
      lambda: sp.spearmanr(NP[:10000], NP[:10000]))
bench("linear_regression() N=1e5 (vs SciPy)",
      lambda: rs.linear_regression(RM, RM.head(10000)), lambda: sp.linregress(NP[:10000], NP[:10000]))

# Distribution call overhead (single value, 1000 iterations)
rm_norm = rs.Normal(0, 1)
sp_norm = sp.norm(0, 1)
bench("Normal.cdf() x1000", lambda: rm_norm.cdf(1.96), lambda: sp_norm.cdf(1.96), n_iter=1000)
bench("Normal.ppf() x1000", lambda: rm_norm.ppf(0.975), lambda: sp_norm.ppf(0.975), n_iter=1000)

rm_t = rs.StudentT(0, 1, 10)
sp_t = sp.t(df=10, loc=0, scale=1)
bench("StudentT.pdf() x1000", lambda: rm_t.pdf(0), lambda: sp_t.pdf(0), n_iter=1000)
```
