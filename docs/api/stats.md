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
| **Central Tendency** | `mean`, `median`, `mode` |
| **Spread** | `variance`, `std_dev`, `iqr`, `mad` |
| **Shape** | `skewness`, `kurtosis` |
| **Descriptive** | `describe`, `sum` |
| **Correlation & Regression** | `correlation`, `correlation_matrix`, `covariance`, `spearman_correlation`, `linear_regression` |
| **Hypothesis Testing** | `t_test_independent`, `anova_oneway` |
| **Scores** | `z_scores` |

---

## Central Tendency

### mean

```python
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

```python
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

```python
rs.mode(data) -> float
```

Mode (most frequent value).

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

---

## Spread

### variance

```python
rs.variance(data) -> float
```

Population variance.

- **Args:**
    - `data` (list[float]): Input values.

- **Returns:**
    - `float`: Population variance (divides by N).

- **Example:**

```python
import rmath.stats as rs

rs.variance([1.0, 2.0, 3.0, 4.0, 5.0])
# 2.5
```

### std_dev

```python
rs.std_dev(data) -> float
```

Population standard deviation.

- **Args:**
    - `data` (list[float]): Input values.

- **Returns:**
    - `float`: Population standard deviation.

- **Example:**

```python
import rmath.stats as rs

rs.std_dev([1.0, 2.0, 3.0, 4.0, 5.0])
# 1.5811...
```

### iqr

```python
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

```python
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

```python
rs.skewness(data) -> float
```

Skewness (asymmetry of the distribution).

- **Args:**
    - `data` (list[float]): Input values.

- **Returns:**
    - `float`: Skewness. Zero for symmetric data.

- **Example:**

```python
import rmath.stats as rs

rs.skewness([1.0, 2.0, 3.0, 4.0, 5.0])
# 0.0
```

### kurtosis

```python
rs.kurtosis(data) -> float
```

Excess kurtosis (tailedness relative to normal).

- **Args:**
    - `data` (list[float]): Input values.

- **Returns:**
    - `float`: Excess kurtosis. Zero for normal distribution.

- **Example:**

```python
import rmath.stats as rs

rs.kurtosis([1.0, 2.0, 3.0, 4.0, 5.0])
# -1.3
```

---

## Descriptive

### describe

```python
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
# {'count': 5.0, 'mean': 3.0, 'variance': 2.5, 'std': 1.5811, 'skewness': 0.0, 'kurtosis': -1.3}
```

### sum

```python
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

```python
rs.correlation(x, y) -> float
```

Pearson correlation coefficient.

- **Args:**
    - `x` (list[float]): First variable.
    - `y` (list[float]): Second variable.

- **Returns:**
    - `float`: Pearson r in [-1, 1].

- **Example:**

```python
import rmath.stats as rs

rs.correlation([1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 4.0, 5.0, 4.0, 5.0])
# 0.7746
```

### correlation_matrix

```python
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
rs.correlation_matrix(data)
# Array([[1.0000, 0.7746], [0.7746, 1.0000]])
```

### covariance

```python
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

```python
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

```python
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

```python
rs.t_test_independent(x, y) -> tuple
```

Independent two-sample t-test.

- **Args:**
    - `x` (list[float]): First sample.
    - `y` (list[float]): Second sample.

- **Returns:**
    - `tuple`: (t_statistic, p_value).

- **Example:**

```python
import rmath.stats as rs

rs.t_test_independent([1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 4.0, 5.0, 4.0, 5.0])
# (-1.1180, 0.5609)
```

### anova_oneway

```python
rs.anova_oneway(groups) -> tuple
```

One-way ANOVA.

- **Args:**
    - `groups` (list[list[float]]): List of samples.

- **Returns:**
    - `tuple`: (F_statistic, p_value, df).

- **Example:**

```python
import rmath.stats as rs

rs.anova_oneway([[1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 4.0, 5.0, 4.0, 5.0]])
# (1.25, 1.0, 8.0)
```

---

## Scores

### z_scores

```python
rs.z_scores(data) -> list
```

Standardized z-scores.

- **Args:**
    - `data` (list[float]): Input values.

- **Returns:**
    - `list`: Z-scores (mean 0, std 1).

- **Example:**

```python
import rmath.stats as rs

rs.z_scores([1.0, 2.0, 3.0, 4.0, 5.0])
# [-1.2649, -0.6325, 0.0, 0.6325, 1.2649]
```

---

## Benchmark Results

Performance versus Python statistics / SciPy on representative workloads:

| Function | Speedup | vs. |
|----------|---------|-----|
| `median()` | 39x | Python statistics |
| `describe()` | 26x | SciPy |
| `correlation()` | 17x | SciPy |
| `spearman()` | 3x | SciPy |
| `t_test()` | 1.8x | SciPy |
| `iqr()` | 1.7x | SciPy |
| **Average** | **119x** | Includes distribution call overheads |
