# rmath.stats

Descriptive + inferential statistics — 26 items.

```python
import rmath.stats as rs
```

## Classes

### Normal

Normal (Gaussian) distribution.

```python
n = rs.Normal(0.0, 1.0)  # mean=0, std=1
print(n.pdf(0.0))        # density at 0
print(n.cdf(0.0))        # cumulative at 0
print(n.sample())        # random sample
```

### Exponential

Exponential distribution.

### Poisson

Poisson distribution.

### StudentT

Student's t-distribution.

## Descriptive Statistics

| Function | Signature | Description |
|----------|-----------|-------------|
| `sum` | `(data) -> float` | Sum of elements |
| `mean` | `(data) -> float` | Arithmetic mean (raises ValueError for empty) |
| `variance` | `(data) -> float` | Sample variance ddof=1 (raises ValueError for <2 elements) |
| `std_dev` | `(data) -> float` | Sample std dev ddof=1 (raises ValueError for <2 elements) |
| `median` | `(data) -> float` | Median (raises ValueError for empty/NaN) |
| `mode` | `(data) -> float` | Most common value (raises ValueError for empty/NaN) |
| `geometric_mean` | `(data) -> float` | nth root of product (raises ValueError for <=0 or NaN) |
| `harmonic_mean` | `(data) -> float` | n / sum(1/x) (raises ValueError for 0 or NaN) |
| `describe` | `(data) -> dict` | Full summary: count, mean, variance, std, skewness, kurtosis |
| `skewness` | `(data) -> float` | Adjusted Fisher-Pearson (raises ValueError for <3 elements) |
| `kurtosis` | `(data) -> float` | Excess kurtosis |
| `iqr` | `(data) -> float` | Interquartile range (75th - 25th percentile) |
| `mad` | `(data) -> float` | Median absolute deviation |
| `z_scores` | `(data) -> list[float]` | Standardized scores (raises ValueError for <2 elements) |

**Input types:** `data` accepts `list[float]`, `Vector`, `Vector32`, `Array`, or any `Sequence[float]`.

## Inferential Statistics

| Function | Signature | Description |
|----------|-----------|-------------|
| `correlation` | `(x, y) -> float` | Pearson correlation (raises ValueError for length mismatch or <2 elements) |
| `correlation_matrix` | `(arr: Array) -> Array` | Correlation matrix for 2D Array |
| `covariance` | `(x, y) -> float` | Covariance |
| `spearman_correlation` | `(x, y) -> float` | Spearman rank correlation |
| `t_test_independent` | `(a, b) -> float` | Independent two-sample t-test |
| `t_test` | alias for `t_test_independent` | |
| `anova_oneway` | `(*groups) -> float` | One-way ANOVA |
| `linear_regression` | `(x, y) -> (slope, intercept)` | Simple linear regression |

## Error Handling

All functions follow this policy:
- **Empty input** → `ValueError`
- **Insufficient elements** (e.g., variance needs ≥2) → `ValueError`
- **NaN in input** (where not supported) → `ValueError`
- **Domain errors** (e.g., geometric_mean of negative) → `ValueError`
