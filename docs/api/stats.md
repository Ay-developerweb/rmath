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

## Functions

| Function | Description |
|----------|-------------|
| `mean(data)` | Arithmetic mean |
| `median(data)` | Median |
| `mode(data)` | Mode |
| `describe(data)` | Full summary (count, mean, std, min, quartiles, max) |
| `variance(data)` | Population variance |
| `std_dev(data)` | Population standard deviation |
| `skewness(data)` | Skewness |
| `kurtosis(data)` | Kurtosis |
| `iqr(data)` | Interquartile range |
| `mad(data)` | Median absolute deviation |
| `correlation(x, y)` | Pearson correlation |
| `correlation_matrix(data)` | Correlation matrix |
| `covariance(data)` | Covariance matrix |
| `t_test_independent(x, y)` | Independent t-test |
| `spearman_correlation(x, y)` | Spearman rank correlation |
| `anova_oneway(groups)` | One-way ANOVA |
| `linear_regression(x, y)` | Simple linear regression |
