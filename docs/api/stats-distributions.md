# rmath.stats — Distributions

Probability distributions for statistical modeling and simulation.

```python
import rmath.stats as rs

dist = rs.Normal(0, 1)
samples = dist.sample(10000)
print(samples.mean())  # ~0.0
```

## Summary

| Class | Type | Constructor | Key Methods |
|-------|------|-------------|-------------|
| `Normal` | Continuous | `Normal(mu, sigma)` | `cdf`, `pdf`, `ppf`, `mean`, `sample` |
| `StudentT` | Continuous | `StudentT(location, scale, freedom)` | `cdf`, `pdf`, `ppf`, `sample` |
| `Poisson` | Discrete | `Poisson(lambda_)` | `cdf`, `pmf`, `sample` |
| `Exponential` | Continuous | `Exponential(rate)` | `cdf`, `pdf`, `ppf`, `sample` |

---

## Normal

Normal (Gaussian) distribution: N(mu, sigma).

### Constructor

```python
rs.Normal(mu, sigma)
```

- **mu** (float) -- Mean of the distribution.
- **sigma** (float) -- Standard deviation. Must be greater than 0.

### cdf(x)

Cumulative distribution function: P(X <= x).

**Args:**

- **x** (float) -- Value at which to evaluate the CDF.

**Returns:**

- float -- Cumulative probability.

**Example:**

```python
dist = rs.Normal(0, 1)
dist.cdf(0)      # 0.5

dist2 = rs.Normal(100, 15)
dist2.cdf(115)   # 0.8413...
```

### pdf(x)

Probability density function.

**Args:**

- **x** (float) -- Value at which to evaluate the PDF.

**Returns:**

- float -- Probability density.

**Example:**

```python
dist = rs.Normal(0, 1)
dist.pdf(0)      # 0.3989...
```

### ppf(q)

Percent point function (inverse CDF).

**Args:**

- **q** (float) -- Probability in (0, 1).

**Returns:**

- float -- Value such that P(X <= x) = q.

**Example:**

```python
dist = rs.Normal(0, 1)
dist.ppf(0.5)    # 0.0

dist2 = rs.Normal(100, 15)
dist2.ppf(0.975) # 129.3993...
```

### mean()

Theoretical mean of the distribution.

**Returns:**

- float -- Mean (mu).

**Example:**

```python
dist = rs.Normal(0, 1)
dist.mean()      # 0.0

dist2 = rs.Normal(100, 15)
dist2.mean()     # 100.0
```

### sample(n, seed=None)

Draw n random samples from the distribution.

**Args:**

- **n** (int) -- Number of samples.
- **seed** (int, optional) -- Random seed for reproducibility.

**Returns:**

- Vector -- Sampled values.

**Example:**

```python
dist = rs.Normal(0, 1)
dist.sample(3)             # Vector([...])

dist.sample(5, seed=42)    # reproducible
```

---

## StudentT

Student's t-distribution: t(location, scale, freedom).

### Constructor

```python
rs.StudentT(location, scale, freedom)
```

- **location** (float) -- Location parameter.
- **scale** (float) -- Scale parameter. Must be greater than 0.
- **freedom** (float) -- Degrees of freedom. Must be greater than 0.

### cdf(x)

Cumulative distribution function: P(X <= x).

**Args:**

- **x** (float) -- Value at which to evaluate the CDF.

**Returns:**

- float -- Cumulative probability.

**Example:**

```python
dist = rs.StudentT(0, 1, 10)
dist.cdf(1)      # 0.8296...
```

### pdf(x)

Probability density function.

**Args:**

- **x** (float) -- Value at which to evaluate the PDF.

**Returns:**

- float -- Probability density.

**Example:**

```python
dist = rs.StudentT(0, 1, 10)
dist.pdf(0)      # 0.3891...
```

### ppf(q)

Percent point function (inverse CDF).

**Args:**

- **q** (float) -- Probability in (0, 1).

**Returns:**

- float -- Value such that P(X <= x) = q.

**Example:**

```python
dist = rs.StudentT(0, 1, 10)
dist.ppf(0.5)    # 0.0
```

### sample(n, seed=None)

Draw n random samples from the distribution.

**Args:**

- **n** (int) -- Number of samples.
- **seed** (int, optional) -- Random seed for reproducibility.

**Returns:**

- Vector -- Sampled values.

**Example:**

```python
dist = rs.StudentT(0, 1, 10)
dist.sample(3)             # Vector([...])
```

---

## Poisson

Poisson distribution for discrete event counts: Pois(lambda).

### Constructor

```python
rs.Poisson(lambda_)
```

- **lambda\_** (float) -- Rate parameter (mean number of events). Must be greater than 0.

### cdf(k)

Cumulative distribution function: P(X <= k).

**Args:**

- **k** (float) -- Value at which to evaluate the CDF. Internally floored to an integer.

**Returns:**

- float -- Cumulative probability.

**Example:**

```python
dist = rs.Poisson(5.0)
dist.cdf(5)      # 0.6160...
```

### pmf(k)

Probability mass function: P(X = k).

**Args:**

- **k** (int) -- Integer value at which to evaluate the PMF.

**Returns:**

- float -- Probability.

**Example:**

```python
dist = rs.Poisson(5.0)
dist.pmf(5)      # 0.1755...
```

### sample(n, seed=None)

Draw n random samples from the distribution.

**Args:**

- **n** (int) -- Number of samples.
- **seed** (int, optional) -- Random seed for reproducibility.

**Returns:**

- Vector -- Sampled values (integer-valued as floats).

**Example:**

```python
dist = rs.Poisson(5.0)
dist.sample(5)   # Vector([4.0, 5.0, 7.0, 4.0, 6.0])
```

---

## Exponential

Exponential distribution for waiting times: Exp(rate).

### Constructor

```python
rs.Exponential(rate)
```

- **rate** (float) -- Rate parameter (1/mean). Must be greater than 0.

### cdf(x)

Cumulative distribution function: P(X <= x).

**Args:**

- **x** (float) -- Value at which to evaluate the CDF.

**Returns:**

- float -- Cumulative probability.

**Example:**

```python
dist = rs.Exponential(2.0)
dist.cdf(0.5)    # 0.6321...
```

### pdf(x)

Probability density function.

**Args:**

- **x** (float) -- Value at which to evaluate the PDF.

**Returns:**

- float -- Probability density.

**Example:**

```python
dist = rs.Exponential(2.0)
dist.pdf(0.5)    # 0.7357...
```

### ppf(q)

Percent point function (inverse CDF).

**Args:**

- **q** (float) -- Probability in (0, 1).

**Returns:**

- float -- Value such that P(X <= x) = q.

**Example:**

```python
dist = rs.Exponential(2.0)
dist.ppf(0.5)    # 0.3466...
```

### sample(n, seed=None)

Draw n random samples from the distribution.

**Args:**

- **n** (int) -- Number of samples.
- **seed** (int, optional) -- Random seed for reproducibility.

**Returns:**

- Vector -- Sampled values.

**Example:**

```python
dist = rs.Exponential(2.0)
dist.sample(5)             # Vector([...])
```
