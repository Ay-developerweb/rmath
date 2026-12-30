# Random Number Generation

Two styles are available: **stateless** one-shot draws that take a `seed=`
argument, and a **stateful** `Generator` that carries its stream forward
between calls (the `numpy.random.default_rng` / `torch.Generator` pattern).

Both styles return index data as `VectorInt` — `Array` has no integer storage,
so integer results are always vectors.

::: tip Where does this live?
`Generator`, `permutation`, `integers`, `randint`, `choice` and `manual_seed`
are exported from **`rmath.array`**. The same stateless functions are also
exported from **`rmath.vector`**.

`Generator` itself is `rmath.array`-only — `rmath.vector` has no
`Generator`.
:::

## Stateless draws

These are module-level functions. Pass `seed=` for a reproducible result, or
omit it for a fresh draw.

| Function | Signature | Returns |
|----------|-----------|---------|
| `permutation` | `(n, seed=None)` | `VectorInt` — a shuffle of `0..n` |
| `integers` | `(low, high, n, seed=None)` | `VectorInt` — uniform ints in `[low, high)` |
| `randint` | `(low, high, n, seed=None)` | `VectorInt` — alias of `integers` |
| `choice` | `(n, size=None, replace=True, seed=None)` | `VectorInt` |
| `manual_seed` | `(seed)` | `None` |

### permutation

```python
import rmath.array as ra

p = ra.permutation(8, seed=123)
print(p)
print(type(p).__name__)
print(sorted(p.to_list()))
```

```
VectorInt([6, 7, 1, 2, 5, 0, 4, 3], dtype=int64)
VectorInt
[0, 1, 2, 3, 4, 5, 6, 7]
```

The same seed always produces the same permutation; a different seed produces
a different one:

```python
import rmath.array as ra

print(ra.permutation(5, seed=99).to_list())
print(ra.permutation(5, seed=99).to_list())
print(ra.permutation(5, seed=100).to_list())
```

```
[0, 4, 3, 1, 2]
[0, 4, 3, 1, 2]
[1, 4, 3, 0, 2]
```

### integers and randint

`randint` is a **true alias** of `integers` — the same seed gives identical
output from either name.

```python
import rmath.array as ra

v = ra.integers(0, 10, 6, seed=5)
print(v)
print(type(v).__name__)
print('in range:', all(0 <= x < 10 for x in v.to_list()))
```

```
VectorInt([7, 1, 2, 0, 2, 7], dtype=int64)
VectorInt
in range: True
```

```python
import rmath.array as ra

print(ra.randint(0, 10, 5, seed=5).to_list())
print(ra.integers(0, 10, 5, seed=5).to_list())
print('alias equal:', ra.randint(0, 10, 5, seed=5).to_list()
                     == ra.integers(0, 10, 5, seed=5).to_list())
```

```
[7, 1, 2, 0, 2]
[7, 1, 2, 0, 2]
alias equal: True
```

### choice

Follows NumPy semantics: `replace=True` by default, so duplicates are allowed.

```python
import rmath.array as ra

c = ra.choice(10, size=6, seed=2)
print(c)
```

```
VectorInt([4, 6, 6, 1, 3, 9], dtype=int64)
```

Note the repeated `6`. With `replace=False` the indices are unique:

```python
import rmath.array as ra

c = ra.choice(10, size=6, replace=False, seed=2)
print(sorted(c.to_list()))
print('unique:', len(set(c.to_list())) == 6)
```

```
[1, 3, 4, 6, 7, 9]
unique: True
```

::: warning size=None returns a length-1 vector
`choice(n, size=None)` does **not** return a bare integer — it returns a
`VectorInt` containing a single element.
```python
import rmath.array as ra

print(ra.choice(5, seed=1).to_list())   # [0]  <- length 1, not 0
print(type(ra.choice(5, seed=1)).__name__)  # VectorInt
```
:::

### manual_seed

Fixes the seed for all subsequent stateless draws, mirroring
`torch.manual_seed` / `np.random.seed`. Returns `None`.

```python
import rmath.array as ra

ra.manual_seed(2024)
print(ra.permutation(5).to_list())
ra.manual_seed(2024)
print(ra.permutation(5).to_list())
ra.manual_seed(7)
print(ra.permutation(5).to_list())
```

```
[2, 3, 0, 4, 1]
[2, 3, 0, 4, 1]
[1, 2, 0, 4, 3]
```

## Generator (stateful)

`spawn(n)` gives `n` new generators with their own streams, for parallel work. The same seed gives the same children. Generators can be pickled, so they can be sent to other processes.

```python
from rmath.array import Generator

workers = Generator(42).spawn(4)
samples = [g.randn(1000) for g in workers]
```

Invalid parameters raise `ValueError`: `uniform` needs finite bounds with `low <= high`, and `normal` needs `scale >= 0`.

`Generator(seed=None)` holds a stream. Each draw advances it, so successive
calls produce different numbers while remaining reproducible from the same
seed.

| Method | Signature |
|--------|-----------|
| `rand` | `(*shape)` — uniform `[0, 1)` |
| `randn` | `(*shape)` — standard normal |
| `uniform` | `(low, high, *shape)` |
| `normal` | `(loc, scale, *shape)` |
| `integers` | `(low, high, n)` |
| `randint` | `(low, high, n)` — alias of `integers` |
| `permutation` | `(n)` |
| `choice` | `(n, size=None, replace=True)` |

The `position` property reports how many scalars have been drawn so far.

```python
import rmath.array as ra

g = ra.Generator(seed=42)
print(g.rand(3))
print(g.position)
print(g.rand(2))
print(g.position)
```

```
Array([0.201239, 0.573544, 0.356899], dtype=float64)
3
Array([0.478753, 0.981913], dtype=float64)
5
```

Two generators built from the same seed produce identical streams:

```python
import rmath.array as ra

a = ra.Generator(seed=7)
b = ra.Generator(seed=7)
print(a.randn(4))
print(b.randn(4))
print(a.randn(4) == b.randn(4))
```

```
Array([-1.411848, 0.613308, 0.168894, -0.70138], dtype=float64)
Array([-1.411848, 0.613308, 0.168894, -0.70138], dtype=float64)
ArrayBool([True, True, True, True], dtype=bool)
```

All the distribution methods draw from the same stream:

```python
import rmath.array as ra

g = ra.Generator(seed=0)
print('rand    ', g.rand(3))
print('randn   ', g.randn(3))
print('uniform ', g.uniform(10.0, 20.0, 3))
print('normal  ', g.normal(5.0, 2.0, 3))
print('randint ', g.randint(0, 100, 4))
print('ints    ', g.integers(0, 100, 4))
```

```
rand     Array([0.768931, 0.788681, 0.438174], dtype=float64)
randn    Array([0.829999, 0.347771, -0.591232], dtype=float64)
uniform  Array([12.482226, 13.973601, 18.967098], dtype=float64)
normal   Array([4.851583, 5.286819, 7.650884], dtype=float64)
randint  VectorInt([57, 62, 68, 17], dtype=int64)
ints     VectorInt([60, 32, 45, 97], dtype=int64)
```

`permutation` and `choice` are available on the generator too, and return
`VectorInt`:

```python
import rmath.array as ra

g = ra.Generator(seed=3)
p = g.permutation(6)
print('perm    ', p)
print('type    ', type(p).__name__)
c = g.choice(10, size=4, replace=False)
print('choice  ', c)
print('type    ', type(c).__name__)
```

```
perm     VectorInt([0, 5, 4, 3, 1, 2], dtype=int64)
type     VectorInt
choice   VectorInt([2, 7, 4, 0], dtype=int64)
type     VectorInt
```

## Distributions for synthetic data

These are `Generator` methods. The result type follows the data: yes/no values are a `VectorBool`, counts and categories a `VectorInt`, and measurements an `Array`.

| Method | Returns |
|---|---|
| `bernoulli(p, n)` | `VectorBool` |
| `binomial(trials, p, n)` | `VectorInt` |
| `poisson(lam, n)` | `VectorInt` |
| `categorical(weights, n)` | `VectorInt` of indices |
| `exponential(rate, *shape)` | `Array` |
| `gamma(shape_k, scale, *shape)` | `Array` |
| `beta(a, b, *shape)` | `Array` |
| `lognormal(mu, sigma, *shape)` | `Array` |
| `multivariate_normal(mean, cov, n)` | `Array` of `n` rows |

```python
from rmath.array import Generator

g = Generator(42)
churned = g.bernoulli(0.2, 1000)
plan = g.categorical([0.7, 0.2, 0.1], 1000)
visits = g.poisson(3.5, 1000)
# income and spending that move together
rows = g.multivariate_normal([50.0, 20.0], [[100.0, 60.0], [60.0, 50.0]], 1000)
```

## Processes over time

| Method | Returns |
|---|---|
| `random_walk(steps, paths=1, start=0.0, drift=0.0, volatility=1.0)` | `Array` |
| `price_paths(start, mu, sigma, steps, paths=1, dt=1/252)` | `Array` |
| `mean_reverting(start, mean, speed, sigma, steps, paths=1, dt=1.0)` | `Array` |
| `markov_chain(transition, steps, start=0)` | `VectorInt` of states |
| `event_times(rate, until)` | `Vector` of arrival times |

Path methods return one row per path with `steps + 1` columns; the first column is `start`.

```python
g = Generator(42)
# 1,000 possible years of a share price
prices = g.price_paths(100.0, mu=0.08, sigma=0.2, steps=252, paths=1000)
# weather: 0 = sunny, 1 = rainy
weather = g.markov_chain([[0.9, 0.1], [0.5, 0.5]], 365)
# customers arriving over an 8 hour day, 12 per hour on average
arrivals = g.event_times(12.0, 8.0)
```

## Available from rmath.vector

The stateless functions are also exported from `rmath.vector` and behave
identically:

```python
import rmath.vector as rv

p = rv.permutation(6, seed=11)
print('perm    ', p, type(p).__name__)
i = rv.integers(0, 100, 4, seed=11)
print('integers', i, type(i).__name__)
c = rv.choice(50, size=3, seed=11)
print('choice  ', c, type(c).__name__)
print('manual_seed:', rv.manual_seed(11))
```

```
perm     VectorInt([0, 5, 2, 4, 3, 1], dtype=int64) VectorInt
integers VectorInt([6, 75, 62, 13], dtype=int64) VectorInt
choice   VectorInt([3, 37, 31], dtype=int64) VectorInt
manual_seed: None
```

::: warning Breaking change in 0.2.0
The seeded stream was reworked for 0.2.0. `permutation` and `choice` produce
**different values** than in 0.1.x for the same seed. `rand`, `randn` and
windowed/prefix draws are byte-identical to 0.1.x.

If you pinned seeds across the 0.1.x → 0.2.0 upgrade, re-check any
`permutation`/`choice` results.
:::
