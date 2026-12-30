# rmath (top level)

Everything available at `import rmath as rm`.

The installed version is available as `rmath.__version__`.

## Top-Level Imports

| Name | Type | Description |
|------|------|-------------|
| `Array` | class | 2-D numeric array |
| `Tensor` | class | Autodiff-enabled array |
| `Vector` | class | 1-D f64 vector |
| `Vector32` | class | 1-D f32 vector |
| `VectorInt` | class | 1-D i64 vector |
| `Scalar` | class | Single f64 with Rust math |
| `Dual` | class | Dual number (value + derivative) |
| `LazyArray` | class | Lazy evaluation for Array |
| `Adam` | class | Adam optimizer |
| `SGD` | class | SGD optimizer |
| `no_grad` | class | Disable gradient tracking |
| `loop_range` | function | Lazy pipeline for loop fusion |
| `sum` | function | Sum (Vector or Array) |
| `mean` | function | Mean (Vector or Array) |
| `max` | function | Max (Vector or Array) |
| `min` | function | Min (Vector or Array) |
| `mse_loss` | function | Mean squared error (Array) |
| `cross_entropy_loss` | function | Cross-entropy loss (Array) |
| `is_grad_enabled` | function | Check gradient state |
| `set_grad_enabled` | function | Toggle gradient state |
| `profile` | function | Array diagnostics |
| `benchmark` | function | Benchmark Array operation |
| `memory_usage` | function | Array memory usage |
| `Float32Vector` | alias | = `Vector32` |
| `IntVector` | alias | = `VectorInt` |

**Modules**: `array`, `vector`, `nn`, `stats`, `linalg`, `calculus`, `constants`, `geometry`, `signal`, `special`, `scalar`, `diagnostics`

---

## loop_range — Lazy Pipeline

Loop fusion engine. Generates values lazily, chains operations in Rust with zero intermediate allocations, and parallelizes terminal reductions.

```python
import rmath as rm

rm.loop_range(5)                    # [0.0, 1.0, 2.0, 3.0, 4.0]
rm.loop_range(2, 5)                 # [2.0, 3.0, 4.0]
rm.loop_range(0, 10, 2)             # [0.0, 2.0, 4.0, 6.0, 8.0]
rm.loop_range(0, 1000000, 1)        # 1M elements, zero memory
```

### Chainable Operations

Each returns a new `LazyPipeline` — no intermediate arrays created.

| Method | Description |
|--------|-------------|
| `add(val)` | Add scalar |
| `sub(val)` | Subtract scalar |
| `mul(val)` | Multiply scalar |
| `div(val)` | Divide scalar |
| `sin()` | Sine |
| `cos()` | Cosine |
| `sqrt()` | Square root |
| `abs()` | Absolute value |
| `exp()` | Exponential |
| `filter_gt(val)` | Keep elements > val |
| `filter_lt(val)` | Keep elements < val |
| `filter_finite()` | Keep finite elements |

```python
import rmath as rm

# Chain operations — all executed in Rust, zero intermediate arrays
result = rm.loop_range(0, 1000, 1).add(10).mul(2).sum()
# = sum((x + 10) * 2 for x in range(1000))

result = rm.loop_range(0, 1000, 1).sin().abs().mean()
# = mean(|sin(x)| for x in range(1000))

result = rm.loop_range(0, 100, 1).filter_gt(50).sum()
# = sum(x for x in range(100) if x > 50)
```

### Terminal Reductions

These consume the pipeline and return a scalar. Parallelized via Rayon for large inputs.

| Method | Returns | Description |
|--------|---------|-------------|
| `sum()` | `float` | Sum |
| `mean()` | `float` | Mean |
| `min()` | `float` | Min |
| `max()` | `float` | Max |
| `std()` | `float` | Standard deviation |
| `var()` | `float` | Variance |

```python
import rmath as rm

rm.loop_range(0, 1000, 1).sin().sum()       # sum of sin
rm.loop_range(0, 1000, 1).filter_gt(500).mean()  # mean of filtered
```

### Output

| Method | Returns | Description |
|--------|---------|-------------|
| `to_vector()` | `Vector` | Materialize to Vector |
| `to_tuple()` | `tuple` | Materialize to Python tuple |

### Performance

```python
import rmath as rm
import time, math

# Python loop
t0 = time.perf_counter()
s = sum(math.sin(i) for i in range(1_000_000))
t_python = time.perf_counter() - t0

# rmath loop_range — loop fusion in Rust
t0 = time.perf_counter()
s2 = rm.loop_range(0, 1_000_000, 1).sin().sum()
t_rust = time.perf_counter() - t0

print(f"Python: {t_python:.3f}s")  # ~0.8s
print(f"rmath:  {t_rust:.3f}s")    # ~0.01s
print(f"Speedup: {t_python/t_rust:.0f}x")  # ~60x
```

---

## Module-Level Reductions

Work on `Vector` or `Array`.

```python
import rmath as rm

v = rm.Vector([1.0, 2.0, 3.0, 4.0, 5.0])
rm.sum(v)    # 15.0
rm.mean(v)   # 3.0
rm.max(v)    # 5.0
rm.min(v)    # 1.0

a = rm.Array.rand(100, 100)
rm.sum(a)    # scalar sum of all elements
rm.mean(a)   # scalar mean
rm.max(a)    # scalar max
rm.min(a)    # scalar min
```

---

## Module-Level Losses

Array-level (non-differentiable). For differentiable losses, use `Tensor.mse_loss()` etc.

```python
import rmath as rm

pred = rm.Array.randn(8, 3)
target = rm.Array.randn(8, 3)

rm.mse_loss(pred, target)                  # mean squared error
rm.cross_entropy_loss(pred, [0, 1, 2, 0, 1, 2, 0, 1])  # cross-entropy
```

---

## Array Diagnostics

Introspect Array memory layout and performance.

| Function | Signature | Returns |
|----------|-----------|---------|
| `profile` | `(arr) -> dict` | shape, ndim, dtype, storage_tier, memory_bytes |
| `memory_usage` | `(arr) -> int` | Memory in bytes |
| `benchmark` | `(arr, op) -> float` | Time in seconds |

```python
import rmath as rm

a = rm.Array.rand(100, 100)

rm.profile(a)
# {'shape': [100, 100], 'ndim': 2, 'size': 10000, 'dtype': 'float64',
#  'is_contiguous': True, 'storage_tier': 'heap', 'memory_bytes': 80000}

rm.memory_usage(a)   # 80000
rm.benchmark(a, 'sum')    # time in seconds
rm.benchmark(a, 'mean')   # time in seconds
```

---

## Gradient Control

```python
import rmath as rm

rm.is_grad_enabled()       # True
rm.set_grad_enabled(False) # disable
rm.set_grad_enabled(True)  # re-enable

with rm.no_grad():
    # gradient tracking disabled inside block
    pass

@rm.no_grad()
def predict(x):
    # gradient tracking disabled for entire function
    pass
```

---

## Aliases

Several names are aliases of the same class object, so either spelling works:

```python
import rmath as rm
import rmath.vector as rv

print('Float32Vector is Vector32 :', rv.Float32Vector is rv.Vector32)
print('IntVector     is VectorInt:', rv.IntVector is rv.VectorInt)
print('Int32Vector   is VectorInt32:', rv.Int32Vector is rv.VectorInt32)
print('rm.VectorInt32 is rv.VectorInt32:', rm.VectorInt32 is rv.VectorInt32)
print('rm.VectorBool  is rv.VectorBool :', rm.VectorBool is rv.VectorBool)
print('rm.Int32Vector is rv.Int32Vector:', rm.Int32Vector is rv.Int32Vector)
f = rv.Float32Vector([1.5, 2.5])
print('Float32Vector dtype:', f.dtype, type(f).__name__)
```

```
Float32Vector is Vector32 : True
IntVector     is VectorInt: True
Int32Vector   is VectorInt32: True
rm.VectorInt32 is rv.VectorInt32: True
rm.VectorBool  is rv.VectorBool : True
rm.Int32Vector is rv.Int32Vector: True
Float32Vector dtype: float32 Vector32
```

| Alias | Canonical class | Storage |
|-------|-----------------|---------|
| `Float32Vector` | `Vector32` | `f32` |
| `IntVector` | `VectorInt` | `i64` |
| `Int32Vector` | `VectorInt32` | `i32` |

`VectorBool` is **not** an alias — it is its own class, a packed 1-bit-per-item
boolean vector. It is re-exported at the top level as `rm.VectorBool`.

::: tip Array has no integer dtype
`Array` stores only `float32` / `float64`. Integer data belongs in
`VectorInt` (`i64`) or `VectorInt32` (`i32`).
:::
