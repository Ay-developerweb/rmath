# LazyPipeline

Chainable lazy operations on numerical sequences. Each pipeline step is fused into a single Rust loop — no Python per-element overhead.

```python
from rmath.scalar import loop_range

# Fused loop: sin + abs + sum in one Rust pass
result = loop_range(0, 1000, 1).sin().abs().sum()
```

**Performance:** LazyPipeline gives 28-122x speedup over equivalent Python loops. See benchmarks below.

## Creation Functions

- `loop_range(stop)` -> LazyPipeline: 0..stop (exclusive)
- `loop_range(start, stop)` -> LazyPipeline: start..stop
- `loop_range(start, stop, step)` -> LazyPipeline: start..stop by step
- `from_list(data)` -> LazyPipeline: From Python list of floats
- `zeros(n)` -> LazyPipeline: n zeros
- `linspace(start, stop, n)` -> LazyPipeline: n evenly spaced values

```python
from rmath.scalar import loop_range, from_list, zeros, linspace

loop_range(5.0).to_vector().to_list()           # [0.0, 1.0, 2.0, 3.0, 4.0]
loop_range(2.0, 5.0).to_vector().to_list()      # [2.0, 3.0, 4.0]
loop_range(0.0, 10.0, 2.0).to_vector().to_list() # [0.0, 2.0, 4.0, 6.0, 8.0]
from_list([1.0, 2.0, 3.0]).to_vector().to_list() # [1.0, 2.0, 3.0]
zeros(5).to_vector().to_list()                   # [0.0, 0.0, 0.0, 0.0, 0.0]
linspace(0.0, 1.0, 5).to_vector().to_list()     # [0.0, 0.25, 0.5, 0.75, 1.0]
```

## Chain Operations

Each returns a new LazyPipeline (lazy — no computation until terminal):

- `.add(scalar)` -> LazyPipeline: Add constant to each element
- `.mul(scalar)` -> LazyPipeline: Multiply each element
- `.sin()` -> LazyPipeline: Sine of each element
- `.cos()` -> LazyPipeline: Cosine of each element
- `.abs()` -> LazyPipeline: Absolute value
- `.sqrt()` -> LazyPipeline: Square root
- `.filter_gt(threshold)` -> LazyPipeline: Keep elements > threshold
- `.filter_lt(threshold)` -> LazyPipeline: Keep elements < threshold

```python
from rmath.scalar import loop_range

loop_range(5.0).add(10.0).to_vector().to_list()  # [10.0, 11.0, 12.0, 13.0, 14.0]
loop_range(5.0).mul(2.0).to_vector().to_list()   # [0.0, 2.0, 4.0, 6.0, 8.0]
loop_range(10.0).filter_gt(5.0).to_vector().to_list()  # [6.0, 7.0, 8.0, 9.0]
loop_range(10.0).filter_lt(5.0).to_vector().to_list()  # [0.0, 1.0, 2.0, 3.0, 4.0]
```

## Terminal Operations

Force computation and return a value:

- `.sum()` -> float: Sum of all elements
- `.mean()` -> float: Arithmetic mean
- `.min()` -> float: Minimum value
- `.max()` -> float: Maximum value
- `.var()` -> float: Population variance
- `.std()` -> float: Population standard deviation
- `.to_vector()` -> Vector: Convert to rmath Vector
- `.to_tuple()` -> tuple: Convert to Python tuple

```python
from rmath.scalar import loop_range

loop_range(5.0).sum()   # 10.0
loop_range(5.0).mean()  # 2.0
loop_range(5.0).min()   # 0.0
loop_range(5.0).max()   # 4.0
loop_range(5.0).var()   # 2.0
loop_range(5.0).std()   # 1.4142...
```

## Other

- `len(pipeline)` -> int: Number of elements. `len(loop_range(100.0))` -> `100`
- `.as_(type_name)` -> LazyPipeline: No-op type-hint cast; pass a string such as `"float"` (for type checkers)

---

## Benchmarks

LazyPipeline fuses all operations into a single Rust loop, eliminating Python per-element overhead. Typical results on N=100,000 elements:

| Operation | rmath | Python | Speedup |
|-----------|-------|--------|---------|
| `sum of range(N)` | 0.30 ms | 20.08 ms | **68x** |
| `sin().sum()` | 0.87 ms | 37.54 ms | **43x** |
| `mean()` | 0.50 ms | 14.15 ms | **28x** |
| `sin().abs().add(1).sqrt().sum()` | 0.56 ms | 33.29 ms | **59x** |
| `filter_gt(N/2).sum()` | 0.27 ms | 33.03 ms | **122x** |
| `var()` | 0.44 ms | 50.82 ms | **116x** |
| `max()` | 0.26 ms | 22.08 ms | **85x** |

The more operations you chain, the bigger the win — each added step is nearly free in Rust but costs a full Python pass.

Run the benchmark yourself:

```python
import time, math
from rmath.scalar import loop_range

N = 100_000

def bench(label, rm_fn, py_fn):
    for _ in range(3):
        rm_fn(); py_fn()
    rm_times, py_times = [], []
    for _ in range(5):
        t = time.perf_counter_ns(); rm_fn(); rm_times.append(time.perf_counter_ns() - t)
        t = time.perf_counter_ns(); py_fn(); py_times.append(time.perf_counter_ns() - t)
    rm_ms = sorted(rm_times)[1] / 1e6
    py_ms = sorted(py_times)[1] / 1e6
    speedup = py_ms / rm_ms if rm_ms > 0 else float("inf")
    print(f"  {label:45s}  rmath={rm_ms:7.2f} ms  py={py_ms:7.2f} ms  {speedup:.0f}x")

bench("sum of range(N)",
      lambda: loop_range(float(N)).sum(),
      lambda: sum(float(i) for i in range(N)))

bench("sin().sum()",
      lambda: loop_range(float(N)).sin().sum(),
      lambda: sum(math.sin(float(i)) for i in range(N)))

bench("filter_gt(N/2).sum()",
      lambda: loop_range(float(N)).filter_gt(float(N)//2).sum(),
      lambda: sum(float(i) for i in range(N) if float(i) > N//2))

bench("sin().abs().add(1).sqrt().sum()",
      lambda: loop_range(1.0, float(N)+1).sin().abs().add(1.0).sqrt().sum(),
      lambda: sum(math.sqrt(abs(math.sin(float(i)))+1.0) for i in range(1, N+1)))
```
