<p align="center">
  <img src="https://raw.githubusercontent.com/Ay-developerweb/rmath/main/docs/public/logo.svg" width="140" alt="RMath logo">
</p>

<h1 align="center">RMath</h1>

<h3 align="center">A Rust-powered numerical toolkit for Python.<br>Vectors, arrays, linear algebra, statistics, autodiff and signal processing in one dependency-free wheel.</h3>

<p align="center">
  <a href="https://pypi.org/project/rmath-py/"><img src="https://img.shields.io/pypi/v/rmath-py?color=blue" alt="PyPI"></a>
  <a href="https://github.com/Ay-developerweb/rmath/actions/workflows/test.yml"><img src="https://github.com/Ay-developerweb/rmath/actions/workflows/test.yml/badge.svg" alt="CI"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/pypi/pyversions/rmath-py" alt="Python"></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/license-MIT-green" alt="License"></a>
</p>

<p align="center">
  <a href="https://rmath-nine.vercel.app/">Documentation</a> ·
  <a href="https://rmath-nine.vercel.app/benchmarks.html">Benchmarks</a> ·
  <a href="https://rmath-nine.vercel.app/benchmarks-matrix.html">Matrix benchmarks</a> ·
  <a href="https://rmath-nine.vercel.app/benchmarks-scaling.html">Element-wise benchmarks</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

---

```bash
pip install rmath-py
```

RMath runs the heavy numerical work in Rust, on a [Rayon](https://github.com/rayon-rs/rayon) thread pool, **outside the GIL**, and hands the result back to Python. It installs from a prebuilt wheel (Windows, macOS and Linux; x86-64 and ARM64; Python 3.8 and newer; no Rust toolchain needed) and talks to NumPy, pandas and scikit-learn directly (`Array.to_numpy(copy=False)` gives a read-only NumPy view with no copy).

```python
import rmath as rm

returns = rm.Vector([0.012, -0.004, 0.031, 0.007, -0.019, 0.022])

print(returns.mean(), returns.std_dev())     # descriptive statistics
print(rm.stats.skewness(returns))            # bias-corrected sample skewness
print(returns.tanh().sum())                  # element-wise math, then reduce
```

## Why you might want it

Measured on a 2-core cloud VM with the exact wheel configuration that ships, checked against NumPy and SciPy for correctness on every case ([full results](https://rmath-nine.vercel.app/benchmarks.html)):

| Workload | Size | RMath vs |  |
|---|---|---|---:|
| `Vector` mean + std vs `statistics` | 1M floats | Python lists | **≈690×** |
| `Vector` dot product vs `sum(a*b)` | 1M floats | Python lists | **≈66×** |
| `Vector.sin()` vs a list comprehension | 1M floats | Python lists | **≈69×** |
| Skewness | 5M floats | SciPy | **≈41×** |
| Standard deviation / variance | 10M floats | NumPy | **≈7× / 4.5×** |
| Boolean filter `x[x > 0.5]` | 10M floats | NumPy | **≈7×** |
| Welch t-test, kurtosis | 5M floats | SciPy | **≈6×** |
| Pearson correlation | 5M floats | NumPy | **≈3.4×** |
| `sin`, `gelu`, `randn` | 10M floats | NumPy | **≈2.8×, 5×, 2.1×** |
| Matrix multiply | 1024², 2048² | NumPy + OpenBLAS | **≈1.7× on the 2-core VM, parity (0.9–1.0×) on a 4-core laptop** |
| `sum`, `mean` | 10M floats | NumPy | **≈1.9×** |
| `solve`, `QR`, `Cholesky`, `inv` | 1000² | NumPy + LAPACK | **parity to 1.5×** |

On matrices ([Matrix, N-D and Tensor benchmarks](https://rmath-nine.vercel.app/benchmarks-matrix.html)), measured on an Intel Core i5-8365U laptop (4 cores, 8 threads, Linux) against NumPy, SciPy and JAX over 40 finance, engineering, data and ML cases (two full runs, averaged), rmath is faster on 26, ties on 2 and slower on 12, for a geometric-mean speed-up of 1.47× over NumPy/SciPy. It leads on axis reductions, column statistics, softmax cross-entropy, GELU, layer normalisation, attention and large `eigh`/`inv` workloads. It trails NumPy on dense `solve`, Cholesky and the OLS normal equations at these sizes, on pairwise distances and cosine similarity, and on ReLU over a 4-D tensor; Tensor autodiff is about 2.6× slower than JAX's compiled gradients. Twelve of the 40 cases varied by more than 30% between the two runs, so treat exact ratios as approximate; the page lists them.

On element-wise and reduction operations, measured on an 8-thread laptop ([Element-wise benchmarks](https://rmath-nine.vercel.app/benchmarks-scaling.html)), `Array` is faster than NumPy on 44 of 45 operations at 10 million elements (geometric mean 4.2×) and on 42 of 45 at 1 million, but only on about half at 10 thousand, where the fixed cost of a Python call into Rust dominates. NumPy's element-wise functions use one thread and rmath uses all of them, so the lead shrinks on machines with fewer cores.

Over the 64-case Vector/Array suite on the 2-core VM (measured before the 0.2.0 performance work) RMath is faster on 34 cases, ties on 6 and **slower on 24**, for a geometric-mean speed-up of 1.25× over NumPy/SciPy. The slower ones are listed in the open: on that machine, simple memory-bound element-wise ops (`exp`, `sqrt`, `a * 2 + 1`), `sort`, row-wise `softmax` and `SVD` / `eigh` were behind NumPy. `nonzero` and the lazy fused chains were behind too; 0.2.5 made both much faster. RMath's plain `sum` was also slightly less accurate than NumPy's pairwise sum in our accuracy tests (relative error around 1e-14). Use RMath where it wins and keep NumPy where it does; the two exchange data directly (`Array.to_numpy()` makes a writable copy by default; `Array.to_numpy(copy=False)` shares memory read-only; `Vector.to_numpy()` always copies).

## What is inside

| Module | What it gives you |
|---|---|
| `rmath.Vector` / `VectorInt` / `VectorBool` | 1-D parallel engine: math, reductions, sorting, filtering, complex numbers, 150+ methods |
| `rmath.Array` / `rmath.array.ArrayBool` | N-D arrays with stack / heap / memory-mapped storage tiers, broadcasting, `axis=` and `dim=` reductions; `ArrayBool` and `VectorBool` hold bit-packed boolean masks (`Array(...)` of Python bools is float64) |
| `rmath.array.Generator` | Reproducible random streams: results depend on `(seed, n)`, never on thread count |
| `rmath.Tensor` | Reverse-mode autodiff with gradient tracking |
| `rmath.calculus` | Forward-mode `Dual` numbers, numerical integration, root finding |
| `rmath.linalg` | LU, QR, Cholesky, SVD, eigendecomposition, solve, inverse (via [faer](https://github.com/sarah-ek/faer-rs)) |
| `rmath.stats` | Descriptive statistics, distributions, t-tests, regression, correlation matrices |
| `rmath.nn`, `rmath.Adam`, `rmath.SGD` | Activations, losses, normalisation layers, and fused single-pass optimizers |
| `rmath.signal` | FFT, convolution, spectral analysis |
| `rmath.geometry`, `rmath.special`, `rmath.constants` | 3-D transforms, quaternions, convex hull; gamma, beta, erf; physical and mathematical constants |
| `rmath.scalar` | 80+ precise `f64` functions mirroring Python's `math`, plus lazy pipelines |
| File I/O | `.npy` / `.npz` round trips, memory-mapped files, resumable chunked CSV loading |

Every public function ships with a type stub (`.pyi`), so editors and type checkers see real signatures.

## Examples

**Linear algebra with a residual check**

```python
import rmath as rm

A = rm.Array([[4.0, 2.0], [1.0, 3.0]])
b = rm.Array([[1.0], [2.0]])

x = rm.linalg.solve(A, b)
print(A.matmul(x).sub(b).norm_frobenius())   # ~0
```

**Statistics: a regression and a hypothesis test**

```python
x = rm.Vector([1, 2, 3, 4, 5])
y = rm.Vector([2, 4, 5, 4, 5])
fit = rm.stats.linear_regression(x, y)
print(fit["slope"], fit["intercept"], fit["r_squared"])

t, p = rm.stats.t_test_independent(rm.Vector([20, 22, 19, 24, 25]),
                                   rm.Vector([30, 29, 35, 32, 31]))
print(t, p)
```

**Autodiff**

```python
x = rm.Tensor([1.0, 2.0, 3.0], requires_grad=True)
y = (x * x).sum()
y.backward()
print(x.grad)                                 # [2.0, 4.0, 6.0]
```

**Reproducible randomness**

```python
import rmath.array as ra

a = ra.Generator(seed=7)
b = ra.Generator(seed=7)
print(a.randn(3).to_list() == b.randn(3).to_list())   # True
```

**NumPy interop**

```python
import numpy as np
from sklearn.linear_model import LinearRegression

X = rm.Array.randn(100, 1)
Y = rm.Array.randn(100, 1)
LinearRegression().fit(X, Y)                  # RMath arrays implement __array__

a = rm.Array.from_numpy(np.arange(6.0).reshape(2, 3))
back = a.to_numpy()                    # writable copy
view = a.to_numpy(copy=False)          # read-only view, no copy
moved = a.to_numpy_zc()                # moves the buffer into NumPy; `a` is empty afterwards
```

**Fused element-wise chains**

```python
import rmath.array as ra

a = ra.randn(2000, 2000)
out = a.lazy().mul(2.0).sin().exp().execute()    # one pass over memory
```

More in the [documentation](https://rmath-nine.vercel.app/) (quickstart, full API reference, architecture notes).

## How it works

```
Python ─── PyO3 ──> Rust core (Rayon + faer)
                        |
             +----------+----------+
             v          v          v
          Stack       Heap       Mmap
        (≤ 32 f64)  (Arc-shared) (lazy I/O)
```

- **GIL-free.** Vector reductions, operators, sorting and statistics release the GIL, so Python threads can run alongside them.
- **Storage tiers.** Small vectors live on the stack with no allocation, larger ones are shared with `Arc`, and files can be memory-mapped.
- **Parallel when it pays.** Rayon only engages above a size threshold, so small inputs skip thread-pool overhead.
- **SIMD with a safety net.** AVX2/FMA kernels are selected at run time on x86-64, with portable scalar fallbacks everywhere else (Apple Silicon, ARM64 Linux). Wheels are built for a baseline CPU, never for the build machine.
- **Panics become Python exceptions**, not crashes.

## Development

```bash
git clone https://github.com/Ay-developerweb/rmath && cd rmath
pip install maturin pytest numpy
maturin develop --release
pytest py_test
```

CI builds and tests on Linux, Windows and macOS for every pull request. To reproduce the benchmark page on your own hardware, run `python benchmarks/heavy/run_heavy.py` (see [Benchmarks](https://rmath-nine.vercel.app/benchmarks.html)). Rust sources are in `src/`, Python stubs in `rmath/*.pyi`.

## Author

**Ayomide Adediran** ([@Ay-developerweb](https://github.com/Ay-developerweb)), ayomideadediran45@gmail.com

## Multiprocessing

rmath works with every `multiprocessing` start method. A child created by `fork` runs each rmath
operation on the calling thread, because the parent's worker threads are not copied into it. Use
`spawn` or `forkserver` if the children should use several threads.

## License

[MIT](LICENSE)
