# rmath.array

The core module — creation functions, types, optimizers, and submodule access.

## Import

```python
import rmath.array as ra

A = ra.rand(100, 100)
B = ra.randn(100, 100)
C = A @ B              # 2.1x faster matmul

print(C.shape)         # (100, 100)
print(C.mean())        # parallel reduction
print(C.to_numpy())    # convert to NumPy
```

You can also import `Array` directly from the top level:

```python
from rmath import Array

A = Array.rand(100, 100)
```

But `rmath.array` gives you the full namespace (32 names).

## Namespace

| Category | Names |
|----------|-------|
| **Types** | `Array`, `Tensor`, `LazyArray`, `MmapArray`, `ChunkIterator`, `MmapChunkIterator`, `ArrayBool`, `ArrayBoolIter` |
| **Random** | `Generator`, `permutation`, `integers`, `randint`, `choice`, `manual_seed`, `seed` |
| **Creation** | `zeros`, `ones`, `arange`, `range`, `rand`, `randn`, `rand_uniform`, `normal`, `uniform`, `rand_seeded`, `randn_seeded` |
| **Optimizers** | `SGD`, `Adam` |
| **Autograd** | `is_grad_enabled`, `set_grad_enabled` |
| **Submodules** | `linalg`, `nn` |

Random draws are documented separately on the [RNG / Generators](/api/rng)
page.

## Creation Functions

| Function | Signature | Description |
|----------|-----------|-------------|
| `zeros` | `(rows, cols) -> Array` | Zeros array |
| `ones` | `(rows, cols) -> Array` | Ones array |
| `arange` | `(start, stop, step) -> Array` | Range with step |
| `range` | `(start, stop, step) -> Array` | Range with step |
| `rand` | `(*shape, seed=None) -> Array` | Uniform [0, 1) |
| `randn` | `(*shape, seed=None) -> Array` | Standard normal |
| `rand_uniform` | `(*shape, seed=None) -> Array` | Uniform [0, 1) |
| `normal` | `(loc, scale, *shape, seed=None) -> Array` | Normal distribution |
| `uniform` | `(low, high, *shape, seed=None) -> Array` | Uniform [low, high) |
| `rand_seeded` | `(shape, seed) -> Array` | Reproducible uniform |
| `randn_seeded` | `(shape, seed) -> Array` | Reproducible normal |

```python
import rmath.array as ra

ra.zeros(3, 3)                    # 3x3 zeros
ra.ones(2, 4)                     # 2x4 ones
ra.ones(5)                        # five ones (1-D)
ra.column_stack([ra.ones(2), ra.Array([[1, 2], [3, 4]])])  # [[1, 1, 2], [1, 3, 4]]
ra.Array([7]).item()              # 7.0, only for a single element
ra.arange(0, 10, 1)               # [0, 1, ..., 9]
ra.range(0, 10, 2)                # [0, 2, 4, 6, 8]
ra.rand(100, 100)                 # 100x100 uniform [0, 1)
ra.randn(64, 32)                  # 64x32 standard normal
ra.rand_uniform(3)                # 3 elements uniform [0, 1)
ra.normal(0.0, 1.0, 5)            # 5 samples from N(0, 1)
ra.uniform(0.0, 1.0, 5)           # 5 samples from U(0, 1)
ra.rand_seeded([3, 3], 42)        # reproducible 3x3 uniform
ra.randn_seeded([3, 3], 42)       # reproducible 3x3 normal
```

## Boolean Arrays

Comparisons on `Array` return an `ArrayBool` — a bit-packed boolean array
(1 bit per element), not a 0.0/1.0 float array.

| Method | Signature | Description |
|--------|-----------|-------------|
| `sum` / `count` | `() -> int` | Number of `True` |
| `all` / `any` | `() -> bool` | Reductions |
| `nonzero` | `() -> VectorInt` | Indices where the value is `True` |
| `tolist` | `() -> list[bool]` | Python list |
| `to_numpy` | `() -> ndarray` | NumPy `bool_` array |
| `astype` | `(dtype) -> Array` | Cast to a numeric `Array` |

Properties: `dtype`, `ndim`, `shape`, `size`.

```python
import rmath.array as ra

m = ra.ArrayBool([True, False, True, True, False])
print(m)
print('dtype', m.dtype, 'ndim', m.ndim, 'shape', m.shape, 'size', m.size)
print('sum  ', m.sum(), 'count', m.count())
print('all  ', m.all(), 'any', m.any())
print('list ', m.tolist())
print('nz   ', m.nonzero())
```

```
ArrayBool([True, False, True, True, False], dtype=bool)
dtype bool ndim 1 shape [5] size 5
sum   3 count 3
all   False any True
list  [True, False, True, True, False]
nz    [0, 2, 3]
```

Comparison operators produce one directly:

```python
import rmath.array as ra

a = ra.Array([1.0, 2.0, 3.0, 4.0])
b = ra.Array([1.0, 9.0, 3.0, 9.0])
m = a == b
print(m)
print(type(m).__name__)
print('a > 2   ', (a > 2.0).tolist())
print('astype  ', (a > 2.0).astype('float64'))
```

```
ArrayBool([True, False, True, False], dtype=bool)
ArrayBool
a > 2    [False, False, True, True]
astype   Array([0.0, 0.0, 1.0, 1.0], dtype=float64)
```

`ArrayBoolIter` is the iterator yielded by `iter()` over an `ArrayBool`; you
rarely need to name it directly.

```python
import rmath.array as ra

m = ra.ArrayBool([True, False, True])
print('iter type', type(iter(m)).__name__)
print('list     ', list(m))
```

```
iter type ArrayBoolIter
list      [True, False, True]
```

## Autograd Control

```python
import rmath.array as ra

print(ra.is_grad_enabled())    # True
ra.set_grad_enabled(False)     # disable gradient tracking
print(ra.is_grad_enabled())    # False
ra.set_grad_enabled(True)      # re-enable
```

## Optimizers

Available as `rmath.nn.optim.Adam`, `rmath.Adam`, or `rmath.array.Adam`.

```python
import rmath.array as ra

# Adam
W = ra.Tensor(ra.randn(4, 3), requires_grad=True)
b = ra.Tensor(ra.zeros(1, 3), requires_grad=True)
opt = ra.Adam([W, b], lr=1e-3)

# SGD with momentum
opt = ra.SGD([W, b], lr=0.01, momentum=0.9)
```

| Class | Signature | Description |
|-------|-----------|-------------|
| `SGD` | `(params, lr, momentum=0.0)` | SGD with optional momentum |
| `Adam` | `(params, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8)` | Adam optimizer |

## LazyArray

Memory-efficient lazy evaluation — operations build a pipeline, executed on demand.

```python
import rmath.array as ra

lazy = ra.ones(10, 10).lazy().mul(5).abs()
arr = lazy.execute()      # run the pipeline → Array
print(arr.to_list())      # [[5.0, 5.0, ...], ...]
```

| Method | Description |
|--------|-------------|
| `lazy()` | Convert Array to LazyArray |
| `execute()` | Run pipeline, return Array |
| `mul(x)` | Lazy multiply |
| `add(x)` | Lazy add |
| `abs()` | Lazy abs |
| `sin()` | Lazy sin |
| `cos()` | Lazy cos |
| `exp()` | Lazy exp |
| `pow(x)` | Lazy power |
| `sigmoid()` | Lazy sigmoid |
| `sum()` | Lazy sum |
| `peek()` | Inspect pipeline |
| `load()` | Execute and load |
| `open(path)` | Open a CSV file lazily (static) |
| `open_bin(path, rows, cols)` | Open a raw binary file lazily (static) |

## MmapArray

Memory-mapped array for large datasets — data lives on disk, loaded in chunks.

`save_bin` writes raw f64 values row-major (no header). `MmapArray.mmap` reads it back — you must provide `rows` and `cols` since there's no metadata in the file.

`MmapArray.open` handles `.rmath` and `.npy` files directly: shape and dtype come from the file header, so no dimensions are needed.

```python
import rmath.array as ra

# save array to raw binary
a = ra.Array.rand(1000, 512)
a.save_bin("data.bin")                # 1000*512*8 = 4MB raw f64

# open as memory-mapped (must know the shape for raw .bin)
mm = ra.MmapArray.mmap("data.bin", 1000, 512)

# .rmath / .npy files carry their shape and dtype in the header
a.save("data.rmath")
mm2 = ra.MmapArray.open("data.rmath")

row = mm.get_row(0)                   # → list [float, ...]
val = mm.get_element(0, 1)            # → float
rows = mm.load_rows(0, 100)           # → Array (100, 512)
all_data = mm.load_all()              # → Array (1000, 512)

# iterate in chunks (each chunk is an Array)
for chunk in mm.chunks(256):
    print(chunk.shape)                # (256, 512)
```

| Method | Signature | Returns | Description |
|--------|-----------|---------|-------------|
| `mmap` | `(path, rows, cols)` | `MmapArray` | Open raw f64 binary |
| `open` | `(path)` | `MmapArray` | Open `.rmath` / `.npy` (header provides shape) |
| `get_row` | `(i)` | `list` | Load single row |
| `get_element` | `(r, c)` | `float` | Load single element |
| `load_rows` | `(start, end)` | `Array` | Load row range |
| `load_all` | `()` | `Array` | Load entire array |
| `chunks` | `(chunk_size)` | `ChunkIterator` | Iterate in chunks |

## File Formats

| Format | Method | Header | Notes |
|--------|--------|--------|-------|
| `.rmath` | `save(path)` / `Array.load(path)` | Minimal header | Fastest, native format |
| `.bin` | `save_bin(path)` / `Array.load_bin(path, rows, cols)` | None | Raw f64 row-major — shape must be supplied |
| `.csv` | `save_csv(path)` / `Array.load_csv(path)` / `Array.load_csv_with_header(path)` | Text | Human-readable; the header variant returns `(Array, column_names)` |
| `.safetensors` | `save_safetensors(key, path)` / `Array.load_safetensors(key, path)` | yes | HuggingFace format, needs key name |
| `.npy` | `save_npy(path)` / `Array.load_npy(path)` | NumPy header | NumPy array; f32/f64 dtype round-trips |
| `.npz` | `save_npz(path, {"name": arr})` / `Array.load_npz(path)` | NumPy header | Multi-array archive; loads as `dict[str, Array]` |

```python
import rmath.array as ra
import numpy as np

a = ra.Array.rand(3, 3)

# rmath native (fastest)
a.save("model.rmath")
loaded = ra.Array.load("model.rmath")

# raw binary (for mmap)
a.save_bin("model.bin")
mm = ra.MmapArray.mmap("model.bin", 3, 3)
loaded = ra.Array.load_bin("model.bin", 3, 3)

# safetensors
a.save_safetensors("weight", "model.safetensors")
loaded = ra.Array.load_safetensors("weight", "model.safetensors")

# NumPy .npy / .npz
a.save_npy("model.npy")
loaded = ra.Array.load_npy("model.npy")
a.save_npz("model.npz", {"weight": a})
loaded = ra.Array.load_npz("model.npz")["weight"]
mm = ra.MmapArray.open("model.npy")

# NumPy interop (in-memory)
np_arr = np.array([[1.0, 2.0], [3.0, 4.0]])
rm_arr = ra.Array.from_numpy(np_arr)      # numpy → rmath
back = rm_arr.to_numpy()                  # rmath → numpy
```

## Submodules

```python
import rmath.array as ra

# Linear algebra
ra.linalg.solve(A, b)
ra.linalg.inv(A)
ra.linalg.svd(A)

# Neural network
ra.nn.relu(x)
ra.nn.sigmoid(x)
ra.nn.mse_loss(pred, target)
```

| Module | Description |
|--------|-------------|
| [rmath.array.linalg](/api/linalg) | Linear algebra: solve, inv, QR, SVD, eigenvalues, Cholesky |
| [rmath.array.nn](/api/nn) | Activations, differentiable losses, optimizers, weight init |
