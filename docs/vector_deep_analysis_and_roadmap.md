# `rmath.vector` Deep Evaluation, Comparative Analysis & Blueprint for Exceptionality

---

## Executive Summary

`rmath.vector` is designed as a **high-performance, GIL-releasing 1D mathematical engine** bridging Rust and Python. Its current architecture features:
- **Three-Tier Storage Model**: `Inline([f64; 32], n)` for L1-cache zero-allocation stack execution, `Heap(Arc<Vec<f64>>)` with Copy-on-Write for large vectors, and `VirtualRange` / `Projected` for zero-allocation mathematical sequences.
- **Multithreaded Acceleration**: Automatic Rayon thread pool scheduling for workloads with $N \ge 8,192$ elements.
- **Raw Pointer Unchecked Operations**: 8-element unrolled strips for hot reductions (`norm_l1`, `norm_l2`, `dot`).

### Current Benchmark Standing
- **Bulk Math & Reductions ($N = 10^5$)**: 4× to 4,000× faster than pure Python (`sqrt` 162×, `diff` 133×, `dot` 89×, `sum_range` 4,011×).
- **Small Vectors ($N \le 32$)**: 0.40 µs vs NumPy's 2.55 µs (6.4× faster due to Inline stack storage and low interpreter invocation overhead).
- **Large Allocation / Iteration Bottlenecks**: Python per-element iteration (`__iter__`) runs at 0.02× due to FFI boundary crossing, and large array operations experience memory allocation overhead compared to pre-allocated SIMD buffers.

---

## Part 1: Comprehensive Comparative Analysis

To evaluate what is needed to make `rmath.vector` truly **exceptional**, we benchmark its architecture against the industry leaders:

| Dimension | `rmath.vector` (Current) | **NumPy (v2.x)** | **PyTorch (ATen)** | **Polars / Arrow** | **C++ Eigen / xsimd / SLEEF** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Small Vector ($N \le 32$)** | **Inline stack storage ([f64; 32])** — Ultra fast (0.40 µs) | Heap allocated PyArrayObject (~2.5 µs overhead) | Heavy ATen Tensor metadata (~5 µs overhead) | ChunkedArray heap overhead | Pure stack `Eigen::Vector3d` |
| **SIMD Vectorization** | LLVM auto-vectorization + manual pointer unrolling | Dynamic CPU Dispatch (AVX2/AVX-512/NEON/SVE) via Highway | Native Vectorized kernels with OpenMP/AVX2/512 | Bit-mask SIMD kernels | Explicit SIMD intrinsics + SLEEF math |
| **Transcendental Math (`sin`, `exp`, `log`)** | Scalar `f64::sin` inside Rayon worker threads | Vectorized `SLEEF` / Intel SVML kernels | Vectorized ATen kernels (`sleef` backend) | Vectorized ufuncs | Fully vectorized register math (4-8x faster) |
| **Memory Allocation Model** | Creates new `Arc<Vec<f64>>` per operation | Allocates new ndarray unless `out=` is passed | Supports in-place `add_`, `mul_`, pre-allocated buffers | Immutable chunked buffers + boolean bitmasks | Zero-allocation expression templates |
| **Zero-Copy Interoperability** | `extract::<Vec<f64>>()` (Element extraction overhead) | Python Buffer Protocol (`Py_buffer`) & C-API | PEP 3118 Buffer Protocol + DLPack | Apache Arrow C Data Interface | Raw pointer memory views |
| **Dtypes Support** | `f64` only | `float16`, `float32`, `float64`, `int8-64`, `complex` | Full tensor dtypes (`bfloat16`, `fp32`, `fp64`, etc.) | Full Arrow dtypes | Templated `<T>` |
| **Filtering & Masking** | Vector mask (`gt_mask`) 33× faster than Python | Boolean ndarray indexing (SIMD mask) | Boolean tensor indexing (`tensor[mask]`) | Bitmap bit-packing (64 bools per `u64`) | Bitwise AVX mask blend |
| **Sorting** | `pdqsort` (standard library) | QuickSort / Heapsort / Timsort / RadixSort | Parallel `thrust` / AVX Sort | AVX-512 vectorized Radix Sort | Vectorized Bitonic / Radix Sort |

---

## Part 2: Critical Bottleneck Diagnostics

### 1. The Transcendental Vectorization Gap (SIMD Math)
- **Current state**: Operations like `.sin()`, `.cos()`, `.exp()`, `.log()` execute via `f64::sin(x)`. While Rayon distributes elements across threads, standard scalar libm transcendentals take **~40–100 CPU cycles per element**.
- **The Opportunity**: SIMD math libraries (e.g. `sleef` or fast polynomial approximations / `wide` crate / AVX-512 / AVX2 FMA) evaluate 4 `f64` (AVX2) or 8 `f64` (AVX-512) transcendentals simultaneously in **~12–25 cycles per vector**, yielding an immediate **3× to 5× throughput increase on heavy math**.

### 2. High-Frequency Allocation Churn & Missing In-Place Mutators
- **Current state**: Chaining operations (`(v1 + v2) * 3.0 - v3`) creates 3 intermediate `Arc<Vec<f64>>` heap allocations.
- **The Opportunity**:
  1. Add in-place mutating operations: `v.add_()`, `v.mul_()`, `v.sin_()`, and in-place Python dunder methods `__iadd__`, `__imul__`.
  2. Implement an optional `out` parameter: `rv.add(v1, v2, out=v3)` allowing zero-allocation execution loops.

### 3. Missing PEP 3118 Buffer Protocol & DLPack Zero-Copy Bridges
- **Current state**: Creating a `Vector` from a NumPy array currently converts through sequence extraction if passed directly, incurring $O(N)$ translation cost.
- **The Opportunity**: Implement `__getbuffer__` and `__releasebuffer__` in PyO3. This enables:
  - `np.asarray(v)` to be a **zero-copy $O(1)$ memory view**.
  - `Vector.from_numpy(np_arr)` and `Vector.from_buffer(obj)` to directly borrow or take ownership of the memory buffer without copying bytes.

### 4. Dynamic Dispatch Overhead in `Projected` Vectors
- **Current state**: `VectorStorage::Projected` stores `Arc<dyn Fn(usize) -> f64>`. Invoking `dyn Fn` per element entails a virtual function call overhead (~2-5 ns per element) which completely prevents compiler inlining and vectorization.
- **The Opportunity**: Replace dynamic trait object closures with a static enum-based AST / Expression Template pipeline (`enum Expr { Range, Sin(Box<Expr>), AddScalar(Box<Expr>, f64) }`), allowing the compiler to generate fused SIMD loops with zero dynamic dispatch.

### 5. Single Precision (`f32`) & Generic Vector Engine
- **Current state**: `Vector` is strictly 64-bit float (`f64`).
- **The Opportunity**: In machine learning, graphics, audio, and physics simulations, `f32` is standard. `f32` vectors cut memory bandwidth in half (50% cache footprint) and double SIMD lane throughput (8 `f32` on AVX2, 16 `f32` on AVX-512).

### 6. Vectorized Bitmask Filtering
- **Current state**: `filter_by_mask` uses an `f64` vector mask where values are checked `> 0.0`.
- **The Opportunity**: Implement compact bitmask vectors (using `u64` bit-flags, 64 boolean masks per 8 bytes) and AVX2 `_mm256_maskstore_pd` / AVX-512 `_mm512_mask_compressstoreu_pd` to compress-filter data directly into destination buffers without branch penalties.

---

## Part 3: The 6-Pillar Roadmap to Make `rmath.vector` Exceptional

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                    RMath Vector: Next-Generation Architecture                │
├──────────────────────────────────────────────────────────────────────────────┤
│  Pillar 1: Hardware-Vectorized Compute (AVX2/AVX-512/NEON SIMD + Fast Math)  │
│  Pillar 2: Zero-Copy Python Buffer Protocol (PEP 3118, NumPy, DLPack)        │
│  Pillar 3: Zero-Allocation In-Place & Scratch Buffer Re-use                  │
│  Pillar 4: Fused Static Expression Pipelines (Zero Dynamic Dispatch)         │
│  Pillar 5: Compact Bitmask & AVX-512 Compress-Store Filtering                │
│  Pillar 6: High-Performance Multi-Type Support (f32, f64, Complex)           │
└──────────────────────────────────────────────────────────────────────────────┘
```

### Pillar 1: Explicit SIMD & Fast Vectorized Math
- Integrate explicit SIMD kernels for common arithmetic and transcendental functions using `multiversion` and architecture-specific vector registers:
  - Fused Multiply-Add (FMA): `v.fma(a, b)` $\rightarrow a \cdot x + b$ in a single CPU instruction.
  - Vectorized Fast Trig & Exp: Chebyshev / Remez polynomial approximations with SIMD registers.

### Pillar 2: Native Zero-Copy Interop
- Implement the Python Buffer Protocol (`PyBufferProtocol` / `__getbuffer__`) on `Vector`.
- Provide zero-copy converters:
  - `Vector.from_numpy(arr)`
  - `Vector.from_memoryview(mv)`
  - `v.to_numpy(copy=False)`
  - `v.to_torch()`

### Pillar 3: In-Place Mutation & Output Buffering
- Add in-place operators:
  - `v.add_(other)`, `v.mul_(other)`, `v.sin_()`, `v.clamp_(min, max)`
  - Dunder methods `__iadd__`, `__isub__`, `__imul__`, `__itruediv__`
  - Function signatures with `out` buffers: `rv.add(a, b, out=dest)`

### Pillar 4: SIMD Bitmask Filtering
- Create `BitMask` (compressed 1-bit boolean storage) for boolean queries (`v.gt(5.0)` $\rightarrow$ `BitMask`).
- Apply SIMD gather/compress (`_mm512_mask_compressstoreu_pd`) for instant filtering without allocating temporary float arrays.

### Pillar 5: Vectorized Sorting & Deduplication
- Replace `HashSet` in `v.unique()` with parallel in-place sort + `dedup` using pdqsort/radix, transforming `unique` from a 0.90× bottleneck to a 10×+ speedup.
- Add `topk(k)` and `argtopk(k)` using parallel partial heap selection ($O(N \log K)$).

### Pillar 6: Dual-Precision / Multi-Precision Engine
- Support `VectorF32` / `VectorF64` or a unified generic dispatcher, unlocking double throughput for 32-bit floating point compute.

---

## Part 4: Verification & Comparison Strategy

To prove exceptionality, future benchmarks will be evaluated across three tiers:
1. **Vs Python Standard Library & math/statistics**: Maintain 50×–4000× speedups across all domains.
2. **Vs NumPy 2.x**:
   - Small $N \le 32$: Outperform NumPy by **3× to 8×** (Inline tier zero-overhead).
   - Medium $N \in [10^3, 10^5]$: Match or exceed NumPy by **1.2× to 3×** (Rayon parallelization + SIMD).
   - Large $N \ge 10^6$: Win on multi-core scaling via fine-tuned Rayon work-stealing.
3. **Vs PyTorch CPU (ATen)**: Match tensor vectorization throughput while maintaining much lower initialization and invocation latency.
