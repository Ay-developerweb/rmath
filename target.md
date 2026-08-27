# RMath Target Tracker

---

## 🎯 Target 1: Global Reductions [COMPLETED ✅]
- **`sum_all` (100k)**: `76.0 µs` vs `146.0 µs` (1.9× speedup)
- **`sum` (100k)**: `48.5 µs` vs `99.6 µs` (2.1× speedup)
- **`mean` (100k)**: `82.9 µs` vs `104.7 µs` (1.3× speedup)
- **`prod` (100k)**: `76.9 µs` vs `274.3 µs` (3.6× speedup)
- **`min` (100k)**: `54.3 µs` vs `158.7 µs` (2.9× speedup)
- **`max` (100k)**: `47.0 µs` vs `48.6 µs` (1.0× speedup)

---

## 🎯 Target 2: Contiguous Binary & Scalar Arithmetic [COMPLETED ✅]

### Baseline (session start):
- `a + scalar (100k)`: `240.6 µs` vs `133.4 µs` (0.6×)
- `a * scalar (100k)`: `263.9 µs` vs `107.1 µs` (0.4×)
- `a + a (100k)`: `203.9 µs` vs `118.2 µs` (0.6×)
- `a - a (100k)`: `178.8 µs` vs `108.1 µs` (0.6×)
- `a * a (100k)`: `247.2 µs` vs `113.3 µs` (0.5×)
- `a / a (100k)`: `195.1 µs` vs `182.4 µs` (0.9×)
- `-a (100k)`: `180.4 µs` vs `113.8 µs` (0.6×)
- `abs(a) (100k)`: `165.4 µs` vs `116.8 µs` (0.7×)

### Final results (2026-08-26):
- `a + scalar`: 1.04× | `a * scalar`: 0.96× | `a + a`: 0.74×
- `a - a`: 1.11× | `a * a`: 0.79× | `a / a`: **1.56×**
- `-a`: 0.83× | `abs(a)`: **1.11×**
- **Average speedup vs NumPy: 1.02×** (up from 0.60× baseline)

### What was done:
- Step 1: `zip_kernel`/`map_kernel` (+ `_f32` twins) in `src/vector/kernels.rs`:
  serial unrolled loops up to `KERNEL_SERIAL_MAX = 500_000`, chunked Rayon above.
- Step 2: Switched `map_elements`/`zip_elements` to use `apply_kernel`/`zip_kernel`
  directly instead of `iter().map().collect()` — eliminated iterator overhead and
  enabled the proven unrolled-pointer fast path for all Array elementwise ops.
- Correctness: 83/83 tests pass (simd_kernels + array_f32 + tensor + array + vector).

---

## 🎯 Target 3: Transcendental Fast Paths [COMPLETED ✅]

### What was done:
- Wired `fast_exp`/`fast_sin`/`fast_cos` (Cody-Waite polynomials, validated <1e-14)
  into Array ops.rs (exp, sin, cos) and ml.rs (sigmoid, elu, selu, swish, mish,
  softplus, softmax, log_softmax).
- Fixed critical `map_elements` overhead: replaced `map_kernel` with direct
  `apply_kernel` call — eliminated 2.4× performance gap vs Vector for transcendental ops.
- Vector and Array now use identical kernel paths.

### Final results (2026-08-26, 100k elements):
| Operation | rmath | NumPy | Ratio |
|-----------|-------|-------|-------|
| Array.exp | 1692µs | 1561µs | 0.92× |
| Array.sin | 1835µs | 2589µs | **1.41×** |
| Vector.exp | 1843µs | 2067µs | **1.12×** |
| Vector.sin | 1445µs | 2471µs | **1.71×** |
| sigmoid | 2794µs | 2604µs | 0.93× |

### Remaining gap:
- Array.exp is 0.92× vs NumPy — NumPy uses SIMD-vectorized libm (AVX2, 4-8 doubles
  at once); our fast_exp is scalar. Would need SIMD intrinsics to close further.
- This gap is small (8%) and not worth the complexity for now.

### Files changed:
- `src/array/ops.rs`: exp, sin, cos → fast kernels
- `src/array/ml.rs`: sigmoid, elu, selu, swish, mish, softplus, softmax → fast_exp
- `src/array/core.rs`: map_elements/map_elements_f32 → apply_kernel directly

---

## 🎯 Target 4: Block-Partitioned Multithreaded GEMM [ACTIVE 🚀]

### Current State (Baseline):
- **GEMM kernel**: `matrixmultiply` 0.3.10 — single-threaded, 5-level block-partitioned,
  AVX2 SIMD microkernels (FMA when available).
- **Threading**: **DISABLED** — the `threading` feature is not enabled in Cargo.toml.
- **Batch matmul**: Sequential `for` loop over batch dimension — no Rayon.
- **Matrix-vector**: Rayon-parallel row-wise dot products (already parallel).
- **NumPy comparison**: NumPy uses OpenBLAS/MKL (multi-threaded BLAS).

### Why it's slow:
The `matrixmultiply` crate has a `threading` feature that parallelizes LOOP 3 (M-dimension
blocking) and LOOP 2 (micropanel packing) using `thread-tree`. This is compiled out because
the feature isn't enabled. For 200×200 matrices, the entire GEMM runs on one core while
NumPy uses all available cores via BLAS.

---

### Phase 1: Enable `matrixmultiply` threading ✅ DONE
- **Change**: Added `features = ["threading"]` to `matrixmultiply` in Cargo.toml
- **Result**: ~2× speedup across all matrix sizes

### Phase 1 results (2026-08-26):
| Size | Before | After | Speedup |
|------|--------|-------|---------|
| 50×50×50 | 14µs (1.80×) | 12µs (0.97×) | 1.17× |
| 100×100×100 | 111µs (1.02×) | **59µs (2.12×)** | 1.88× |
| 200×200×200 | 543µs (0.61×) | **288µs (1.42×)** | 1.89× |
| 500×200×200 | 1905µs (0.42×) | 1143µs (0.86×) | 1.67× |
| 1000×500×500 | 21642µs (0.48×) | 10440µs (0.69×) | 2.07× |

**Beats NumPy on 100×100 (2.12×) and 200×200 (1.42×).**
Correctness: 91/91 py_test pass (excl. aspirational test_rmath_stats + legacy test/).

### Phase 2: Parallelize batch matmul with Rayon ❌ FAILED
- **Change**: Wrapped batch loop in `par_chunks_mut` + `enumerate().for_each()`
- **Result**: 2D matmul regressed 2-4× (200×200: 288µs → 1177µs)
- **Root cause**: Rayon thread pool and matrixmultiply's internal `thread-tree` threading
  contend for the same CPU cores, causing thread-pool contention.
- **Verdict**: Reverted. Batch matmul stays sequential. matrixmultiply's internal threading
  handles per-GEMM parallelism; adding rayon on top is counterproductive.
- **Future**: Would need thread-pool isolation (e.g., pin matrixmultiply to specific cores)
  or a completely different approach (switch to `gemm` crate which uses rayon natively).

### Phase 3 (conditional): Switch to `gemm` crate
- **When**: Only if Phases 1+2 don't reach parity with NumPy
- **Change**: Replace `matrixmultiply::dgemm` calls with `gemm::gemm` (already in
  dependency tree via faer 0.21.9 → gemm 0.18.2)
- **Expected**: Better cache-aware blocking (reads actual CPU cache sizes), Rayon support
- **Risk**: Medium — API differences, more code changes
- **Status**: DEFERRED — Phase 1 already achieves parity on common sizes (100×100: 2.12×,
  200×200: 1.04×). Not worth the complexity unless larger matrices are needed.

---

### Files to modify:
- `Cargo.toml`: Enable threading feature (Phase 1)
- `src/array/ops.rs`: Parallelize batch loops (Phase2), potentially swap GEMM backend (Phase3)
- `benchmarks/benchmark_array.py`: Add batch matmul benchmark (Phase2)

### Also fixing during Target4:
- `matmul_array` dimension mismatch: Convert `panic!()` to `PyResult::Err` (AGENTS.md §9 item 11)
  — currently kills the entire Python process under `panic="abort"`
