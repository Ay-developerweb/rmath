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

## 🎯 Target 2: Contiguous Binary & Scalar Arithmetic [ACTIVE 🚀]

### Baseline:
- `a + scalar (100k)`: `240.6 µs` vs `133.4 µs` (0.6×)
- `a * scalar (100k)`: `263.9 µs` vs `107.1 µs` (0.4×)
- `a + a (100k)`: `203.9 µs` vs `118.2 µs` (0.6×)
- `a - a (100k)`: `178.8 µs` vs `108.1 µs` (0.6×)
- `a * a (100k)`: `247.2 µs` vs `113.3 µs` (0.5×)
- `a / a (100k)`: `195.1 µs` vs `182.4 µs` (0.9×)
- `-a (100k)`: `180.4 µs` vs `113.8 µs` (0.6×)
- `abs(a) (100k)`: `165.4 µs` vs `116.8 µs` (0.7×)

### Optimization:
- Direct monomorphic AVX2 unrolled loop for identical shapes and contiguous memory.
- Bypassing closure indirection and Rayon synchronization for $\le 500\text{k}$ elements.

### Progress 2026-08-26 (steps 1+2 of the plan):
- Step 1: `zip_kernel`/`map_kernel` (+ `_f32` twins) in `src/vector/kernels.rs`:
  serial unrolled loops up to `KERNEL_SERIAL_MAX = 500_000`, chunked Rayon above.
- Step 2: killed the hidden output-buffer **memset** — the ≤500k serial zone now
  builds output via exact-size `collect()` (one allocation, no zeroing pass,
  auto-vectorized). Kernels handle only the >500k parallel zone.
- Correctness: 66/66 (array_f32/tensor/array/sorting suites) after step 2.
- Measured @100k vs NumPy (medians):
  - Baseline session start: **avg 0.60×**
  - After steps 1+2, calm machine: **avg 0.92×** — wins: `a/a` **1.16×**,
    `abs(a)` **1.23×**; near-parity: `-a` 0.97×, `a-a` 0.93×, `a*a` 0.86×
  - Under heavy system load both sides inflate ~4-5× but rmath ratios hold ≈1.0×
- Remaining gap: `a * scalar` (0.64×) and general per-op fixed costs
  (`to_contiguous` metadata clones, Arc wrap). Next lever if needed: trim
  redundant shape/dtype clones along the op path before touching unsafe T2.

---

## 📋 Upcoming Targets
- **Target 3**: Elementwise Unary Math Fast Paths (`floor`, `ceil`, `recip`, `sqrt`, `abs`)
- **Target 4**: Block-Partitioned Multithreaded GEMM
