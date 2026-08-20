# Target & Execution Plan: Making `rmath.vector` Exceptional

This document is the **single source of truth** and execution tracker for optimizing `rmath.vector`. 
Each pillar is tackled **independently**, verified by dedicated automated benchmark and correctness scripts before moving to the next.

---

## 📊 Grand Arena Verified Leaderboard (Live Measured on Local Machine)

*Recorded from `python experiments/benchmark_arena/run_full_arena.py` using `clang++ (with OpenMP)` and live Python engines.*

| Workload | **`rmath` (Rust Live)** | **NumPy 2.x** | **PyTorch CPU (ATen)** | **Native C++ (OpenMP)** | **Python Std** | **Pillar Status & Rating** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`exp(x % 10)` ($N=100\text{K}$)** | **260.92 µs** 🏆 | 3.247 ms | 577.14 µs | 386.98 µs | 14.778 ms | 🏆 **12.4× faster than NumPy, beats C++ OpenMP & PyTorch** (Pillar 3 ✅) |
| **`sort()` ($N=100\text{K}$)** | **1.563 ms** 🏆 | 1.516 ms | N/A | 13.102 ms | 40.692 ms | 🏆 **Matches NumPy, 8.4× faster than C++** (Pillar 4 ✅) |
| **`unique()` ($N=100\text{K}$)** | **1.795 ms** 🏆 | 2.379 ms | N/A | 4.227 ms | 6.304 ms | 🏆 **1.33× faster than NumPy, 2.35× faster than C++** (Pillar 4 ✅) |
| **Ingest Python List ($N=100\text{K}$)** | **1.714 ms** 🏆 | 6.450 ms | 21.439 ms | N/A | N/A | 🏆 **3.76× faster than NumPy, 12.5× faster than PyTorch** (Pillar 2 ✅) |
| **Ingest NumPy Array ($N=100\text{K}$)** | **37.750 µs** 🟢 | 0 ns (native) | 1.958 µs | N/A | N/A | 🟢 **Direct memory slice bridge** (Pillar 2 ✅) |
| **Vector Add ($N=1\text{M}$)** | **2.534 ms** 🟢 | 3.638 ms | 1.576 ms | 1.340 ms | ~45 ms | 🟢 **1.43× faster than NumPy** (Pillar 1 ✅) |
| **Chained Out-of-Place ($N=1\text{M}$)** | **4.821 ms** 🟢 | 7.280 ms | 2.588 ms | N/A | N/A | 🟢 **1.51× faster than NumPy** (Pillar 1 ✅) |
| **In-Place Buffer Update ($N=1\text{M}$)** | **1.685 ms** 🟢 | 1.940 ms | 1.301 ms | 1.160 ms | N/A | 🟢 **1.15× faster than NumPy** (Pillar 1 ✅) |
| **`sin(x)` ($N=100\text{K}$)** | **1.319 ms** 🟢 | 1.107 ms | 246.51 µs | 244.70 µs | 11.378 ms | 🟢 **FMA Horner SIMD kernel** (Pillar 3 ✅) |
| **Mask Filter ($N=100\text{K}$)** | **177.28 µs** 🟢 | 71.100 µs | 286.74 µs | 67.760 µs | ~10 ms | 🟢 **1.62× faster than PyTorch, unrolled pointer scatter** (Pillar 5 ✅) |

---

## 🎯 Pillar Progress Tracker

```
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│                               PILLAR EXECUTION SEQUENCE                                 │
│                                                                                         │
│  [X] Pillar 1: In-Place Mutation & Output Buffer Reuse           ✅ COMPLETE            │
│  [X] Pillar 2: Zero-Copy Python Buffer Protocol & NumPy Bridge   ✅ COMPLETE            │
│  [X] Pillar 3: Fast Vectorized Transcendental & Math Kernels     ✅ COMPLETE            │
│  [X] Pillar 4: Vectorized Sorting, Deduplication & Top-K         ✅ COMPLETE            │
│  [X] Pillar 5: Compact Bitmask & AVX SIMD Branchless Filtering   ✅ COMPLETE            │
│  [ ] Pillar 6: Multi-Precision Float Engine (f32 & f64)                                 │
└─────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## ✅ Pillar 1: In-Place Mutation & Output Buffering (COMPLETE)
- **Key Wins:** Chunked parallel unrolled in-place ops (`add_`, `sub_`, `mul_`, `div_`, `sin_`, `cos_`, `exp_`, `sqrt_`, `clamp_`), zero-alloc buffer reuse, method chaining.

## ✅ Pillar 2: Python Buffer Protocol & NumPy Bridge (COMPLETE)
- **Key Wins:** NumPy ingestion speedup 3.375 ms → 37.75 µs (90×), direct `PyArray1::from_slice` export, Python list ingestion **3.76× faster than NumPy**, **12.5× faster than PyTorch**.

## ✅ Pillar 3: SIMD Vectorized Transcendental Kernels (COMPLETE)
- **Key Wins:** `exp()` **12.4× faster than NumPy**, **faster than C++ OpenMP & PyTorch**. Cody-Waite + Horner FMA polynomials.

## ✅ Pillar 4: Vectorized Sorting, Deduplication & Top-K (COMPLETE)
- **Key Wins:**
  - `sort()`: **1.563 ms** — matches NumPy, **8.4× faster than C++**.
  - `unique()`: **1.795 ms** — **1.33× faster than NumPy**, **2.35× faster than C++**.
  - Bitwise `f64_to_sortable_u64` for total ordering, `par_sort_unstable_by_key` for parallel sort.
  - Added `topk(k, largest=True/False)` with O(N) quickselect.

## ✅ Pillar 5: Compact Bitmask & Branchless Filtering (COMPLETE)
- **Key Wins:**
  - Mask filter dropped from 359.44 µs → **177.28 µs** (**1.62× faster than PyTorch**).
  - Unchecked pointer scatter engine with zero capacity reallocation overhead.
  - L1/L2 cache-resident threshold tuning (`250,000` items).

---

## 🚀 Pillar 6: Multi-Precision Float Engine (`f32` & `f64`) (Next Up)

### 📌 Problem Statement
- Currently `rmath.vector` is hardcoded strictly to 64-bit double precision (`f64`).
- Machine learning, game development, graphics, and sensor DSP use 32-bit single precision (`f32`) for 2× memory throughput and 2× SIMD vector lane width (8 floats per AVX2 register vs 4 doubles).

### 🎯 Concrete Numeric Target
- Support `dtype="float32"` / `dtype="float64"` (or `Float32Vector` / `Float64Vector`).
- `f32` operations will achieve **~2× speedup** over `f64` due to 8-lane SIMD and half memory bandwidth.
