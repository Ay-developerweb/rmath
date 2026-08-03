# rmath — Insane-Speed Engine Plan (Unsafe Rust)

> **Status:** PLAN ONLY — no code in the codebase yet.
> **Goal:** Maximize throughput of `Vector`, `Array`, and `Tensor` (autograd) hot loops
> using 5 targeted unsafe-Rust techniques, each **documented, benchmarked in isolation,
> and only adopted if the trade-off favors the library.**
> **Workflow:** plan → prove in standalone harness (no maturin) → port only the winners → verify.

---

## 1. Objective & Scope

Rmath's performance-critical paths today already use:
- Rayon `par_iter` above `PAR_THRESHOLD` (8_192)
- Manual 8× loop unrolling in `dot`, `norm`, `norm_l1`
- Kahan / Welford compensated reductions
- Three-tier `VectorStorage` (Inline / Heap / VirtualRange / Projected)

The **remaining** bottleneck is not parallelism — it's **per-element overhead in the scalar
loops**: bounds checks, zero-initialization of output buffers, `Arc` cloning into threads,
imprecise iterator sizing, and copies across representation boundaries.

This plan applies 5 techniques, each mapped to a concrete existing hot path.

---

## 2. The Five Techniques (target → where → why → proof)

### Technique 1 — Unchecked indexing (`get_unchecked`)

**What it is**
Replace `slice[i]` / `Vec[i]` (which the compiler emits a bounds-check for) with
`slice.get_unchecked(i)`, asserting the pre-condition (index < len) **once**, up front.

**Where it applies (in rmath today)**
| Site | File |
|------|------|
| `dot` unpacked tail after unroll loop | `src/vector/core.rs` |
| `norm` / `norm_l1` unroll tail | `src/vector/core.rs` |
| `map_internal` Inline loop | `src/vector/core.rs` |
| `kahan_sum` serial loop | `src/vector/core.rs` |
| `welford` serial loop | `src/vector/core.rs` |
| `Array::get(&[..])` nested-index computation | `src/array/core.rs` |
| Tensor autograd backward matmul/Tanh loops | `src/array/autograd.rs` |

**Why**
In an `Iterator::enumerate()` loop where the compiler **cannot prove** the element
pointer stays in bounds (e.g., after arithmetic on the index, or across a closure
boundary), LLVM inserts a bounds check per element. Unchecking tells the CPU the
address can be used unconditionally, removing a compare+could-branch per iteration.

**Trade-off / risk**
- **UB if any index ≥ length.** Mitigated by: (a) a single invariant check before the
  loop (debug_assert + release check), (b) loops generated from `0..n` where `n == len`,
  (c) never used on indices derived from untrusted/Python input without a prior check.
- **Favors lib?** Yes for `n ≥ 4`. The check is amortized to once; the per-element
  branch is removed. For tiny `n < 32` (Inline tier) the win is noise, so we gate it
  behind `n >= 32`.

**Proof (to run standalone)**
Microbench: `sum_checked` vs `sum_unchecked` over 1M/10M f64. Report ns/element and
relative speedup. Also measure effect on `dot` and `norm` under `-O` + `lto`.

---

### Technique 2 — Build buffers without zero-initialization

**What it is**
Avoid `vec![0.0; n]` / `[0.0; N]` followed by overwrite. When every byte is written
by the map (or a strict subset we can prove), allocate **uninitialized** memory with
`Vec::with_capacity(n)` + (`set_len` after fully writing) or `Vec<MaybeUninit<f64>>`.

**Where it lives**
| Site | Current path |
|------|------|
| `Vector::map_intern` (Heap/par branches) `.collect()` | `src/vector/core.rs` |
| `zip_map_internal` `.collect()` | `src/vector/core.rs` |
| `Vector::new` from an already-fully-owned data | `src/vector/core.rs` |
| Feature-engineering in `src/array/ops.rs` (large buffers) | `src/array/ops.rs` |
| Tensor op buffers in `autograd.rs` | `src/array/autograd.rs` |

**Why**
`vec![0.0; n]` performs a `memset` of `8*n` bytes, i.e. an extra write of the entire
buffer that the subsequent map loop then overwrites — **2× the memory traffic** on
the hot write path. `MaybeUninit`/`with_capacity` + `unsafe { set_len }` skips the
`memset`, halving write bandwidth for large arrays.

**Trade-off / risk**
- Must write **every** element before `set_len`, else reading init-unsafe/UB/worn
  values. We only adopt where a tight `for i in 0..n` guarantees the write.
- Writing into `MaybeUninit` requires the `ptr::write` / `.as_mut_ptr()` discipline.
- **Trade-off favors lib?** Yes when the buffer is ≥ a few KB and every slot is
  overwritten (maps, zips, unroll loops). For sparse fills, `0.0` init is safer and we keep it.

**Proof**
Standalone: time `build_zeroed` (vec![..] + overwrite) vs `build_uninit` (with_capacity
+ set_len) at 1M/16M elements; report speedup and confirm `valgrind`-style init
coverage (or `--release` semantics) with a debug mode that fills with `0xdead` first.

---

### Technique 3 — Share raw pointers across threads

**What it is**
When a snapshot is immutable and safe to share, hand **raw const pointers** (`*const f64`)
plus a shared spin-mutex wrapper to Rayon chunks instead of cloning the whole
`Arc<Vec<f64>>` per closure and re-checking bounds per element.

**Where it lives today**
| Site | Current path |
|------|------|
| `map_intern` Heap parallel branch | `src/vector/core.rs` |
| `zip_map_internal` parallel branch | `src/vector/core.rs` |
| `kahan_sum` / `welford` parallel reduce on Heap | `src/vector/core.rs` |
| `Array`-wide elementwise ops | `src/array/ops.rs` |

**Why**
Today the parallel path does `v.par_iter()` which relies on Rayon + a shared `&[f64]` for
shared references — that's already fine. Where raw pointers truly help:
- when the data is in **non-'static** a `Arc`-held `Vec` and we want to avoid the
  `Arc::clone` per element-by-element capture, and
- when chunking a big slice and getting a pointer + explicit length avoids descriptor
  recomputation.

**Trade-off / risk**
- **Raw pointers are Send+Sync even when data isn't** — `unsafe impl Send/Sync` must be
  hand-justified: the pointee lives in an `Arc`/leaks that outlives the `join`.
- **Race/ aliasing**: Tt is only safe if each pointer is **read-only** and disjoint
  ranges are written per thread.
- **no settle-favor?** Adopt **only** for immutable parallel reduce/share-read of a
  long-lived `Arc<Vec<f64>>`, gated by `n >= 256_000`. We will **not** share **mutable**
  raw pointers for table-writing until proven + partitioned.

**Proof (standalone)**
`par_reduce_arc` (current) vs `par_reduce_rawptr` at 8M/64M elements. Measure
wall-clock + throughput and **check output equality with the serial result**. Use
`--test`/`assert` to force a mismatch on errors; run under Miri to catch pointer/UB misuse.

---

### Technique 4 — Exact iterator length with `TrustedLen`-class size

**What it is**
Rust's `Iterator::map`/`zip` lie about exact length by default (returns `(0, None)` for
upper). Providing a precise `size_hint` (_exact_, `Some(n)`) lets `collect`/`Vec::reserve`
allocate **exactly** once, no re-allocation & shrink.

**Where it lives today**
| Site | Current path |
|------|-------------|
| `map_inherit` chain (`.par_iter().map(..).collect()`) | `src/vector/core.rs` |
| `linspace`, `arange` element builders | `src/vector/core.rs` |
| `Array` reshape / broadcast loops | `src/array/ops.rs` |

**Why**
`collect::<Vec<f64>>()` on a generic iterator does amortized doubling: 2×–2× 4× copies
of content if the iterator doesn’t expose exact `size_hint`. An exact sized map avoids
the grows/shifts, and also lets Rayon `par_iter` prove the iteration can be chunked
faster.

**Trade-off / risk**
- `TrustedLen` is unsafe to **claim fraudulently** — lying about length = **UB**. Only
  count a real exact-length iterator (usually from an `ExactSizeIterator` or explicit
  `size_hint` from `0..n`).
- **noDownside?** No new UB if we only `exact_size_hint` where length is structurally
  known. It is a **pure win**.

**Proof (standalone)**
`collect_no_hint` vs `collect_exact(0..n)` vs `collect_TrustedLen`. `exact_size_hint()` on
our custom iterators; measure alloc count (via `Allocator`/byte or a `Reserve` trace) and
time at 1M/16M.

---

### Technique 5 — Zero-copy conversion with `transmute`

**What it is**
Reinterpret an owned/borrowed buffer type without copying physical bytes:
- `Vec<f64>` → `Box<[f64]>` (free `f64` array, same allocation),
- `Vec<f64>` to `*mut f64` for interop (NumPy / BLAS `cdouble*`) taken:balk
- `User`‑(must) safe, `by-empty` rebinds: `[f64; N]` → `[f64; N]` layouts.

**Where it lives today**
- `Vector::into_array` (currently `to_vec()` copies then `from_flat`)
- `Array`↔ NumPy via `numpy = 0.23` (interop.rs)
- `into_iter` conversions and memory mapping (`memmap2`)
- `I/D`at raw buffer to BLAS in `faer`/`matrixmultiply`

**Why** — Avoid a full-copy round-trip when ownership is transferred anyway; the
destination sees the same memory as the source. For `Array<->NumPy` this can turn an
O(n) memcpy into zero bytes when the layout matches.

**Trade-off / risk**
- **`transmute` is the most dangerous** — wrong size/representation = instant UB.
   `f64` is well-defined; `Vec<f64>` fields are not all guaranteed. Prefer
  `Box::from_raw` + `Vec::from_raw_parts` (documented) naming layout.
- **Alignment & `NonNull`**: after `from_raw_parts`, capacity+align must match the
  original allocation exactly, or `Drop` is UB. Keep `Layout` at the creation site.
- **`no-favor?** Adopt only where a layout-identical ownership move is provable and we
  keep the original `Layout`. We will **not** transmute across different element sizes
  unless a dedicated unsafe fn documents Layout.

**Proof (standalone)** — `into_array_copy` (current) vs `into_array_transmute` (from_raw
parts) at 10M; memory bump + copy time. Also `miri` clean for the adopted paths.

---

## 3. Proof / validation harness (standalone, no rmath)

To prove each claim **before touching maturin**, we create a **self-contained benchmark
crate** (std + rayon only, no pyo3):

```
energia/ OR bench_unsafe/
  main.rs        # benchmarks each Technique: base vs unsafe, prints ns/element & speedup
  sum.rs         # T1, T2
  reduce.rs      # T3, T4
  convert.rs     # T5
  progerrs.rs    # Memory/UB checks (Miri-clean subset)
```

**Invariant:** `main` accepts `--correct` to compare every safe vs unsafe output and fail
on mismatch; docs include a `miri` run for the unsafe fns. Only a** war** confident
(≥15–20% measured) and UBU-clean technique is ported to maturin.

---

## 4. Expected numbers (to be produced by the harness, not asserted)

| Technique | Pathway | Expected | Gate to adopt |
|-----------|---------|----------|---------------|
| T1 unchecked | sum/dot/norm ≥ 4K | 5–20% | ≥5% real-ns/elem |
| T2 uninit buf | map/zip builds | 1.4–2× write | ≥1.3×|
| T3 raw share | huge reads/shar | 1.1–1.3× | ≥1.1×, Miri-clean |
| T4 exact len | map/collect | 1.1–1.5× | ≥1.1×, 0 realloc |
| T5 transmute | into/array/NumPy | 2–10×copy removal | ≥2× copy removal |

---

## 5. Rollout order

1. **Do** the harness (proof crate) — no changes to rmath source.
2. **Measure** each T, capture speedups, verify `--bench` equality + miri.
3. **Port winners** in order T2, T4, T1, T5, then T3 — a separate commit per T, each
   with its own rationale + proof attached to the log.
4. **Regression**: run `apps/`/`trashee/ml` ML suite + `verify_indexing.py` to confirm
   numeric equality and no semantics drift.
5. Document what was rejected (e.g., if T3 unsafe share is never adopted, say why).

---

## 7. Deliverables / definition of done

- [ ] `docs/UNSAFE_PERF_PLAN.md` (this file) — reviewed.
- [ ] Self-contained benchmark crate with 5 modules, base-vs-unsafe, pass/fail gates.
- [ ] Benchmark report (`bench/report.md`) with actual ns/element + speedups + Miri/San.
- [ ] One commit per adopted technique, each gated by the report.
- [ ] Final confidence: `verify_indexing.py` + `trashee/ml/*` all green, plus the new
      bench instructions.

---

**Status: Waiting for your review of scope / technique choice / `gate` targets
(≥ % above) before I create the proof crate.** No rmath source is modified.