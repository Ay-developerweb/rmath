# `src/vector/` — Vector subsystem layout

Refactored out of the former monolithic `core.rs` (4,688 → 1,260 lines),
`vector32.rs` (1,883 → 485) and `vector_int.rs` (1,429 → 304).
Every method relocation is a **pure move** — no logic changes — verified by
`cargo check` per slice plus the full Python gate suite after the batch.

**Organizing principle: domains, never dtypes.** There is no `f32/`, `f64/`,
`i64/` or `bool/` anywhere. Types appear only as `impl` targets *inside*
domain modules and as struct definitions in `core/`. Adding `Vector[bool]`
later = one new file in `core/` + methods contributed to the *existing*
domains (`predicates/` already exists for it).

```
vector/
├── mod.rs                 Module wiring + Python registration (register_vector)
│                          Public re-exports: Vector, VectorIter, Vector32,
│                          VectorInt, VectorIntIter.
│
├── core/                  Type identity — one file per type, never per domain
│   ├── mod.rs             Engine internals for f64 (helper fns float_list_from,
│   │                      f64_to_sortable_u64, fast_min/max_slice, thresholds
│   │                      INLINE_MAX/PAR_THRESHOLD/ELEM_PAR_THRESHOLD) +
│   │                      re-exports of all three types.
│   ├── vector.rs          f64: `struct Vector` + `VectorIter`/`IterSource` +
│   │                      engine impl + construction (#[new], zeros, arange…).
│   ├── vector32.rs        f32: `struct Vector32` + `VectorStorage32` + engine
│   │                      + construction (8-lane AVX2 tuned, inline 64).
│   ├── vector_int.rs      i64: `struct VectorInt` + `VectorStorageInt` +
│   │                      `VectorIntIter` + engine + construction.
│   └── storage.rs         f64 `enum VectorStorage` — Inline / Heap /
│                          VirtualRange / Projected.
│
├── numeric/               Math that produces values — impl Vector/Vector32/VectorInt
│   ├── arithmetic.rs      Operators (__add__…), in-place mutation, scalar/vector
│   │                      wrappers, bitwise dunders (i64), copy/clone.
│   ├── reductions.rs      sum/mean/median/norm/dot (f64+f32+i64), cumulative
│   │                      ops (cumsum/cumprod/cumulative_*), softmax/standardize.
│   └── math.rs            Elementwise math (sin, cos, exp, log, sigmoid…) for
│                          all three types; i64 promotes to f64.
│
├── predicates/            Booleans in, booleans out — all three types
│   ├── predicates.rs      isnan/isfinite/isinf/is_integer/is_prime, any/all,
│   │                      mask producers (gt_mask/lt_mask/eq_mask), i64
│   │                      is_zero/is_positive/is_negative.
│   └── filter.rs          Mask kernels (fast_filter_{f64,bool}_mask) + consumers:
│                          filter_by_mask(s), filter_where, multi_filter_where,
│                          filter_gt/lt, where_.
│
├── indexing/              Positional access — all three types
│   ├── index.rs           Sequence protocol (__len__, __repr__/__str__,
│   │                      __getitem__/__setitem__/__contains__…).
│   └── slice.rs           Shaping/slicing (head, tail, chunks, append/extend…).
│
├── conversion/            Crossing the FFI boundary — all three types
│   ├── python.rs          list conversion (to_list/tolist, to_f64/to_f32…),
│   │                      callback ops (map/zip_map), lazy/copy_to_vec.
│   └── numpy.rs           to_numpy, __array__, astype, from_numpy/from_buffer.
│
├── sorting/
│   └── sorting.rs         sort, argsort, reverse, unique, topk.
│
├── ops.rs                 Module-level Python functions (constructors, reducers,
│                          math wrappers) registered by mod.rs — the `rv.sin(v)`
│                          free-function surface.
├── kernels.rs             Shared elementwise kernels (also used by array/).
├── simd_trig.rs           SIMD trig/exp/log batch kernels.
└── complex.rs             ComplexVector.
```

## Conventions

- Method impls may live in any file of the crate; each target file declares its
  own `#[pymethods] impl Vector/Vector32/VectorInt { … }` block(s)
  (`multiple-pymethods` enabled).
- Cross-module references go through `crate::vector::…`; `core::Vector`,
  `core::Vector32`, `core::VectorInt` keep working via re-export
  (`crate::vector::core::Vector` used by geometry/calculus).
- Shared constants/helpers in `core/*` are `pub(crate)`; per-type thresholds
  (e.g. `INLINE_MAX_F32`, `PAR_THRESHOLD_I64`) are imported from their type's
  core file.
