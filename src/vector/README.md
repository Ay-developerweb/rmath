# `src/vector/` — Vector subsystem layout

Refactored out of the former monolithic `core.rs` (4,688 → 1,260 lines).
Every method relocation is a **pure move** — no logic changes — verified by
`cargo check` per slice plus the full Python gate suite after the batch.

```
vector/
├── mod.rs                 Module wiring + Python registration (register_vector)
│                          Public re-exports: Vector, VectorIter, Vector32, VectorInt.
│
├── core/                  The f64 Vector type itself
│   ├── mod.rs             Engine internals: helper fns (float_list_from,
│   │                      f64_to_sortable_u64, fast_min/max_slice), parallelism
│   │                      thresholds (INLINE_MAX, PAR_THRESHOLD,
│   │                      ELEM_PAR_THRESHOLD), storage-access impl block.
│   ├── vector.rs          `struct Vector` + `VectorIter`/`IterSource` +
│   │                      construction methods (#[new], zeros, ones, arange…).
│   └── storage.rs         `enum VectorStorage` — Inline / Heap / VirtualRange /
│                          Projected three-tier memory model.
│
├── numeric/               Math that produces values
│   ├── arithmetic.rs      Operators (__add__…), in-place mutation, scalar/vector
│   │                      wrappers (add, sub, mul, div…).
│   ├── reductions.rs      Internal no-GIL reductions (sum, mean, median, norm…),
│   │                      GIL-releasing wrappers, cumulative ops (cumsum…).
│   └── math.rs            Elementwise math (sin, cos, exp, log, sigmoid…) —
│   │                      simd_trig batch dispatch.
│
├── predicates/            Booleans in, booleans out
│   ├── predicates.rs      isnan/isfinite/isinf/is_integer/is_prime, any/all,
│   │                      mask producers (gt_mask/lt_mask/eq_mask).
│   └── filter.rs          Mask kernels (fast_filter_{f64,bool}_mask) + consumers:
│                          filter_by_mask, filter_by_masks, filter_where,
│                          multi_filter_where, filter_gt/lt, where_.
│
├── indexing/              Positional access
│   ├── index.rs           Sequence protocol (__getitem__/__setitem__…).
│   └── slice.rs           Shaping/slicing (head, tail, slice ranges…).
│
├── conversion/            Crossing the FFI boundary
│   ├── python.rs          repr/str, equality, list conversion, callback ops.
│   └── numpy.rs           to_numpy, __array__, astype, from_numpy.
│
├── sorting/
│   └── sorting.rs         sort, argsort, unique, topk.
│
├── ops.rs                 Module-level Python functions (constructors, reducers,
│                          math wrappers) registered by mod.rs — the `rv.sin(v)`
│                          free-function surface.
├── vector32.rs            f32 Vector (own storage, SIMD-tuned) — standalone.
├── vector_int.rs          i64 VectorInt — standalone.
├── kernels.rs             Shared elementwise kernels (also used by array/).
├── simd_trig.rs           SIMD trig/exp/log batch kernels.
└── complex.rs             ComplexVector.
```

## Conventions

- Method impls may live in any file of the crate; each target file declares its
  own `#[pymethods] impl Vector { … }` block(s) (`multiple-pymethods` enabled).
- Cross-module references go through `crate::vector::…`; `core::Vector` keeps
  working via re-export (`crate::vector::core::Vector` used by geometry/calculus).
- Shared constants/helpers in `core/mod.rs` are `pub(crate)`.
