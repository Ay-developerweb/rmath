# rmath bool type contract (target: 1.0)

Status: **spec for the bool-dtype unification**, to be implemented before the 1.0 tag
(currently 0.2.0). During 0.x, `ArrayBool` exists as a separate class; at 1.0 it is
**removed** (no alias kept). References are to the Python Array API standard **2025.12**,
verified against the spec text (not memory).

## 1. What comparisons return

- `x > s`, `x < s`, `x >= s`, `x <= s`, `x == s`, `x != s` and all reflected
  forms (`s > x`, …) return an **`Array` with `dtype == "bool"`** — the same type as
  `x`, never a separate mask class. Works against scalars, `Array`, `Tensor`, `Vector`.
- Storage: **bit-packed, 1 bit/element** (8x smaller than numpy's 1-byte bool, 64x smaller than f64),
  internal only. Bit-packing is invisible in the contract: users see `dtype == "bool"`.
- `Tensor` operators (`t > 0.5`) return the same `Array[bool]`, so masks can flow
  through the autograd graph (masking, `where`, boolean indexing).
- Note: spec defines `<,<=,>,>=` only for real-valued arrays; we also define them for
  bool operands (superset, matches numpy). `==`/`!=` are spec-defined for any dtype.

## 2. Operations on bool arrays

**Defined:**

| op | behavior |
|---|---|
| `& \| ^ ~` (and in-place) | element-wise logical, returns `Array[bool]`. Spec: bitwise ops "should be defined for integer and boolean" dtypes. |
| `m[key]` (mask indexing) | boolean gather on any `Array`; `m[key] = value` scatter |
| `where(m, x, other)` | keeps `x` where `m` is True, else `other` (scalar or array) |
| `m.sum()` | **integer count of `True`** (Python `int`), numpy `count_nonzero` semantics. Not required by spec (`sum` "should have a numeric data type" and bool is the Boolean, not Numeric, category) — defined anyway. |
| `m.astype("float64"/"float32")` | see §3 |
| `m.tolist()` | list of Python `bool` |
| `m == other`, `m != other` | element-wise → `Array[bool]` (not Python `bool`; use `.all()` then truth-test) |
| `bool(m)` | `True`/`False` only for 0-d; **`ValueError` for size > 1** (ambiguous truth) |
| `repr(m)` | includes `dtype=bool`; 0-d prints `True`/`False` |

**Raises:**

- Arithmetic on bool arrays — `+ - * / // % **` and unary `+/-` → **`TypeError`**.
  Allowed by spec: arithmetic operators "should be defined for arrays having
  real-valued data types"; bool is not real-valued. (numpy coerces to int; we do not,
  pre-1.0 is the window to diverge. Use `m.astype("float64")` first.)
- Reductions other than `sum` (`mean`, `std`, …) on bool → `TypeError` unless the
  spec explicitly permits them; revisit per-function during the conformance pass.

## 3. astype between bool and float

- `bool → float64/float32`: `True → 1.0`, `False → 0.0`, bit-words expanded directly
  (no intermediate `Vec<bool>`).
- `float64/float32 → bool`: `0.0 → False`, everything else (incl. NaN) → `True`
  (C/numpy convention: NaN is truthy).
- `bool → bool`: copy/reshape only.
- `astype("bool")` from any numeric dtype follows the float→bool rule above.

## 4. Export semantics (all copy)

`to_numpy()`, `__array__` (so `np.asarray(m)`), and `__dlpack__` (so
`np.from_dlpack(m)` / `torch.from_dlpack(m)`) all **unpack to 1 byte per element and
copy**. numpy and torch have no packed-bool representation; zero-copy export of packed
bits is impossible. Documented as a copy in every case — the 8x memory win lives on the
rmath side only. Exporting to a numeric dtype (`astype`) also copies.

## 5. tolist, equality, repr

- `tolist()` → `[True, False, …]` (nested per shape), Python `bool` elements.
- `==` between two bool arrays is **element-wise** → `Array[bool]`; identity checks use
  `is`. `repr` round-trips conceptually (`Array([True, False], dtype=bool)`-style).
- `.all()` / `.any()` return Python `bool`.

## 6. Tensors

- Comparisons on `Tensor` produce `Array[bool]` that is **non-differentiable**: masks
  never carry `requires_grad`, never enter backward as floating values.
- Functions consuming masks (`where`, masked fill) treat the mask as data; gradients
  flow only through `x`/`other`, not the mask.
- A bool `Tensor` (post-unification) has no `grad`; `.grad` stays `None`.

## 7. Migration (0.x → 1.0)

1. Implement bool as an internal `ArrayStorage` variant; `Array.dtype == "bool"`.
2. Switch comparison operators/returns from `ArrayBool` to `Array[bool]`.
3. Move `ArrayBool` methods (`sum`, indexing, `where`, `tolist`, `astype`, exports)
   onto `Array`'s bool paths.
4. **Delete the public `ArrayBool` class** — no compatibility alias after 1.0.
5. Tests: `py_test/test_array_bool.py` retargets to `Array[bool]`; gates must pass
   at every step.

## 8. Spec facts verified (2025.12)

- Required dtypes: `bool`, `int8/16/32/64`, `uint8/16/32/64`, `float32/64`,
  **`complex64/128`** — integer and complex dtypes are mandatory for full
  conformance; rmath today has only float32/float64 (+bool), so conformance needs a
  documented subset + xfail file until those land.
- `sum(x)`: "**should** have a numeric data type" — bool `sum` not required.
- Arithmetic: "**should** be defined for arrays having real-valued data types" —
  bool arithmetic may raise.
- Ordered comparisons (`< <= > >=`): "only defined for real-valued"; `== !=` should
  work for any dtype. Bitwise: "should be defined for integer and boolean".
