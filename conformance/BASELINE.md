# rmath.array conformance baseline — array-api-tests (spec 2025.12)

**Date:** 2026-10-12 · **rmath:** 0.2.0, HEAD `3c0afba` (installed module == HEAD, no rebuild) ·
**Suite:** array-api-tests `6c0b59f` (depth-1 clone) + spec submodule `5f847a385` ·
**Env:** Python 3.13 venv, pytest 9.0.2, hypothesis 6.169.0, numpy 2.5.2, `ARRAY_API_TESTS_VERSION` unset → **2025.12**

## Headline

| | |
|---|---|
| collected | **1354** (meta_tests excluded — they test the suite itself) |
| **failed** | **1265** |
| passed | **26** (18 genuine / 7 shim-credited / 1 vacuous — see below) |
| skipped | 63 |
| runtime | 5m02s |

Raw data: `baseline.json` (pytest-json-report, 3 MB, **not committed**: regenerate it with the command below; it is gitignored) · xfail list: `xfails.txt` (1265 entries, verified: rerunning
`test_constants.py + test_creation_functions.py` with `--xfails-file` → **21 xfailed, 0 failed**) ·
analysis: `analyze_baseline.py`, `drilldown.py`.

## Reproduce

```powershell
# from the array-api-tests clone root (conftest.py/pytest.ini there)
$env:ARRAY_API_TESTS_MODULE = 'exec(''exec(open(r"C:\...\rmath_rp\conformance\shim.py", encoding="utf-8").read(), globals())'')'
& "C:\...\rmath_rp\venv\Scripts\python.exe" -m pytest -q --tb=no --ignore=meta_tests `
    --json-report --json-report-file="C:\...\rmath_rp\conformance\baseline.json" `
    --xfails-file="C:\...\rmath_rp\conformance\xfails.txt"
```

## Harness (shim) inventory

rmath.array cannot even be imported by the suite as-is (the suite hard-crashes at import).
`shim.py` injects **only** the structurally-required attributes via the suite's documented
`ARRAY_API_TESTS_MODULE="exec('...')"` hook. rmath itself is untouched.

| injected | class | why |
|---|---|---|
| `bool`, `float32`, `float64` = `"…"` strings | faithful | rmath's real dtypes; values = rmath's own `.dtype` strings |
| `int32`, `complex64`, `complex128` | **forced** | suite crashes at import without `default_int=xp.int32` and non-empty complex dtypes (its `max()` on empty) |
| `__array_namespace_info__().devices() -> []` | **forced** | suite's `hypothesis_helpers` calls `.devices()` at module import; `[]` (CPU-only, and avoids its `xp.empty` probe — rmath has no `empty`). All other info methods intentionally absent |
| `finfo`/`iinfo` (numpy-delegated, IEEE-true values) | faithful values | `test_operators…` computes `EPS32 = xp.finfo(xp.float32).eps` at module level. rmath does not implement finfo/iinfo |

Shim-caused artifacts are labeled **Z** below and are *not* rmath defects.
`meta_tests/` excluded (3 collection errors — they require uint dtypes rmath lacks by design).

## Failure families (1265)

| n | family | meaning |
|---:|---|---|
| 621 | A. direct `xp.asarray` → AttributeError | namespace function absent (5 of these are `xp.sum/mean/prod/std/var` in `test_empty_arrays`) |
| 251 | B. hypothesis strategy blocked | `check_xp_attributes`: missing `asarray, all, isnan, isfinite, reshape` — tests never start |
| 200 | E. has_names failures | ≈145 genuine absent names + **41 `ones()` fixture failures** + 14 fft-absent |
| 145 | F. signatures: function absent | `"<name> not found in array module"` |
| 14 | C. direct call of stubbed spec fn | `empty`×3, `broadcast_shapes`×3, `result_type`×3, `eye`×2, `full`, `can_cast`, `isdtype` |
| 11 | I. other | dlpack/inspection oddities + 5 ×A-semantics (`xp.sum/mean/…` absent) + `test_devices` (shim) |
| 9 | D. **signature mismatch on functions rmath HAS** | see below — real signal |
| 9 | Z. shim artifacts | `finfo/iinfo.dtype` is a string; `_Info` lacks `capabilities/default_device/default_dtypes/dtypes` |
| 5 | H. constants absent | `e`, `pi`, `inf`, `nan`, `newaxis` |

**Family D detail (the real-behavior signal):**

- `ones`/`zeros`: `missing required positional argument: 'cols'` — rmath is `ones(rows, cols)`, spec is `ones(shape, *, dtype)`; signature tests: *"Expected argument 'rows' to be named 'shape'"*; also *`ones() got an unexpected keyword argument 'dtype'`* (33 suite-side **skips** from this too).
- `arange`: `got an unexpected keyword argument 'dtype'` / *"Argument 'dtype' missing from signature"*.
- `linalg.cholesky`: *"Argument 'upper' missing from signature"* (spec requires `upper=`).
- 4 × `KeyError: 'self'` — suite cannot introspect PyO3 bound methods (`__index__/__int__/__lshift__/__rshift__`).

## What passed (26)

- **18 genuine:** 11 × has_names existence (`arange/ones/zeros` + 8 linalg names) + 7 × linalg signatures
  (`det, eigh, inv, qr, slogdet, solve, svd` are spec-shaped as-is).
- **7 shim-credited:** `finfo`, `iinfo`, `__array_namespace_info__`, `devices` (has_names + signature checks).
- **1 vacuous:** `TestInspection::test_default_dtypes` loops over `devices() == []`.

## Skips (63)

28 fft extension absent · 33 `xp.ones((5,), dtype=…)` evaluation exceptions (suite converts to skip) · 5 flaky.

## Per-file matrix (P/F/S)

```
14/200/  0  test_has_names              0/ 13/  0  test_array_object
11/157/ 44  test_signatures             0/  5/  0  test_constants
 0/617/  0  test_special_cases          0/ 16/  0  test_creation_functions
 0/155/  5  test_operators+elementwise  0/ 22/  0  test_data_type_functions
 0/ 30/  0  test_linalg                 0/  3/  0  test_dlpack
 0/ 13/  0  test_manipulation           0/  9/  0  test_statistical
 0/  8/  0  test_searching              0/  6/  0  test_set
 0/  4/  0  test_utility                0/  2/  0  test_indexing / test_sorting
 1/  3/  0  test_inspection             0/  0/ 14  test_fft (all skipped)
```

## Findings

1. **rmath.array is a class factory, not an Array API namespace.** 26 non-dunder attrs: classes
   (`Array/ArrayBool/Tensor/LazyArray/MmapArray`), creation helpers (`arange/ones/zeros/rand*`),
   `linalg`, `nn`, grad toggles. No module-level `asarray/array/astype/equal/add/sum/reshape/…`.
   ≈96 % of failures (A+B+E+F) reduce to this single fact.
2. **Creation functions have 2-D matrix signatures** (`rows, cols`), not spec `(shape, *, dtype)`.
   Even the three present creation functions fail.
3. **linalg: 8/23 names present** (cholesky, det, eigh, inv, qr, slogdet, solve, svd);
   7 of 8 already spec-conformant; cholesky lacks `upper=`. **Behavior untested** — all 30
   `test_linalg` behavior tests blocked by fixtures needing `eye`/`asarray`.
4. **Missing entirely:** all14 dtype constants · int8–64/uint8–64/complex64/128 dtypes ·
   module constants (`e/pi/inf/nan/newaxis`) · `fft` extension · `finfo/iinfo` (shimmed here) ·
   `__array_namespace_info__` (shimmed: `devices()` only).
5. **Method-level behavior (incl. ArrayBool) is unreachable through this suite.** The suite tests
   namespace functions and array *methods*; rmath's real surface (Array dunders/methods, ArrayBool
   bit-packing) is only touched where fixtures can build arrays — which requires `asarray` first.
   The suite's array-method signature tests also fail structurally (`KeyError: 'self'` — PyO3
   bound-method introspection), so even a facade would need that handled.
6. **Behavioral verdict therefore: NOT YET MEASURABLE.** This baseline measures *namespace shape*,
   not numeric behavior. 617 `test_special_cases` failures are all pre-behavior (asarray).

## Implications for the campaign (decision input, not a decision)

- Conformance requires an **`xp` facade layer** (asarray + module functions + dtype constants +
  info) over the class-per-dtype design — a *new workstream*, distinct from the type-contract spec
  rewrite (which governs the classes themselves). The suite's README shows the expected pattern
  (`quantity_namespace(numpy)`-style adapter via the `exec` hook).
- Facade sizing is now known: ~100 spec functions absent, 12 required signature fixes
  (`ones/zeros/arange` + `cholesky(upper)` + …), 14 dtype constants, info object.
- The `xfails.txt` mechanism turns this baseline into a **regression gate** for the facade work:
  anything not in the file that fails = new breakage; entries that xpass = progress.
- Researcher's order unchanged: spec rewrite (class-per-dtype) → lu()/`inv` profile → docs →
  AVX2 predicate kernels. Facade timing is a separate call.
