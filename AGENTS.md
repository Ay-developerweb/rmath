# AGENTS.md — Operations Manual for AI Agents (rmath)

Read this file **before** touching anything. Every fact below was verified against this
repo on 2026-08-26. If you discover something that contradicts it, re-verify, fix this
file, and mention it in your summary.

## 1. Mental model

RMath is **not** a Python project and **not** a plain Rust project. It is one Rust crate
(`rmath`, lib name `_rmath`, `crate-type = ["cdylib"]`) compiled by **maturin** into a
CPython extension exposed as `rmath._rmath`. Hand-written `.pyi` stubs under `rmath/`
provide typing. There is no pure-Python logic in the shipped package except thin,
*dormant* shims (see §5).

```
src/*.rs  ──cargo──>  rmath/_rmath.cp313-win_amd64.pyd  <── imported by ──>  rmath/__init__.py
     ▲                                                                      │
     └───────────── .pyi stubs in rmath/** must mirror the Rust API ────────┘
```

| Path | What it is | Agent policy |
|---|---|---|
| `src/` | All Rust code. One domain per folder (+ `constants.rs`, `special.rs`, `diagnostics.rs`) | Main work area |
| `rmath/` | Stub package: `_rmath.pyd` (built artifact!), `.pyi` stubs, dormant `.py` shims | Edit `.pyi`; never edit the `.pyd` |
| `py_test/` | **Primary pytest suite** (12 files, ~421 tests) | Must stay green |
| `test/` | Legacy smaller suite (4 test files + demo scripts) | Keep green |
| `benchmarks/` | Standalone perf scripts, run individually | Update if you change perf-relevant code |
| `projects/`, `rm-tools/`, `expect_usage.py` | Downstream consumers importing `rmath` | Don't break their imports |
| `trashee/`, `scratch/`, `venv/`, `target/`, `docs/html/` | **Gitignored local-only areas** | Never track, never develop here |
| `trashee/old/` | Retired pre-v0.2 Rust modules, quarantined 2026-08-26 (verified: zero references anywhere) | Do not resurrect |
| `README.md`, `DOCS.md`, `docs/portal/*.html` | Public docs with runnable examples | Update when public API changes |

## 2. Pinned toolchain facts (do not guess versions)

Resolved versions live in `Cargo.lock` — trust it over `Cargo.toml` ranges:

| Component | Version | Notes |
|---|---|---|
| pyo3 | **0.23.5** | Bound-API era (≥0.21). Old GIL-Refs NOT enabled |
| numpy (crate) | **0.23.0** | Minor version tracks pyo3's — bump them **together** |
| faer | 0.21.9 | linalg backend (feature `rayon`) |
| rustfft | 6.4.1 | signal backend |
| rayon | 1.11.0 | parallelism |
| statrs / num-complex | 0.18.0 / 0.4.6 | stats / complex |
| maturin | `>=1.12,<2.0` (1.15.0 installed) | build backend |
| CPython | 3.13.5 in `venv/` (Windows, AMD64) | matches the committed `.pyd` name |
| NumPy (Python) | 2.x | `__array__` accepts NumPy-2 kwargs |

Environment quirks:
- `Cargo.toml [profile.release]` has `panic = "abort"` → a Rust panic in a release build
  **kills the entire Python process with no traceback**. Never let new code panic on
  user input.
- `src/lib.rs:1-2` silences lints crate-wide (`allow(unused_imports, deprecated, dead_code)`,
  `allow(unexpected_cfgs)`). Deprecated-API usage will NOT warn. Don't rely on compiler
  warnings to catch deprecated pyo3 calls.
- No `rustfmt.toml`, no clippy config, no `[lints]` section → tool defaults.
- Root `requirements.txt` is **UTF-16 encoded** and gitignored (global `*.txt` rule);
  it also disagrees with what's actually installed in `venv/`. Read it with UTF-16
  awareness; never treat it as ground truth for installed versions.

## 3. Non-negotiable rules

1. **Bound API only.** Parameters are `&Bound<'_, T>`, returns are `Bound<'py, T>` /
   `PyResult<...>`. Never introduce GIL-Refs types (`&PyAny`, `&PyList`, ...) or the
   `gil-refs` feature. The codebase is 100% Bound.
2. **Rebuild before testing.** Editing `src/*.rs` does nothing until
   `maturin develop --release` rebuilds `rmath/_rmath...pyd`. During iteration use
   `cargo check` (≈90 s cold, faster warm); full release builds take minutes (thin LTO).
3. **Stubs ship with API.** Any new/changed `#[pyclass]`/`#[pymethod]`/`#[pyfunction]`
   must be mirrored in the matching `rmath/<domain>/__init__.pyi` **in the same change**
   (see §5 for why this repo drifts easily).
4. **New code uses `into_pyobject(py)?`**, not deprecated `.into_py(py)` (30 legacy call
   sites exist, masked by the crate-wide `allow(deprecated)` — do not add more).
5. **Never panic across FFI on user input.** Return `PyResult` errors instead (§4).
6. **Don't touch**: `trashee/`, `scratch/`, `venv/`, `target/`, `*.pyd`/`*.pdb`,
   `docs/html/` (pdoc output), `.github/workflows/publish.yml` + `ci.yml` unless the task
   is explicitly about releasing.
7. **CI runs zero pytest.** The GitHub workflow only wheel-builds and runs an inline
   smoke script. Local `pytest py_test test` is the *only* real gate — run it.
8. **Windows PowerShell environment.** Activate the venv for anything Python:
   `.\venv\Scripts\Activate.ps1`.

## 4. PyO3 playbook (house patterns — follow these, don't invent)

### 4.1 Module registration recipe
One `#[pymodule] fn _rmath` in `src/lib.rs`. Every submodule follows this exact 4-line
recipe (repeated 12×): create → register → add_submodule → inject into `sys.modules`:

```rust
let vector_mod = PyModule::new(py, "vector")?;
vector::register_vector(&vector_mod)?;
m.add_submodule(&vector_mod)?;
pyo3::py_run!(py, vector_mod, "import sys; sys.modules['rmath.vector'] = vector_mod");
```

Each domain exposes a free fn `register_<domain>(&Bound<'_, PyModule>)` that sets
`__doc__` via `setattr` and calls `add_class::<T>()` / `add_function(wrap_pyfunction!(f, m)?)`.
Root level also aliases the five core classes (`Scalar`, `Vector`, `Array`, `Tensor`,
`LazyArray`). Note: `linalg` and `nn` are registered BOTH top-level and nested under
`rmath.array` — keep both alive if you touch either.

### 4.2 The `multiple-pymethods` feature is load-bearing
`pyo3` is built with `features = ["multiple-pymethods"]`, which is why `impl Array` has
separate `#[pymethods]` blocks across 6 files (`array/core.rs`, `ops.rs`, `io.rs`,
`interop.rs`, `ml.rs`, `linalg.rs`) and Vector has 4. Removing the feature breaks the
build. When adding methods, put them in the topically correct existing block/file.

### 4.3 Accepting input: the duck-typing chain
The dominant idiom is *not* `FromPyObject`. Take `&Bound<'_, PyAny>` and try extractions
in order, ending in `PyTypeError`:

```rust
fn extract_to_vector(v: &Bound<'_, PyAny>) -> PyResult<Vector> {   // canonical helper, stats/mod.rs
    if let Ok(vec) = v.extract::<PyRef<Vector>>()      { return Ok(vec.data_clone()); }
    if let Ok(vec) = v.extract::<PyRef<Vector32>>()    { /* ... */ }
    if let Ok(seq) = v.extract::<Vec<f64>>()           { return Ok(Vector::from_vec(seq)); }
    Err(pyo3::exceptions::PyTypeError::new_err(
        "Expected Vector, Vector32, Array, or Sequence[float]"))
}
```

Root `sum/mean/min/max` (`lib.rs:119-160`) show the variant where an existing instance is
extracted first, else a temp object is constructed via `Vector::py_new`.
Signature decorators in use: `#[pyo3(signature = (...))]` for defaults/NumPy-2 kwargs
(52 sites), `#[pyfunction(name = "...")]` for overload-style renames (e.g. `randn`,
`arange`), `#[pyo3(name = "...")]` for Vector32 parity methods, `#[staticmethod]` (61),
`#[getter]` (19). `Vector` = f64 storage, `Vector32`/f32 variants mirror its API 1:1 —
when you add a Vector method, check whether Vector32 needs the parity twin (there are
dedicated parity tests).

### 4.4 Errors: exceptions, not panics
Uniform pattern, no custom error types, no anyhow (despite the feature being enabled):

```rust
return Err(pyo3::exceptions::PyValueError::new_err(format!("matrix must be square")));
```

Policy (documented in `scalar/mod.rs`): **operators** keep IEEE-754 semantics
(NaN/inf propagate silently); **named methods raise** `ValueError` on domain errors;
duck-type failures raise `TypeError`; shape/index problems raise `IndexError`;
empty-population stats raise `ZeroDivisionError`. Panics exist ONLY for internal
invariants (`data()` on non-contiguous storage, allocation above `SAFE_ALLOC_LIMIT`)
— and remember §2: release builds have `panic="abort"`, so those abort the process.

### 4.5 GIL discipline: clone-then-release
~110 hot paths use `py.allow_threads(...)`. Because `PyRef<'_, T>` borrows Python heap
it is `!Send` — **clone the payload out first**, then compute on owned data:

```rust
let data = vec_ref.data_clone();            // Vec<f64>, Send
py.allow_threads(move || parallel_reduce(&data))
```

Do NOT wrap calls that need Python objects inside (matmul against another `&Bound`
stays on-GIL — see `diagnostics.rs:49` for the deliberate counter-example).
`Python::with_gil` is rare and only for re-entry (formatting, solver callbacks).

### 4.6 NumPy bridge realities
The `numpy` crate appears in exactly 3 files (`array/interop.rs`, `vector/core.rs`,
`vector/vector32.rs`). Facts agents must know before claiming "zero-copy":
- **Inbound always copies**: `from_numpy` reads `dtype` via *Python introspection*
  (`arr.getattr("dtype").getattr("str")` — checks `"float32"`/`"<f4"` strings), forces
  `np.ascontiguousarray`, extracts via `PyReadonlyArrayDyn<f64|f32>` + `to_vec()`.
- **Outbound copies by default**: `to_numpy` = `to_vec_f64()` → `to_pyarray` → reshape.
- `to_numpy_zc` is the opt-in zero-copy path: it **consumes** the Array
  (`Arc::try_unwrap`; falls back to copy if shared). Documented side effect: source
  becomes empty.
- `__array__(dtype=None, copy=None)` supports NumPy 2.x kwargs; `__dlpack__` delegates
  through numpy; the PyTorch bridge deliberately avoids the numpy crate ("sidesteps
  version mismatches", `interop.rs:226`) — preserve that property in new bridge code.

### 4.7 Adding a submodule function (checklist)
1. Implement `#[pyfunction]` in the domain module (follow §4.3/§4.4 patterns).
2. Register it in that domain's `register_*` fn (`wrap_pyfunction!`).
3. Add to the domain's `__init__.pyi` **and** its `__all__`.
4. Add tests in `py_test/test_rmath_<domain>.py`.
5. If publicly notable: README example + `docs/portal/<domain>.html` example.

## 5. What breaks development (symptom → cause → fix)

| Symptom | Cause | Fix / prevention |
|---|---|---|
| Test results don't change after editing Rust | Stale `.pyd` — tests import the built extension, not your source | `maturin develop --release` first; confirm `rmath\_rmath.cp313-win_amd64.pyd` timestamp changed |
| `import rmath` fails outside repo root, or resolves elsewhere | Imports work via editable-install `.pth` files in `venv\Lib\site-packages` pointing at this dir | Always run Python from the activated `venv\`; verify with `python -c "import rmath._rmath as m; print(m.__file__)"` |
| IDE/type-checker flags methods that clearly work at runtime | Three layers can disagree: Rust runtime injection (wins), dormant `.py` shims in `rmath/*/`, hand-written `.pyi` | Runtime truth = the `.pyd`. Fix the `.pyi`; ignore the `.py` shims (they're shadowed by the `sys.modules` injection in `lib.rs`) |
| New Rust method exists but Python says `AttributeError` | Forgot registration: not added in a `#[pymethods]` block, or not `wrap_pyfunction!`'d, or wrong `register_*` list | Check the domain's `register_<domain>` fn in its `mod.rs` |
| Whole Python process dies instantly (no traceback) | Panic crossed FFI in a release build (`panic="abort"`, §2) | Convert invariant panics to `PyResult` errors for anything reachable from user input |
| Deprecated-API warnings… or worse, silent deprecation | Crate-wide `#![allow(deprecated)]` hides everything | Grep manually: `rg "\.into_py\("` — new code must use `into_pyobject` |
| Windows-only parse weirdness reading `requirements.txt` | File is UTF-16 with BOM | Decode as UTF-16; better: don't depend on it (§2) |
| "I fixed the stub but autocomplete still wrong" | Editor language-server cache | Restart LSP; also remember stubs live per-domain, root `__init__.pyi` only re-exports |

## 6. API-drift forensics: "the library changed" vs "we called it wrong"

When a compile error points into pyo3/numpy/faer symbols, run this procedure IN ORDER
before proposing fixes:

**Rust side**
1. **Identify the locked version**: `cargo tree -p pyo3` or read `Cargo.lock`. Never
   reason about "pyo3 latest" — only about the exact resolved version.
2. **Classify by error location**:
   - Error text/file inside `~\.cargo\registry\src\...\pyo3-0.23.5\...` → dependency-
     internal problem: wrong feature flags, toolchain mismatch, or two crates wanting
     incompatible versions. Fix features/Cargo.toml, do NOT edit our call sites blindly.
   - Error in `src\*.rs` referencing a dependency symbol → usage problem OR version
     drift. Continue to step 3.
3. **Check docs.rs at the EXACT locked version** (e.g. `docs.rs/pyo3/0.23.5/pyo3/`),
   search the symbol:
   - Symbol exists, different signature → our call site is wrong. Adapt our code.
   - Symbol absent entirely → either it landed in a newer version (drift) or it needs a
     cargo feature (check `Cargo.toml` — e.g. `multiple-pymethods`, `extension-module`).
4. **If drift confirmed**: read the crate's CHANGELOG between locked → target version.
   Then upgrade with this protocol: bump **pyo3 and numpy crates together** (their
   minors are coupled), one crate family per change, `cargo check` → full §8 loop after
   each bump. Record the migration gotcha in this file (§11).
5. **Known cross-version tripwires for this stack**: pyo3 ≥0.21 = Bound API default
   (GIL-Refs behind feature); 0.23 introduced `IntoPyObject` replacing `IntoPy`;
   `numpy` crate minor MUST match pyo3's minor; faer 0.x majors rewrite APIs freely.

**Python side**
1. Ground truth is the built extension: `python -c "import rmath._rmath as m; print([x for x in dir(m)])"`
   (or per-submodule). Compare against `inspect.signature(fn)` for signatures.
2. Version questions: `python -c "from importlib.metadata import version; print(version('numpy'))"`
   — do NOT trust `requirements.txt` (UTF-16, drifted, gitignored).
3. `.pyi` mismatch ≠ runtime breakage. Stubs are documentation; the `.pyd` is reality.

## 7. Verification checklist (Definition of Done)

Run in this order from repo root; all must pass before claiming success:

```powershell
.\venv\Scripts\Activate.ps1          # or prefix commands with .\venv\Scripts\
cargo check                          # fast gate during iteration
cargo clippy --all-targets           # defaults; treat NEW warnings as failures
cargo test                           # pure-Rust unit tests, if any exist in touched code
maturin develop --release            # REQUIRED after any src/*.rs change
pytest py_test test                  # ~421 tests; THE authoritative suite (CI doesn't run it)
```

Additional gates depending on what you touched:
- Public API changed → update matching `.pyi` + README/portal examples (24 Python
  blocks in README, 30 in `docs/portal/*.html` — none auto-validated, so actually run
  any example you write).
- Perf-relevant kernel changed → run the relevant `benchmarks/benchmark_*.py` and
  compare directionally; suspicious regressions get flagged in your summary, not hidden.
- New public function → smoke it in a fresh interpreter:
  `python -c "import rmath; print(rmath.<thing>())"` style.

## 8. Recipes for common tasks

**Add a Vector method** (f64):
1. Add `#[pymethods]` impl to `src/vector/core.rs` (correct existing block; 4 exist).
2. Follow error/GIL policies (§4.4/§4.5); reductions >8192 elements go through rayon.
3. Mirror in `src/vector/vector32.rs` (`#[pyo3(name = ...)]` parity) unless f64-specific.
4. Stub in `rmath/vector/__init__.pyi` incl. `__all__`.
5. Tests in `py_test/test_rmath_vector.py` (+ `test_vector32.py` if parity).
6. Rebuild + full pytest (§7).

**Add an Array method**: same, but place in the topically right file among
`array/{core,ops,io,interop,linalg,ml}.rs` (each holds its own `#[pymethods]` block —
this requires the `multiple-pymethods` feature, §4.2). Stub in `rmath/array/__init__.pyi`,
tests in `py_test/test_rmath_array.py` (cover f64 AND f32 storage variants — Array has
dual dtype storage tagged by the `dtype` attribute).

**Add a stats function**: implement in `src/stats/*`, register in
`register_stats` (`stats/mod.rs`), accept vectors via `extract_to_vector`-style chains,
mirror any alias (precedent: `t_test = t_test_independent` alias exists both in Rust
registration AND the stub), stub in `rmath/stats/__init__.pyi`, test in
`py_test/test_rmath_stats.py`.

## 9. Known drift ledger (documented, NOT yet fixed — fix as separate tasks)

Verified 2026-08-26. Each item is safe to fix independently; update this list when fixed.

1. ~~**Stub gaps vs runtime** (`rmath/vector/__init__.pyi`)~~ **FIXED 2026-08-26**:
   `from_numpy`, `sort`, `argsort`, `unique`, `topk` added to stub + `__all__`;
   also added new `Vector.map`/`zip_map` and Vector32 parity twins (implemented in
   Rust same day, tested via test_rmath_vector.py).
2. **`Array.to_numpy_zc`** (array/interop.rs:43) absent from all stubs.
3. **Root `rmath/__init__.pyi.__all__`** omits exported `profile`, `memory_usage`,
   `benchmark`, `is_grad_enabled`, `set_grad_enabled`, `no_grad` (present in
   `__init__.py` and runtime).
4. **Legacy `.into_py()`** remains at ~30 call sites (mostly `vector32.rs`), invisible
   due to crate-wide `allow(deprecated)`.
5. **Double registration**: `linalg` + `nn` submodules registered both top-level
   (`lib.rs:51-61`) and under `rmath.array` (`array/mod.rs:55-62`). Intentional-looking
   but fragile — keep in sync.
6. **Stale install metadata**: `venv\Lib\site-packages` retains `rmath-0.1.0.dist-info`
   alongside current `rmath_py-0.2.0.dist-info`.
7. **`ci.yml` and `publish.yml`** both trigger on tag pushes and can race on PyPI
   (mitigated only by `--skip-existing`).
8. **No GC support** (`__traverse__`/`__clear__`) on Arc-shared pyclasses.
9. ~~**`src/old/` quarantined**~~ DONE 2026-08-26 → moved to gitignored `trashee/old/`
   after verifying zero references; `cargo check` green post-move.
10. **Aspirational test specs outsize the API**: `py_test/test_rmath_scalar.py` (187)
    and `test_rmath_stats.py` (~187) were written against module-level functional
    APIs that were never implemented (scalar has only 4 free functions + classes +
    constants registered; README's "80+ functions" claim is unmet). Building these
    is the largest open work item — the test files ARE the spec.
11. **Panic-on-user-input sites** (fixed the crash class, more remain):
     - FIXED: mixed f32/f64 `broadcast_op` + `matmul_array` aborted the process
       (`data()` panic on f32 storage × release `panic="abort"`); both now promote.
     - FIXED: `stats::descriptive::median` panicked on NaN input and returned NaN for
       empty; now raises per spec (ValueError), matching TestMedian.
     - FIXED: `matmul_array` dimension mismatch converted from `panic!()` to
       `PyResult::Err(ValueError)` — no longer kills the process.
     - OPEN: sweep `partial_cmp().unwrap()` sites beyond descriptive.rs.
12. **`Array.shape` stub drift**: `.pyi` declares `Tuple[int, ...]`; runtime returns a
    `list`. Harmless but should be aligned when touching array stubs next.

## 10. Workflow etiquette

- Don't commit unless explicitly asked. Don't amend, force-push, or touch git config.
- Don't widen scope: fixing item N in the drift ledger doesn't authorize refactoring
  neighbors.
- Comments: match existing style; explain *why* for numerics/GIL decisions.
- When a task reveals a new failure mode or house rule → add it to this file (§11).

## 11. Self-maintenance

This file is living documentation. Whenever you:
- fight a build/test failure whose cause isn't documented here,
- upgrade a pinned dependency,
- fix (or discover) a drift-ledger item,

append/update the relevant section in the SAME change set, increment nothing else, and
note the edit in your final summary. An agent that fixes the same trap twice failed.
