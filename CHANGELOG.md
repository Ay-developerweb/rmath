# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Behaviour changes
- `nonzero()` on `Array`, `ArrayBool` and `Tensor` returns a `VectorInt`, as `Vector.nonzero()` does, not a list. Indexing, `len` and iteration work as before. Where you need a list (to compare with `==`, concatenate, append in place or write JSON), use `.nonzero().to_list()`.

### Fixed
- `lazy().sum()` no longer panics on a transposed view or a float32 array, and `lazy().load_rows()` works on float32

### Performance
- Lazy pipelines run the same SIMD kernels as the eager methods, a block at a time, instead of one element at a time
- `norm()` on `Array` and `Vector` adds the squares with SIMD
- `lazy().pow()` takes the same shortcuts as eager `pow` for 2, 3, 0.5 and -1


## [0.2.5] - 2027-01-04

### Behaviour changes
Check these when upgrading from 0.2.4.
- `bool(a)` on an `Array` raises `ValueError` unless it has exactly one element, which gives that element's truth, as for masks. Before, it was true whenever the array had rows, so `if a:` silently passed. Use `a.size` to test for emptiness.
- `if p.grad:` now raises for a gradient with more than one element, and is `False` for a one-element gradient of zero. To test that a gradient exists, write `if p.grad is not None:`.
- `bool(t)` on a `Tensor` follows the same one-element rule. `Vector`, `Vector32`, `VectorInt` and `VectorInt32` stay list-like (true when non-empty), while `VectorBool`, like every mask, raises unless it has one element.
- `arange`, `range` and `linspace` on `Array` return a 1-D array of shape `(n,)`, as their docs and NumPy say, not `(1, n)`. If you need the row matrix, add `.reshape([1, -1])`.
- `len()` and iteration on a 2-D or higher `ArrayBool` go by rows, like `Array` and NumPy: `len(m)` is the row count and `for row in m` yields 1-D masks. Use `m.size` for the number of values. 1-D masks are unchanged.
- `ArrayBool.shape` is a tuple, like `Array.shape`, not a list.
- On a single-column matrix, a 1-D boolean mask keeps rows and returns `(k, 1)`, not a flat array.

### Added
- `ra.column_stack` puts 1-D and 2-D arrays side by side
- `Array.item()` returns the only element as a float
- `ra.zeros` and `ra.ones` take any shape, such as `ra.ones(5)`
- `a[mask]` keeps rows of a matrix when the mask is 1-D with one entry per row (`ArrayBool` or `VectorBool`)
- `ArrayBool.any` and `all` take an `axis`, so `a[~a.isnan().any(axis=1)]` drops rows with missing values

### Fixed
- `np.asarray` returns the values, not an object array holding the object, for `ArrayBool` (in the mask's shape), `LazyArray`, `LazyPipeline`, `ComplexVector` and `MmapArray`.
- Indexing a 2-D `ArrayBool` picks rows and columns; `m[0]` returned one value and `m[1:]` a flat list of values
- `Vector(array)` no longer crashes on a float32 array or a column view such as `a[:, 0]`
- `to_flat_py` and `validate_sklearn` work on float32 arrays
- `svd`, `rank` and `pseudo_inv` raise `ValueError`, instead of crashing, for input that is not 2-D or holds NaN or infinity

### Changed
- Taking a column or block such as `a[:, 0]` no longer allocates a list of row positions
- Slicing vectors and boolean masks copies the data directly; it no longer lists every position or moves one bit at a time
- `copy()` of a column or transposed view copies the data once instead of twice
- Column views such as `a[:, 0]` are faster to compare and copy; `isnan`, `isfinite` and `isinf` use all threads
- `Vector(VectorInt)` and `Vector(VectorBool)` are much faster, as are `synth` missing values and outliers
- `choice` without repeats is faster when it takes a large share of the values
- `synth.Table.to_csv` writes in Rust using all threads
- `Generator.poisson` is faster and uses more of the available threads; its seeded values differ from 0.2.4

## [0.2.4] - 2026-12-31

### Behaviour changes
Check these when upgrading from 0.2.3.
- In-place division on integer vectors floors instead of truncating toward zero
- `eigh` rejects a non-symmetric matrix
- `Array.argmax` and `argmin` over all elements return an `int`
- `SGD`, `Adam` and `AdamW` reject a negative or non-finite learning rate, and `harmonic_mean` rejects negative values
- Seeded `Generator.integers`, `permutation` and `choice` give different values: they no longer share a random stream with `rand`
- `Generator.uniform` and `normal` reject reversed, negative or non-finite parameters

### Added
- `rmath.synth.Table`: synthetic numeric tables with related columns, missing values and outliers
- `rmath.synth.simulate`: run your own rules many times and ask how often outcomes happen
- `Generator` methods `bernoulli`, `binomial`, `poisson`, `categorical`, `exponential`, `gamma`, `beta`, `lognormal` and `multivariate_normal`
- `Generator` processes: `random_walk`, `price_paths`, `mean_reverting`, `markov_chain` and `event_times`
- `Generator.spawn(n)` for independent parallel streams; generators can be pickled
- `rmath.scalar.compile` records a formula written as scalar code and runs it in Rust over whole inputs
- Comparisons, `&`, `|`, `~` and `rmath.scalar.where` in compiled formulas
- `rmath.__version__`
- `Array.cumsum`, `cumprod` and `take` accept `axis`
- `Array` and the `Vector` types can be pickled and copied, so they can be passed to `multiprocessing`

### Changed
- Less overhead in `Scalar` arithmetic
- Compiled formulas use the vectorised `sin`, `cos`, `exp`, `log` and `tanh`, and no longer copy their inputs
- `Scalar(4.0)` prints as `Scalar(4.0)` instead of `Scalar(4)`
- `eigh` raises `ValueError` for a non-symmetric matrix instead of returning eigenvalues of one triangle
- `Array.argmax` and `argmin` over all elements return an `int`
- `Vector @ Vector` is the dot product

### Fixed
- Huge requests to `Generator` and the distribution samplers raise `MemoryError` instead of killing the process
- `Generator.integers` works across the whole 64-bit range
- `SGD`, `Adam` and `AdamW` reject a negative or non-finite learning rate
- `harmonic_mean` rejects negative values
- `to_list` and `to_numpy` on an enormous `Vector.range` raise `MemoryError` instead of a Rust panic
- The type stubs for `rmath.vector` match what exists at run time (`VectorBool`, iterator and `ComplexVector` members added, `range_py` removed)
- `Vector()` and `VectorBool()` create empty vectors, like the other vector types
- In-place division on `VectorInt` and `VectorInt32` (`div_`, `div_scalar_`, `/=`) floors like `//` instead of truncating toward zero, and rejects a fractional divisor
- Requests too large to allocate raise `MemoryError` instead of killing the process or raising a Rust panic
- A shape whose size overflows raises `ValueError` instead of returning an empty array
- `Array.diff` ignored `axis`

## [0.2.3] - 2026-12-29

### Behaviour changes
Check these when upgrading from 0.2.2.
- `var`/`std` divide by N-1 everywhere; use `pop_var`/`pop_std` for the N divisor.
- `Adam`/`AdamW` updates follow PyTorch, so training runs give different numbers.
- The same seed gives different values past 65,536 elements, and unseeded draws after `manual_seed` no longer repeat.
- Some calls that returned a wrong or partial result now raise: reductions on empty arrays, unsupported methods on a gradient-tracking `Tensor`, ragged CSV files, mismatched lengths and out-of-range probabilities or percentiles.
- `det`, `trace`, `norm` and other linear algebra on a gradient-tracking `Tensor` return a `Tensor`, not a `float`.

### Added
- `Array` supports `%` and `//`, with NumPy sign rules and broadcasting
- `Tensor.trace`, `norm`, `norm_frobenius`, `inv`, `solve`, `det`, `slogdet` and `cholesky` are differentiable. On a gradient-tracking `Tensor` (or a tracking `b` for `solve`) they return a `Tensor` (`slogdet` returns the sign and a `Tensor`); otherwise their results are unchanged (#97)

### Fixed
- `Array` item assignment accepts integers, slices and tuples of them (`a[0] = 1`, `a[1:] = 0`, `m[0] = [1, 2]`), and raises `IndexError` for out-of-range tuple keys.
- A process created by `fork` no longer hangs on large operations; it runs them on the calling thread.
- In-place `Vector` operations wait for other threads instead of raising `PanicException: Already borrowed`.
- `add_`, `sub_`, `mul_` and `div_` accept the vector itself as the argument.
- `norm` and `std` of `Array` and `Vector` no longer return inf or 0 for very large or very small values.
- Boolean-mask selection keeps float32.
- `var`/`std` divide by N-1 everywhere, including `LazyPipeline` and `Array.nanvar`/`nanstd`; `LazyPipeline.pop_var`/`pop_std` give the N divisor.
- `Array.median` and `Array.percentile` return NaN when the data contains NaN, like `Vector` and NumPy.
- `Array.load_npy` reads Fortran-ordered files.
- 1-D arrays accept integer and boolean lists as indices.
- A float32 Tensor keeps a float32 gradient when the other operand is float64.
- `clamp`/`clip` no longer panic on inverted or NaN bounds (arrays follow NumPy; scalar `clamp` raises on NaN bounds).
- `convolve(mode='valid')` matches NumPy when the kernel is longer than the signal; `mode` now defaults to `"full"`.
- `find_root_newton` raises `ValueError` when it does not converge; `tol` and `max_iter` have defaults. `Dual.val` and `Dual.der` are readable.
- `Quaternion.rotate_vector` no longer scales by the squared norm.
- `convex_hull` rejects NaN and `is_point_in_polygon` rejects mismatched lists.
- `Adam`/`AdamW` follow PyTorch's bias correction and count steps per parameter.
- `integrate_simpson_array` is exact for cubics with an even number of points; `integrate_simpson(n=0)` raises.
- `StudentT.cdf` and `ppf` are accurate for large degrees of freedom and far tails, and `ppf` no longer hangs.
- `Normal`, `StudentT` and `Exponential` `ppf` raise `ValueError` for probabilities outside [0, 1].
- `Poisson.cdf` returns 0 for negative `k`.
- `linear_regression` rejects `x` and `y` of different lengths.
- `spearman_correlation` returns NaN for data containing NaN.
- `skewness`, `kurtosis` and `describe` no longer overflow or underflow on very large or small data.
- `Vector32.dot` returned NaN and integer `zip_map` truncated on mismatched lengths; both now raise `ValueError`
- `Vector` and `Vector32` `median`/`percentile` now return NaN when the data holds NaN
- `VectorInt32.sum` wrapped on overflow; it now returns the 64-bit total
- `norm_lp(inf)` and `minkowski_distance(p=inf)` returned 1.0
- `VectorInt.diff` kept one value for large orders; `from_numpy` rejected strided input and flattened 2-D; the `VectorInt` constructor turned NaN into 0 and saturated huge values
- `Array.min`, `max`, `ptp` and the `*_no_axis` reductions returned `inf`, `-inf` or `0` for an empty array; they now raise `ValueError`
- The soft-target gradient of `cross_entropy_loss` had the wrong sign
- `Tensor ** Tensor` raised `TypeError`, and `Tensor ** Array` silently dropped gradients; both operands are now differentiable
- `Tensor.softmax` and `log_softmax` with `axis=0` on 2-D inputs, and loss targets with `requires_grad=True`, produced no gradient
- After `manual_seed`, every unseeded draw returned the same values; draws now advance and replay after reseeding
- Neighbouring seeds produced shifted copies of one stream beyond 65,536 elements; values past that point differ from 0.2.2 for the same seed
- `manual_seed` now also controls dropout, the initializers and distribution `sample`
- `Complex.sqrt` of a negative real returned 0; `Complex` division overflowed at extreme magnitudes; `complex(z)` raised `TypeError`
- `scalar.is_prime` effectively hung for large inputs; float vectors reported non-integers such as 2.5 as prime
- `special.gamma` overflowed to `inf` from about 142; `ln_gamma` returned NaN for negative non-integers
- `nextafter` from zero skipped subnormals, `ulp` of negative values was half, `gcd`/`lcm` could be negative, and integer vector powers truncated large exponents
- `sin` and `cos` returned garbage for large angles, and `float32` results drifted from a few hundred radians
- `load_npy` aborted on a header with an overflowing shape; `load_npz` failed on archives over about 64 KiB
- `load_csv` silently dropped or reflowed ragged rows, and `save_csv` flattened 3-D arrays; both now raise `ValueError`
- `Array.floor`, `ceil`, `round` and `trunc` turned NaN into `0` and replaced infinities and large values with an integer limit
- `Array.ptp` gave a position-dependent result when the data held NaN; it now returns NaN
- `Array.percentile` panicked for `q` above 100; `q` outside 0–100 now raises `ValueError`
- Many `Array`-only methods on a gradient-tracking `Tensor` (`cumsum`, `prod`, `log1p`, `squeeze` and others), and the `linalg` functions, silently dropped the gradient. They now raise `NotImplementedError`; call `detach()` first
- `inv` and `solve` reported well-conditioned matrices of very small values as singular
- Slicing with a negative step was broken: `Array[::-1]` exhausted memory and killed the process, and `Vector[::-1]` (and the other numeric vectors) returned one element or nothing
- An empty slice of a 2-D `Array` returned shape `(0,)` and lost the other dimensions
- `Tensor.det()` on a gradient-tracking `Tensor` returned a `float`, silently dropping the gradient (#97)

## [0.2.2] - 2026-12-26

### Changed
- `Array.is_prime()` returns an `ArrayBool` with the array's shape instead of a flat list. Negative and non-integer values are now `False`; they were rounded to an absolute integer before (#96)
- `Tensor.item()` raises `ValueError` unless the tensor has exactly one element; it used to return the first element (#96)
- On a `Tensor` that tracks gradients, `trace`, `norm`, `norm_frobenius`, `inv`, `solve`, `svd`, `qr`, `cholesky`, `slogdet` and `eigh` now raise `NotImplementedError` instead of returning a result that silently drops out of the graph. Call them on `t.detach()` or inside `no_grad()` (#97)
- Indexing a `Tensor` (`t[0]`, `t[1:3]`, `t[mask]`) now returns a `Tensor` that stays in the autograd graph, not an `Array` or `float`. Use `t[0].item()` or `t[i].data` where the raw value is needed. One-element tensors support `float()`, `int()`, `bool()` and format specs (#92)

### Added
- `anova_oneway` results now have a `.pvalue` attribute, plus `.statistic`, `.df_between` and `.df_within`. Unpacking into three values works as before (#100)

### Fixed
- `Array.gt`, `lt`, `ge`, `le`, `eq_scalar`, `ne_scalar` and `where_bool` accept an `Array` as well as a scalar (#94)
- `Array.from_torch` and `Array.from_jax` raise `TypeError` for `None` and other invalid input (#96)
- Adding a shape `(3,)` array or tensor to a `(1, 3)` one raised `ValueError` (#98)
- `stats.kurtosis` and `describe()` used the population estimator for kurtosis but the bias-corrected one for skewness. Kurtosis is now bias-corrected too (G2), so its values differ from 0.2.1; it needs at least 4 values (#104, #106)
- `correlation`, `spearman_correlation` and `correlation_matrix` returned `0.0` for constant input, where the correlation is undefined; they now return `nan` (#106)
- `describe()` reports `nan` skewness below 3 values, and `stats.sum([])` returns `0.0` rather than `-0.0` (#106)
- `special.erf` is now accurate to about 1 ULP, up from an error of 5e-11 near 0.5, and `Normal.cdf` uses the matching `erfc` (#105)
- The documentation called `variance` and `std_dev` population statistics; they are sample statistics (#103)
- `special.gamma` and `special.ln_gamma` return `inf` at negative integers instead of huge meaningless numbers (#101)
- `stats.describe` and `stats.kurtosis` returned `0.0` skewness and kurtosis for data containing NaN; they now return `nan` (#102)
- Changing a `Tensor` in place (`add_`, `update_data`, an optimizer step) after building a graph from it silently produced wrong gradients. `backward()` now raises `RuntimeError` (#91)
- `Tensor` `neg`, `rsqrt`, `sign`, `fmod`, `remainder`, `clamp_min`, `clamp_max`, `reciprocal`, `absolute`, `log2` and `.T` on 3-D or higher input dropped out of the autograd graph, and `clone_tensor` and `astype` never passed a gradient back to their source (#92)
- Inside `no_grad()`, operation results still reported `requires_grad=True`, and `backward()` on them silently did nothing. They now report `False` and `backward()` raises (#95)
- `max_pool2d` and `avg_pool2d` pooled the first two axes of N-D input, such as the batch and channel axes of NCHW. They now pool the last two and keep the others (#93)
- `max_pool2d(0)` and `avg_pool2d(0)` now raise `ValueError` instead of crashing the interpreter
- `t_test_independent` (`t_test`) returned p-values up to 3.4 times too large; the t statistic was already correct (#99)
- The `anova_oneway` documentation described its second value as a p-value; it is the between-groups degrees of freedom (#100)
- Broadcasting a one-element 1-D array against a longer one, such as `Array([2.0]) * Array([1.0, 2.0, 3.0])`, used only the first element for every position. This also made the gradients of `mse_loss`, `mae_loss`, `huber_loss` and `binary_cross_entropy_with_logits` wrong for 1-D predictions (#89)
- `Tensor.softmax` and `Tensor.log_softmax` computed wrong gradients for 1-D input and for input with more than 2 dimensions (#90)
- The `Array` methods `sum_axis0`, `mean_axis1`, `max_axis0` and the other `*_axis0` / `*_axis1` reductions returned wrong values on arrays with more than 2 dimensions; they now raise `ValueError`. Use `sum(axis=k)` and the like (#87)
- `Tensor.argmax` and `Tensor.argmin` with an axis now work on arrays with more than 2 dimensions (#87)
- `Array.save_safetensors` wrote corrupted files because the data was freed before it was written. Files saved with 0.2.1 or earlier may be damaged and cannot be repaired by loading them again; save them again from the original data (#88)
- `Array.load_safetensors` now raises `ValueError` for dtypes other than F32 and F64 instead of reading their bytes as F64

## [0.2.1] - 2026-12-24

### Added
- `rmath.signal`: `window`, `rfftfreq`, `spectrogram`, `periodogram` and `welch`
- `ComplexVector` can now be read: indexing and slicing, iteration, `repr`, `to_list()`, `to_numpy()`, `.real`, `.imag` and `ComplexVector.from_complex(...)`
- `Tensor.backward(retain_graph=False)`
- `Vector`/`Vector32`/`VectorInt`/`VectorInt32` gain `nbytes`; `Vector`/`Vector32` gain `nonzero()`; `VectorBool.to_list()` (alias of `tolist()`)
- `astype` on the vector types accepts the Python types `bool`, `float` and `int` as well as strings

### Changed
- `Vector.filter_where` and `Vector.multi_filter_where` build their masks with AVX2 comparisons where available; `filter_where` is several times faster on large inputs

### Fixed
- `rmath.stats.describe()` returned a wrong `skewness`; it now matches `rmath.stats.skewness()` (kurtosis is unchanged)
- Using the package without NumPy installed aborted the process; NumPy-array inputs now raise `ImportError`, the core types work without it, and a panic raises a Python exception instead of aborting
- Calling `backward()` a second time on the same result now raises `RuntimeError` instead of silently adding the gradients again (pass `retain_graph=True` to accumulate on purpose)
- `filter_by_masks` accepts `VectorBool` masks (and any mix of mask types), and `where_` accepts 0.0/1.0 float masks, matching `filter_by_mask`
- Docs: `VectorBool` is 64x smaller than f64 (not 8x); float-argument `arange` lazy ranges and the mask types are documented
- Type stubs: `to_numpy` no longer claims to accept arguments on the Vector types; the README says `to_numpy(copy=False)` belongs to `Array` only

## [0.2.0] - 2026-12-22

### Added
- `Array.swapaxes(axis1, axis2)` and the `Array.mT` property (swap the last two axes)
- Training utilities: `AdamW`; `weight_decay` for `SGD` and `Adam`; `nesterov` for `SGD`; `betas=(b1, b2)` for `Adam`; a readable and assignable `lr` on every optimizer; learning-rate schedulers `StepLR`, `ExponentialLR` and `CosineAnnealingLR`; gradient clipping with `clip_grad_norm_` and `clip_grad_value_` (all in `rmath.nn.optim`)
- In-place `+=`, `-=`, `*=` and `/=` accept an `Array` on the right-hand side, with NumPy broadcasting (the left operand cannot be broadcast up) and its own dtype kept; `a += a` works
- Seven rmath-only training examples in `examples/` (XOR, linear and logistic regression, blob and circle classification, curve fitting, mini-batch training), each printing time and memory; documented on the new Training examples page
- `Array.to_numpy(copy=False)`: read-only NumPy view that shares the Array's memory without copying
- `Generator` objects with independent, reproducible streams
  (`rmath.array.Generator`), plus module-level `permutation`, `integers`
  (torch-style alias `randint`) and `choice` (numpy semantics)
- `ArrayBool`: bit-packed boolean masks; Tensor comparisons now return
  `ArrayBool` instead of a numeric array
- `Vector.astype("bool")` returns `VectorBool`
- File I/O: `.npy` / `.npz` round-trip (`Array.save_npy`, `load_npy`,
  `save_npz`, `load_npz`), memory-mapped access via `MmapArray.open`, and
  chunk-resumable CSV loading
- Conformance tooling: array-api standard baseline report plus an xfail gate
  harness, and an internal type-contract spec (v1)
- Transcendental fast paths (exp, sin, cos) for Array; matrixmultiply
  threading; rust-toolchain pinning; CI/CD publish workflow and community
  health files

### Changed
- **`Array.transpose()`, `Array.t()` and `rmath.linalg.transpose()` now reverse all axes**, matching NumPy and the `.T` property. In 0.1.5 they swapped only the last two axes, which only differs for arrays with three or more dimensions. Use the new `swapaxes(-1, -2)` or the `mT` property for the old batched-matrix behavior.
- Reductions (`sum`, `mean`, `min`, `max`, `std`, `var`, ...) accept `axis=`
  (NumPy) and `dim=` (PyTorch) interchangeably with `keepdims`, and default to
  PyTorch's conventions; `Array.T` added
- Seeded generation is chunked and parallel: results are reproducible for a
  given `(seed, n)` regardless of thread count, replacing the old serial
  seeded path
- `choice` without replacement now costs O(size) rather than O(n); permutation
  index generation draws in parallel
- `linalg.inv`, `solve` and `slogdet` ported to faer's LU
- `Array.to_numpy_zc()` now genuinely moves the buffer into NumPy when the Array is its sole owner (previously it copied despite the name); it copies only when the buffer is shared
- `Vector.shape` returns a tuple
- Python type stubs regenerated against the live runtime: 236 methods,
  92 module functions, 3 attributes and 4 classes added, ~176 signatures
  corrected, 0 remaining gaps
- **Breaking (pre-1.0):** `permutation` and `choice` draw different values
  than 0.1.x for the same seed. `rand`, `randn`, `integers`, and any windowed
  or prefix draw are byte-identical to 0.1.x.

### Performance
Measured on the same machine before and after each change (heavy-workload
benchmarks in `benchmarks/heavy`). Absolute times vary between machines and
runs; treat results within about 30 % as ties.
- `stats.correlation_matrix`: about 10x faster (standardise once, one matrix product)
- Strided (transposed or sliced) arrays: contiguous copies and `to_numpy()` are tiled
  and parallel; transposing an 8192 x 4096 array 1048 -> 597 ms, a 3-D batch 295 -> 95 ms
- `percentile` and `median` use selection instead of a full sort (about 650 -> 392 ms on 20M values)
- `signal` real-input FFT and `convolve`: real-FFT plan, fast lengths
  (FFT power spectrum 209 -> 99 ms, FIR convolution 464 -> 305 ms)
- `matmul` with a small inner dimension has a dedicated path (112 -> 87 ms)
- `matmul` no longer copies transposed or sliced 2-D views, so `X.T.matmul(y)` on a
  200k x 200 design drops from 341 ms to the cost of the product itself
- `linalg.qr` on tall-skinny matrices uses blocked QR (100k x 100: about 2.1 s -> 0.93 s)
- Axis reductions on 3-D arrays stream across rows instead of gathering strided slices: `sum(axis=1)` on a 64 x 1024 x 1024 array 508 -> 23 ms (NumPy 51 ms), `max(axis=1)` 441 -> 21 ms
- Batched `matmul` (3-D and broadcast operands) writes straight into the output and runs small batches in parallel across the batch: 8 x 100 x 100 1.0 -> 0.22 ms, 16 x 256 x 256 21 -> 8 ms

### Fixed
- `Tensor.sum/mean/min/max/std/var` over an axis, and whole-array `min/max/std/var`, now take part in autograd on arrays of any number of dimensions; before, the result was detached and `.backward()` silently did nothing. Tied `max/min` values share the gradient equally
- `Tensor ** n`, `Tensor.pow(n)` and `n ** Tensor` now propagate gradients; before, the result was detached
- `Tensor` reductions and losses keep the input dtype (float32 in, float32 out) instead of always returning float64
- `Tensor.backward()` on a tensor that does not require grad raises `RuntimeError` instead of silently doing nothing
- `Vector32` repr reported the wrong class name
- Mixed f32/f64 `broadcast_op` crash; `median` panic on NaN; `iqr` ordering
- `map_elements` overhead (now calls `apply_kernel` directly)
- `matmul_array` dimension mismatch raised a panic instead of `ValueError`
- Reductions (`sum`, `mean`, `std`, `var`, `max`, `min`, `argmax`, `argmin`) over an axis of an array with three or more dimensions (or one) returned wrong-sized results or raised; they now work along any axis of an N-D array
- 2-D `std(axis=...)` added a stray `1e-8` to every result and turned NaN into 0; it now returns the exact sample standard deviation and propagates NaN, like `var`
- Batched `matmul` with mismatched inner dimensions read past the operand instead of raising `ValueError`
- Type stubs: staticmethods were declared as instance methods without
  `@staticmethod` (so `Array.load_npy` / `MmapArray.open` were unreachable to
  type checkers); `zeros` / `ones` had lost their `dtype` parameter;
  `Vector.to_numpy` advertised a `dtype` argument it rejects; the root
  `rmath` stub re-declared `mse_loss` / `cross_entropy_loss` with stale
  2-arg signatures that shadowed the correct re-exports

### Performance
- Elementwise ops: 1.02x vs NumPy (was 0.60x); `Array.sin` 1.41x;
  matmul 100x100 2.12x
- Windowed RNG draws generate interior chunks directly into the output slice,
  with no per-chunk scratch buffer or second copy
- No-copy `Tensor` construction and f32 norm paths in linalg

## [0.1.5] - 2026-04-25

### Added
- VirtualRange and memory-protection guards

### Changed
- Production-grade documentation, branding and CI hardening

### Fixed
- PyO3 0.23: extract `String` rather than `&str` (CI compatibility)

## [0.1.4] - 2026-04-17

### Added
- Documentation portal: Tensor and interop pages, dark/light mode toggle,
  usage examples across all module pages

### Changed
- Pareto hardening pass, benchmark suite, accelerator rebranding

## [0.1.3] - 2026-04-12

### Added
- Unified `range` / `arange`

### Changed
- Stats module completion; documentation package overhaul

## [0.1.2] - 2026-04-12

### Fixed
- Inaccurate README claims; missing array methods
- Logo URL for PyPI rendering

## [0.1.1] - 2026-04-12

### Changed
- README redesign, repository cleanup, PyPI metadata update
- Package renamed for publication

## [0.1.0] - 2026-04-11

### Added
- Initial release
- Vector, Array, Tensor types
- Linear algebra operations
- Statistics functions
- ML activations
- Autograd support
