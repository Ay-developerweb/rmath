"""
test_f32_ops.py
---------------
Regression: float32 arrays must never crash the interpreter on
reductions, sorts, indexing, or tensor helpers. Every op must return
the same values as the float64 twin and preserve dtype.
"""

import numpy as np
import pytest
import rmath as rm
import rmath.array as ra


def twin():
    """Return (f32 Array, f64 Array, numpy f64) with exactly-representable values."""
    data = [i * 0.5 for i in range(20)]
    a64 = ra.Array(data).reshape([4, 5])
    a32 = ra.Array(data).astype("float32").reshape([4, 5])
    return a32, a64, np.array(data, dtype=np.float64).reshape(4, 5)


# ── scalar reductions ──────────────────────────────────────────────────────

SCALARS = [
    "norm", "median", "ptp", "nansum", "nanmean", "nanmin", "nanmax",
    "nanprod", "nanvar", "nanstd", "pop_std_dev", "pop_variance", "sum",
    "mean", "std", "min", "max",
]


@pytest.mark.parametrize("name", SCALARS)
def test_scalar_ops_f32(name):
    a32, a64, _ = twin()
    got = getattr(a32, name)()
    want = getattr(a64, name)()
    assert got == pytest.approx(want, rel=1e-6, abs=1e-9), f"{name}: {got} vs {want}"


def test_trace_f32():
    data = [i * 0.5 for i in range(9)]
    s32 = ra.Array(data).astype("float32").reshape([3, 3])
    s64 = ra.Array(data).reshape([3, 3])
    assert s32.trace() == pytest.approx(s64.trace(), rel=1e-6)


def test_percentile_f32():
    a32, a64, _ = twin()
    assert a32.percentile(25.0) == pytest.approx(a64.percentile(25.0))


def test_sum_range_f32():
    a32, a64, _ = twin()
    assert a32.sum_range(1, 7) == pytest.approx(a64.sum_range(1, 7))


def test_dot_f32():
    a32, a64, _ = twin()
    assert a32.dot(a32) == pytest.approx(a64.dot(a64), rel=1e-6)


def test_dot_vec_f32():
    a32, a64, _ = twin()
    v = rm.Vector([1.0] * 20)
    assert a32.dot_vec(v) == pytest.approx(a64.dot_vec(v), rel=1e-6)


def test_nanarg_f32():
    a32, a64, _ = twin()
    assert a32.nanargmin() == a64.nanargmin()
    assert a32.nanargmax() == a64.nanargmax()


def test_nunique_f32():
    a32, a64, _ = twin()
    assert a32.nunique() == a64.nunique()


# ── index-vector returns ───────────────────────────────────────────────────

def test_argsort_f32():
    a32, a64, _ = twin()
    assert list(a32.argsort()) == list(a64.argsort())
    assert list(a32.argsort_desc()) == list(a64.argsort_desc())


def test_nonzero_f32():
    a32, a64, _ = twin()
    assert list(a32.nonzero()) == list(a64.nonzero())


def test_searchsorted_f32():
    a32, a64, _ = twin()
    q32 = ra.Array([0.0, 3.5, 10.5]).astype("float32")
    q64 = ra.Array([0.0, 3.5, 10.5])
    assert list(a32.searchsorted(q32)) == list(a64.searchsorted(q64))


def test_topk_f32():
    a32, a64, _ = twin()
    v32, i32 = a32.topk(3, largest=True)
    v64, i64 = a64.topk(3, largest=True)
    assert list(i32) == list(i64)
    assert list(v32) == pytest.approx(list(v64), rel=1e-6)


def test_value_counts_f32():
    a32, a64, _ = twin()
    vals32, cnts32 = a32.value_counts()
    vals64, cnts64 = a64.value_counts()
    assert list(cnts32) == list(cnts64)
    assert list(vals32) == pytest.approx(list(vals64), rel=1e-6)


# ── array-returning ops: values match f64 twin, dtype stays float32 ───────

ARRAY_OPS = [
    "sort", "sort_desc", "cumsum", "cumprod", "reverse", "unique",
    "standardize",
]


@pytest.mark.parametrize("name", ARRAY_OPS)
def test_array_ops_f32(name):
    a32, a64, _ = twin()
    got = getattr(a32, name)()
    want = getattr(a64, name)()
    assert got.dtype == "float32", f"{name} dtype: {got.dtype}"
    assert np.allclose(np.array(got), np.array(want), rtol=1e-6, atol=1e-9), name


def test_sort_axis_f32():
    a32, a64, _ = twin()
    for axis in (0, 1):
        got = a32.sort_axis(axis)
        want = a64.sort_axis(axis)
        assert got.dtype == "float32"
        assert np.allclose(np.array(got), np.array(want)), f"axis={axis}"


def test_diff_f32():
    a32, a64, _ = twin()
    got = a32.diff(1, None)
    want = a64.diff(1, None)
    assert got.dtype == "float32"
    assert np.allclose(np.array(got), np.array(want))


def test_head_tail_f32():
    a32, a64, _ = twin()
    for fn in ("head", "tail"):
        got = getattr(a32, fn)(7)
        want = getattr(a64, fn)(7)
        assert got.dtype == "float32"
        assert np.allclose(np.array(got), np.array(want)), fn


def test_sort_inplace_f32():
    a32, a64, _ = twin()
    got = a32.sort_inplace()
    want = a64.sort_inplace()
    assert got.dtype == "float32"
    assert np.allclose(np.array(got), np.array(want))


# ── indexing with f32 mask / index arrays ─────────────────────────────────

def test_getitem_f32_bool_mask():
    a32, a64, _ = twin()
    m32 = ra.Array([1.0, 0.0, 1.0, 1.0]).astype("float32")
    m64 = ra.Array([1.0, 0.0, 1.0, 1.0])
    np.testing.assert_allclose(np.array(a32[m32]), np.array(a64[m64]))


def test_getitem_f32_fancy_index():
    a32, a64, _ = twin()
    i32 = ra.Array([0.0, 2.0]).astype("float32")
    i64 = ra.Array([0.0, 2.0])
    np.testing.assert_allclose(np.array(a32[i32]), np.array(a64[i64]))


# ── matmul helpers ─────────────────────────────────────────────────────────

def test_matmul_vector_f32():
    a32, a64, _ = twin()
    v = rm.Vector([1.0, 2.0, 3.0, 4.0, 5.0])
    np.testing.assert_allclose(
        np.array(a32.matmul(v)), np.array(a64.matmul(v)), rtol=1e-6
    )


def test_matmul_trans_f32():
    a32, a64, _ = twin()
    v = rm.Vector([1.0, 1.0, 1.0, 1.0])
    np.testing.assert_allclose(
        np.array(a32.matmul_trans(v)), np.array(a64.matmul_trans(v)), rtol=1e-6
    )


def test_matmul_f32():
    a32, a64, _ = twin()
    np.testing.assert_allclose(
        np.array(a32.matmul(a32.transpose())),
        np.array(a64.matmul(a64.transpose())),
        rtol=1e-6,
    )


# ── Tensor helpers ─────────────────────────────────────────────────────────

def test_tensor_f32_forwarded_ops():
    a32, a64, _ = twin()
    t32 = ra.Tensor(a32)
    assert t32.norm() == pytest.approx(ra.Tensor(a64).norm(), rel=1e-6)
    assert t32.cumsum() is not None


def test_tensor_f32_logical():
    a32, a64, _ = twin()
    t32 = ra.Tensor(a32)
    assert bool(t32.all()) == bool(ra.Tensor(a64).all())
    assert bool(t32.any()) == bool(ra.Tensor(a64).any())
    la = t32.logical_and(t32)
    lo = t32.logical_or(t32)
    assert la is not None and lo is not None


# ── diagnostics benchmark must not abort ──────────────────────────────────

def test_benchmark_f32():
    import rmath.diagnostics as rd
    a32, a64, _ = twin()
    rd.benchmark(a32, "sum")
    rd.benchmark(a32, "mean")


if __name__ == "__main__":
    import subprocess
    import sys
    sys.exit(subprocess.run(
        [sys.executable, "-m", "pytest", __file__, "-v", "--tb=short"]
    ).returncode)
