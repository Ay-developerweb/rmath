import pytest
import numpy as np
from rmath.vector import Vector, VectorInt, VectorInt32
import rmath.vector as rv


# ── Construction & dtype ─────────────────────────────────────────────

def test_construction_list():
    v = VectorInt32([1, 2, 3])
    assert v.tolist() == [1, 2, 3]
    assert len(v) == 3
    assert v.dtype == "int32"
    assert v.shape == (3,)
    assert v.size == 3
    assert v.ndim == 1

def test_construction_empty():
    v = VectorInt32()
    assert v.tolist() == []
    assert len(v) == 0

def test_construction_dtype_param_int32():
    v = VectorInt32([1, 2], dtype="int32")
    assert v.tolist() == [1, 2]

def test_construction_dtype_param_i32():
    v = VectorInt32([1, 2], dtype="i32")
    assert v.tolist() == [1, 2]

def test_construction_dtype_int_alias_rejected():
    with pytest.raises(ValueError):
        VectorInt32([1], dtype="int")

def test_construction_dtype_bad_raises():
    with pytest.raises(ValueError):
        VectorInt32([1], dtype="float32")

def test_construction_out_of_range_raises():
    with pytest.raises(OverflowError):
        VectorInt32([2**40])

def test_construction_floats_truncate():
    v = VectorInt32([1.7, -2.9])
    assert v.tolist() == [1, -2]

def test_construction_copy():
    a = VectorInt32([1, 2])
    b = VectorInt32(a)
    assert b.tolist() == [1, 2]

def test_construction_from_numpy_i32():
    arr = np.array([1, 2, 3], dtype=np.int32)
    v = VectorInt32(arr)
    assert v.tolist() == [1, 2, 3]

def test_construction_from_numpy_i64_in_range():
    arr = np.array([1, 2, 3], dtype=np.int64)
    v = VectorInt32(arr)
    assert v.tolist() == [1, 2, 3]

def test_construction_from_numpy_i64_out_of_range_raises():
    arr = np.array([2**40], dtype=np.int64)
    with pytest.raises(OverflowError):
        VectorInt32(arr)

# ── Static constructors ──────────────────────────────────────────────

def test_zeros_ones_full():
    assert VectorInt32.zeros(3).tolist() == [0, 0, 0]
    assert VectorInt32.ones(3).tolist() == [1, 1, 1]
    assert VectorInt32.full(3, 7).tolist() == [7, 7, 7]

def test_range_arange():
    assert VectorInt32.range(0, 5).tolist() == [0, 1, 2, 3, 4]
    assert VectorInt32.range(0, 10, 2).tolist() == [0, 2, 4, 6, 8]
    assert VectorInt32.arange(0, 4).tolist() == [0, 1, 2, 3]

# ── zeros/ones/full dtype dispatch (quirk fix) ───────────────────────

def test_vector_zeros_int32_returns_int32():
    v = rv.zeros(3, dtype="int32")
    assert isinstance(v, VectorInt32)
    assert v.dtype == "int32"

def test_vector_ones_int32_returns_int32():
    v = rv.ones(3, dtype="i32")
    assert isinstance(v, VectorInt32)

def test_vector_zeros_int64_returns_int64():
    v = rv.zeros(3, dtype="int64")
    assert isinstance(v, VectorInt)
    assert v.dtype == "int64"

def test_vector_zeros_float32_returns_f32():
    v = rv.zeros(3, dtype="float32")
    assert v.dtype == "float32"

def test_vector_zeros_float64_returns_f64():
    v = rv.zeros(3, dtype="float64")
    assert v.dtype == "float64"

def test_vector_zeros_bad_dtype_raises():
    with pytest.raises(ValueError):
        rv.zeros(3, dtype="complex128")

def test_vector_full_non_numeric_raises():
    with pytest.raises(TypeError):
        rv.full(3, "abc")

# ── numpy interop ────────────────────────────────────────────────────

def test_to_numpy_dtype():
    v = VectorInt32([1, 2, 3])
    arr = v.to_numpy()
    assert arr.dtype == np.int32
    np.testing.assert_array_equal(arr, [1, 2, 3])

def test_from_numpy_roundtrip():
    arr = np.array([5, -6, 7], dtype=np.int32)
    v = VectorInt32.from_numpy(arr)
    np.testing.assert_array_equal(v.to_numpy(), arr)

def test_array_protocol():
    v = VectorInt32([1, 2, 3])
    arr = np.asarray(v)
    assert arr.dtype == np.int32
    np.testing.assert_array_equal(arr, [1, 2, 3])

# ── astype ───────────────────────────────────────────────────────────

def test_astype_int32_idempotent():
    v = VectorInt32([1, 2])
    assert v.astype("int32").tolist() == [1, 2]

def test_astype_int64_promotes():
    v = VectorInt32([1, 2])
    out = v.astype("int64")
    assert isinstance(out, VectorInt)
    assert out.tolist() == [1, 2]

def test_astype_float64():
    v = VectorInt32([1, 2])
    out = v.astype("float64")
    assert out.tolist() == [1.0, 2.0]

def test_astype_float32():
    v = VectorInt32([1, 2])
    out = v.astype("float32")
    assert out.tolist() == [1.0, 2.0]

def test_astype_bad_raises():
    with pytest.raises(ValueError):
        VectorInt32([1]).astype("complex64")

def test_vector_astype_int32_returns_int32():
    v = Vector([1.0, 2.0])
    out = v.astype("int32")
    assert isinstance(out, VectorInt32)
    assert out.tolist() == [1, 2]

def test_vector_int_astype_int32_returns_int32():
    v = VectorInt([1, 2])
    out = v.astype("int32")
    assert isinstance(out, VectorInt32)
    assert out.tolist() == [1, 2]

def test_vector_int32_constructor_rejects_int64_dtype():
    with pytest.raises(ValueError):
        VectorInt32([1], dtype="int64")

# ── arithmetic (same class) ──────────────────────────────────────────

def test_int32_scalar_arithmetic():
    v = VectorInt32([1, 2, 3])
    assert (v + 10).tolist() == [11, 12, 13]
    assert (v - 1).tolist() == [0, 1, 2]
    assert (v * 2).tolist() == [2, 4, 6]
    assert (v + 2**40).tolist() == [2**40 + 1, 2**40 + 2, 2**40 + 3]

def test_int32_vector_arithmetic():
    a = VectorInt32([1, 2, 3])
    b = VectorInt32([10, 20, 30])
    assert (a + b).tolist() == [11, 22, 33]
    assert (b - a).tolist() == [9, 18, 27]
    assert (a * b).tolist() == [10, 40, 90]

def test_int32_floordiv_mod_zero_guard():
    v = VectorInt32([1, 2])
    with pytest.raises(ZeroDivisionError):
        v // 0
    with pytest.raises(ZeroDivisionError):
        v % 0
    assert (v // VectorInt32([0, 1])).tolist() == [0, 2]
    assert (v % VectorInt32([0, 1])).tolist() == [0, 0]

def test_int32_truediv_promotes_float():
    v = VectorInt32([1, 2])
    out = v / 2
    assert out.tolist() == [0.5, 1.0]

def test_int32_bitwise_and_shift():
    v = VectorInt32([1, 2, 3])
    assert (v & 3).tolist() == [1, 2, 3]
    assert (v | 4).tolist() == [5, 6, 7]
    assert (v ^ 1).tolist() == [0, 3, 2]
    assert (v << 1).tolist() == [2, 4, 6]
    assert (v >> 1).tolist() == [0, 1, 1]

def test_int32_pow():
    v = VectorInt32([2, 3])
    assert (v ** 2).tolist() == [4, 9]
    assert (v ** -1).tolist() == pytest.approx([0.5, 1.0 / 3.0])

def test_int32_negation():
    v = VectorInt32([1, -2])
    assert (-v).tolist() == [-1, 2]

# ── mixed int32/int64 promotion ──────────────────────────────────────

def test_mixed_i32_plus_i64_promotes():
    a = VectorInt32([1, 2])
    b = VectorInt([10, 20])
    out = a + b
    assert isinstance(out, VectorInt)
    assert out.tolist() == [11, 22]

def test_mixed_i64_plus_i32_promotes():
    a = VectorInt([10, 20])
    b = VectorInt32([1, 2])
    out = a + b
    assert isinstance(out, VectorInt)
    assert out.tolist() == [11, 22]

def test_mixed_all_ops_promote():
    i64 = VectorInt([10, 20])
    i32 = VectorInt32([1, 2])
    for out in [i32 + i64, i64 + i32, i32 - i64, i64 - i32,
                i32 * i64, i64 * i32, i32 & i64, i64 | i32, i32 ^ i64]:
        assert isinstance(out, VectorInt)

def test_mixed_scalar_big_int_promotes():
    v = VectorInt32([1, 2])
    out = v + 2**40
    assert isinstance(out, VectorInt)
    assert out.tolist() == [2**40 + 1, 2**40 + 2]

def test_mixed_i64_scalar_div():
    v = VectorInt32([2, 4])
    assert (v / 3).tolist() == pytest.approx([2 / 3, 4 / 3])

def test_mixed_rfloordiv_big_scalar():
    v = VectorInt32([2, 4])
    assert (2**40 // v).tolist() == [2**39, 2**38]

# ── in-place rules ───────────────────────────────────────────────────

def test_i64_inplace_add_i32_allowed():
    a = VectorInt([1, 2])
    a += VectorInt32([10, 20])
    assert a.tolist() == [11, 22]

def test_i32_inplace_add_i64_truncates():
    a = VectorInt32([1, 2])
    a += VectorInt([10, 20])  # cross-class in-place allowed (numpy same-kind cast)
    assert a.tolist() == [11, 22]

def test_i32_inplace_same_class():
    a = VectorInt32([1, 2])
    a += VectorInt32([10, 20])
    assert a.tolist() == [11, 22]
    a *= 3
    assert a.tolist() == [33, 66]

def test_i32_inplace_length_mismatch():
    a = VectorInt32([1, 2])
    with pytest.raises(ValueError):
        a += VectorInt32([1, 2, 3])

# ── reductions / predicates / sorting / indexing ─────────────────────

def test_reductions():
    v = VectorInt32([3, 1, 2])
    assert v.sum() == 6
    assert v.min() == 1
    assert v.max() == 3
    assert v.argmax() == 0
    assert v.argmin() == 1

def test_predicates():
    v = VectorInt32([1, 2, 3])
    assert v.all() is True
    assert v.any() is True
    assert v.is_zero().tolist() == [False, False, False]
    assert v.gt_mask(1).tolist() == [False, True, True]

def test_sorting():
    v = VectorInt32([3, 1, 2])
    assert v.sort().tolist() == [1, 2, 3]
    assert list(v.argsort()) == [1, 2, 0]

def test_indexing():
    v = VectorInt32([10, 20, 30])
    assert v[0] == 10
    assert v[-1] == 30
    assert v[1:].tolist() == [20, 30]

def test_repr_contains_int32():
    v = VectorInt32([1, 2])
    r = repr(v)
    assert "VectorInt32" in r
    assert "int32" in r

def test_iteration():
    v = VectorInt32([1, 2, 3])
    assert [x for x in v] == [1, 2, 3]

# ── module surface ───────────────────────────────────────────────────

def test_module_exports():
    assert hasattr(rv, "VectorInt32")
    assert hasattr(rv, "Int32Vector")
    assert rv.Int32Vector is rv.VectorInt32

def test_filter_where_mixed_rejected():
    a = VectorInt32([1, 2, 3])
    b = VectorInt([1, 0, 1])
    with pytest.raises(TypeError):
        a.filter_where([(b, "gt", 0)], "and")

def test_typed_vec_helpers_mixed():
    a = VectorInt32([1, 2])
    b = VectorInt([10, 20])
    assert a.add_vec(b).tolist() == [11, 22]
    assert b.add_vec(a).tolist() == [11, 22]
    assert a.div_vec(VectorInt32([1, 2])).tolist() == [1.0, 1.0]
