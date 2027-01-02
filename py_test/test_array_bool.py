import pytest
import numpy as np
from rmath.array import Array, ArrayBool
import rmath.array as ra


def test_arraybool_from_list():
    m = ArrayBool([True, False, True, True])
    assert list(m) == [True, False, True, True]
    assert len(m) == 4
    assert list(m.shape) == [4]


def test_arraybool_from_numpy():
    np_mask = np.array([True, False, True], dtype=bool)
    m = ArrayBool(np_mask)
    assert list(m) == [True, False, True]
    assert list(m.shape) == [3]


def test_arraybool_from_array_comparison():
    a = Array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    m = a > 3.0
    assert isinstance(m, ArrayBool)
    assert m.tolist() == [[False, False, False], [True, True, True]]
    assert m.shape == (2, 3)


def test_arraybool_all_comparisons():
    a = Array([1.0, 2.0, 3.0, 4.0])
    assert list(a > 2.0) == [False, False, True, True]
    assert list(a < 3.0) == [True, True, False, False]
    assert list(a >= 3.0) == [False, False, True, True]
    assert list(a <= 2.0) == [True, True, False, False]
    assert list(a == 3.0) == [False, False, True, False]
    assert list(a != 3.0) == [True, True, False, True]


def test_arraybool_eq_ne_dtype():
    a = Array([1.0, 2.0, 3.0])
    assert isinstance(a == 2.0, ArrayBool)
    assert isinstance(a != 2.0, ArrayBool)


def test_arraybool_count_any_all():
    m = ArrayBool([True, False, True, False, True])
    assert m.count() == 3
    assert m.count(False) == 2
    assert m.any() is True
    assert m.all() is False
    full = ArrayBool([True, True, True])
    assert full.all() is True
    empty = ArrayBool([False, False])
    assert empty.any() is False


def test_arraybool_logic_ops():
    a = ArrayBool([True, True, False, False])
    b = ArrayBool([True, False, True, False])
    assert list(a & b) == [True, False, False, False]
    assert list(a | b) == [True, True, True, False]
    assert list(a ^ b) == [False, True, True, False]
    assert list(~a) == [False, False, True, True]


def test_arraybool_scalar_logic():
    a = ArrayBool([True, False, True])
    assert list(a & True) == [True, False, True]
    assert list(a & False) == [False, False, False]
    assert list(a | True) == [True, True, True]
    assert list(a | False) == [True, False, True]


def test_arraybool_vs_arraybool_compare():
    a = ArrayBool([True, True, False])
    b = ArrayBool([True, False, False])
    assert list(a == b) == [True, False, True]
    assert list(a != b) == [False, True, False]


def test_arraybool_getitem_int_slice():
    m = ArrayBool([True, False, True, True])
    assert m[0] is True
    assert m[1] is False
    assert list(m[1:3]) == [False, True]
    assert m[-1] is True


def test_arraybool_getitem_mask_compact():
    m = ArrayBool([True, False, True, True])
    sel = m[[True, False, True, False]]
    assert list(sel) == [True, True]


def test_arraybool_setitem():
    m = ArrayBool([False, False, False, False])
    m[1] = True
    assert list(m) == [False, True, False, False]
    m[[True, False, True, False]] = True
    assert list(m) == [True, True, True, False]


def test_arraybool_tolist_to_numpy_astype():
    m = ArrayBool([True, False, True])
    assert m.tolist() == [True, False, True]
    np_arr = m.to_numpy()
    assert list(np_arr) == [True, False, True]
    f = m.astype("float64")
    assert isinstance(f, Array)
    assert f.to_flat_list() == [1.0, 0.0, 1.0]


def test_arraybool_nonzero():
    m = ArrayBool([False, True, False, True])
    assert m.nonzero().to_list() == [1, 3]


def test_array_bool_indexing_1d():
    a = Array([1.0, 2.0, 3.0, 4.0])
    m = a > 2.5
    sel = a[m]
    assert sel.to_flat_list() == [3.0, 4.0]


def test_array_bool_indexing_2d():
    a = Array([[1.0, 2.0], [3.0, 4.0]])
    m = a > 2.5
    sel = a[m]
    assert sel.to_flat_list() == [3.0, 4.0]


def test_array_bool_setitem():
    a = Array([1.0, 2.0, 3.0, 4.0])
    m = a > 2.5
    a[m] = 0.0
    assert a.to_flat_list() == [1.0, 2.0, 0.0, 0.0]


def test_array_where_bool():
    a = Array([1.0, 2.0, 3.0, 4.0])
    m = a > 2.5
    out = a.where_bool(m, -1.0)
    # keep where mask true (3.0, 4.0), else other (-1.0) — matches where_scalar
    assert out.to_flat_list() == [-1.0, -1.0, 3.0, 4.0]


def test_array_cmp_array_returns_arraybool():
    a = Array([1.0, 2.0, 3.0])
    b = Array([3.0, 2.0, 1.0])
    m = a == b
    assert isinstance(m, ArrayBool)
    assert list(m) == [False, True, False]


def test_array_cmp_broadcast_arraybool():
    a = Array([[1.0], [2.0], [3.0]])
    b = Array([2.0, 3.0])
    m = a > b
    assert isinstance(m, ArrayBool)
    assert list(m.shape) == [3, 2]


def test_array_cmp_vector_arraybool():
    from rmath.vector import Vector
    a = Array([1.0, 2.0, 3.0])
    v = Vector([2.0, 2.0, 2.0])
    m = a > v
    assert isinstance(m, ArrayBool)
    assert list(m) == [False, False, True]


def test_arraybool_f32_comparison():
    a = Array([[1.0, 2.0], [3.0, 4.0]]).astype("float32")
    m = a > 2.5
    assert isinstance(m, ArrayBool)
    assert m.tolist() == [[False, False], [True, True]]


def test_arraybool_mask_len_mismatch():
    a = Array([1.0, 2.0, 3.0])
    bad = ArrayBool([True, False])
    with pytest.raises(Exception):
        _ = a[bad]


def test_arraybool_sum():
    m = ArrayBool([True, False, True, True])
    assert m.sum() == 3
    assert m.sum() == m.count()
    assert ArrayBool([]).sum() == 0


def test_arraybool_bool_scalar():
    assert bool(ArrayBool([True])) is True
    assert bool(ArrayBool([False])) is False


def test_arraybool_bool_ambiguous():
    with pytest.raises(ValueError):
        bool(ArrayBool([True, False]))
    with pytest.raises(ValueError):
        bool(ArrayBool([]))


def test_arraybool_repr():
    assert repr(ArrayBool([True, False, True])) == "ArrayBool([True, False, True], dtype=bool)"
    assert repr(ArrayBool([])) == "ArrayBool([], dtype=bool)"
    big = ArrayBool([True, False] * 20)
    r = repr(big)
    assert r == "ArrayBool([True, False, ..., True, False], len=40, dtype=bool)"


def test_array_astype_bool():
    a = Array([0.0, 1.0, -2.5, 0.0])
    m = a.astype("bool")
    assert isinstance(m, ArrayBool)
    assert m.dtype == "bool"
    assert list(m) == [False, True, True, False]
    m32 = Array([0.0, 3.5]).astype("float32").astype("bool")
    assert isinstance(m32, ArrayBool)
    assert list(m32) == [False, True]
    with pytest.raises(ValueError):
        a.astype("int32")
