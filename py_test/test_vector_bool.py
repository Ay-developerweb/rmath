"""VectorBool — core dtype tests (Phase 1: construction, protocol, logic,
comparisons, the if-lie fix)."""

import numpy as np
import pytest

from rmath.vector import (
    Vector,
    Vector32,
    VectorBool,
    VectorInt,
    VectorInt32,
)

# ── construction / protocol ────────────────────────────────────────────────


def test_construct_from_list():
    m = VectorBool([True, False, True])
    assert len(m) == 3
    assert m.tolist() == [True, False, True]


def test_construct_from_numpy():
    a = np.array([True, False, False, True])
    assert VectorBool(a).tolist() == [True, False, False, True]


def test_construct_from_vectorbool():
    m = VectorBool([True, False])
    assert VectorBool(m).tolist() == [True, False]
    assert VectorBool(m) is not m


def test_construct_empty_and_bad_input():
    assert VectorBool([]).tolist() == []
    with pytest.raises(TypeError):
        VectorBool([1.5, 2.5])
    with pytest.raises(TypeError):
        VectorBool("nope")


def test_iter_and_list_protocol():
    m = VectorBool([True, False, True])
    assert list(m) == [True, False, True]
    assert [b for b in m] == [True, False, True]
    assert tuple(m) == (True, False, True)


def test_getitem_int_and_negative():
    m = VectorBool([True, False, True, False])
    assert m[0] is True
    assert m[1] is False
    assert m[-1] is False
    assert m[-4] is True
    with pytest.raises(IndexError):
        m[4]
    with pytest.raises(IndexError):
        m[-5]


def test_getitem_slice():
    m = VectorBool([True, False, True, False, True])
    assert m[1:4].tolist() == [False, True, False]
    assert m[::-1].tolist() == [True, False, True, False, True]
    assert m[::2].tolist() == [True, True, True]
    assert m[3:1:-1].tolist() == [False, True]


def test_getitem_mask():
    m = VectorBool([True, False, True, False])
    sel = VectorBool([False, True, False, True])
    assert m[sel].tolist() == [False, False]
    with pytest.raises(ValueError):
        m[VectorBool([True, False])]
    with pytest.raises(TypeError):
        m["x"]


def test_setitem():
    m = VectorBool([False, False, False])
    m[0] = True
    m[-1] = True
    assert m.tolist() == [True, False, True]
    m[1] = True
    assert m.tolist() == [True, True, True]
    with pytest.raises(IndexError):
        m[3] = True


def test_repr():
    assert repr(VectorBool([])) == "VectorBool([], dtype=bool)"
    assert repr(VectorBool([True, False])) == "VectorBool([True, False], dtype=bool)"
    big = VectorBool([i % 2 == 0 for i in range(100)])
    r = repr(big)
    assert r.startswith("VectorBool([True, False, True, False, ..., ")
    assert "shape=(100,)" in r
    assert "dtype=bool" in r


# ── reductions / mask algebra ──────────────────────────────────────────────


def test_count_any_all_sum():
    m = VectorBool([True, False, True, True])
    assert m.count() == 3
    assert m.count(True) == 3
    assert m.count(False) == 1
    assert m.sum() == 3
    assert m.any() is True
    assert m.all() is False
    assert VectorBool([True, True]).all() is True
    assert VectorBool([]).any() is False
    assert VectorBool([]).all() is True  # matches np.all([])


def test_nonzero():
    m = VectorBool([False, True, False, True])
    nz = m.nonzero()
    assert isinstance(nz, VectorInt)
    assert nz.tolist() == [1, 3]


def test_sort_reverse_argsort():
    m = VectorBool([True, False, True, False, False])
    assert m.sort().tolist() == [False, False, False, True, True]
    assert m.sort_desc().tolist() == [True, True, False, False, False]
    assert m.reverse().tolist() == [False, False, True, False, True]
    assert m.argsort() == [1, 3, 4, 0, 2]


# ── truth value: the if-lie fix ────────────────────────────────────────────


def test_bool_size1_and_bad_sizes():
    assert bool(VectorBool([True])) is True
    assert bool(VectorBool([False])) is False
    with pytest.raises(ValueError):
        bool(VectorBool([]))
    with pytest.raises(ValueError):
        bool(VectorBool([True, False]))


def test_if_lie_is_fixed():
    a, b = Vector([1.0, 2.0]), Vector([1.0, 3.0])
    with pytest.raises(ValueError):
        if a == b:  # 2 elements → ambiguous, was always-True with lists
            raise AssertionError("must not enter")
    with pytest.raises(ValueError):
        if a != a:
            raise AssertionError("must not enter")


def test_chained_comparison_raises():
    v = Vector([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        if 1 < v < 3:
            pass


def test_guard_with_any_all_works():
    v = Vector([1.0, 2.0])
    assert (v > 1.5).any() is True
    assert (v > 1.5).all() is False
    assert (v > 0.0).all() is True
    if (v > 1.5).any():
        pass
    else:
        raise AssertionError("any() guard must work")


# ── comparisons return VectorBool ──────────────────────────────────────────


@pytest.mark.parametrize("cls,data", [
    (Vector, [1.0, 2.0, 3.0]),
    (Vector32, [1.0, 2.0, 3.0]),
    (VectorInt, [1, 2, 3]),
    (VectorInt32, [1, 2, 3]),
])
def test_comparisons_return_vectorbool(cls, data):
    v = cls(data)
    for op in (lambda x: x < 2, lambda x: x <= 2, lambda x: x > 2,
               lambda x: x >= 2, lambda x: x == 2, lambda x: x != 2):
        m = op(v)
        assert isinstance(m, VectorBool)
        assert len(m) == 3
    assert (v > 2).tolist() == [False, False, True]
    assert (v == 2).tolist() == [False, True, False]


def test_comparison_mask_matches_numpy():
    rng = np.random.default_rng(7)
    f = rng.normal(size=200)
    v = Vector(f.tolist())
    assert (np.asarray(v < 0.0) == (f < 0.0)).all()
    assert (np.asarray(v <= 0.0) == (f <= 0.0)).all()
    assert (np.asarray(v > 0.0) == (f > 0.0)).all()
    assert (np.asarray(v >= 0.0) == (f >= 0.0)).all()
    assert (np.asarray(v == f) == (f == f)).all()
    assert (np.asarray(v != 0.5) == (f != 0.5)).all()


def test_int_comparisons_match_numpy():
    rng = np.random.default_rng(11)
    i = rng.integers(-50, 50, size=100)
    vi = VectorInt(i.tolist())
    assert (np.asarray(vi > 0) == (i > 0)).all()
    assert (np.asarray(vi == 7) == (i == 7)).all()
    vi32 = VectorInt32(i.astype(np.int32).tolist())
    assert (np.asarray(vi32 < -10) == (i < -10)).all()
    assert (np.asarray(vi32 != vi32) == (i != i)).all()


def test_comparison_vs_list_and_junk_and_mismatch():
    v = Vector([1.0, 2.0])
    assert (v == [1.0, 2.0]).tolist() == [True, True]
    assert (v == [1.0, 3.0]).tolist() == [True, False]
    with pytest.raises(TypeError):
        v == "junk"
    with pytest.raises(ValueError):
        v == [1.0, 2.0, 3.0]


# ── VectorBool == / < against everything (elementwise, numpy semantics) ────


def test_mask_eq_list_is_elementwise():
    m = VectorBool([True, False])
    r = m == [True, True]
    assert isinstance(r, VectorBool)
    assert r.tolist() == [True, False]


def test_mask_eq_numpy_bool_and_int_and_float():
    m = VectorBool([True, False])
    assert (m == np.array([True, False])).tolist() == [True, True]
    assert (m == 1).tolist() == [True, False]
    assert (m == 0).tolist() == [False, True]
    assert (m == 1.0).tolist() == [True, False]


def test_mask_eq_numeric_vectors_matches_numpy():
    m = np.array([True, False])
    for other in (np.array([1.0, 0.0]), np.array([1, 0]), np.array([2.0, 0.0])):
        want = (m == other)
        if other.dtype.kind == "f":
            got = VectorBool([True, False]) == Vector(other.tolist())
        else:
            got = VectorBool([True, False]) == VectorInt(other.tolist())
        assert np.asarray(got).tolist() == want.tolist()


def test_mask_ordering_bool_domain():
    a = VectorBool([True, False])
    b = VectorBool([True, True])
    assert (a < b).tolist() == [False, True]   # False < True
    assert (a <= b).tolist() == [True, True]
    assert (b > a).tolist() == [False, True]
    assert (a == VectorBool([True, False])).all() is True


def test_mask_eq_mismatch_and_junk():
    m = VectorBool([True, False])
    with pytest.raises(ValueError):
        m == VectorBool([True])
    with pytest.raises(TypeError):
        m == "x"


# ── logic operations ───────────────────────────────────────────────────────


def test_logic_vectorbool():
    a = VectorBool([True, False, True, False])
    b = VectorBool([True, True, False, False])
    assert (a & b).tolist() == [True, False, False, False]
    assert (a | b).tolist() == [True, True, True, False]
    assert (a ^ b).tolist() == [False, True, True, False]
    assert (~a).tolist() == [False, True, False, True]
    assert isinstance(a & b, VectorBool)


def test_logic_scalar_truth_table():
    m = VectorBool([True, False])
    assert (m & True).tolist() == [True, False]
    assert (m & False).tolist() == [False, False]
    assert (m | True).tolist() == [True, True]
    assert (m | False).tolist() == [True, False]
    assert (m ^ True).tolist() == [False, True]
    assert (m ^ False).tolist() == [True, False]
    # reflected forms
    assert (True & m).tolist() == [True, False]
    assert (False | m).tolist() == [True, False]
    assert (True ^ m).tolist() == [False, True]


def test_logic_with_list_np_and_numeric_mask():
    m = VectorBool([True, False, True])
    assert (m & [True, True, False]).tolist() == [True, False, False]
    assert (m | np.array([False, True, False])).tolist() == [True, True, True]
    # numeric vectors: non-zero = True (filter convention)
    assert (m & Vector([1.0, 0.0, 2.0])).tolist() == [True, False, True]
    assert (m | VectorInt([0, 5, 0])).tolist() == [True, True, True]
    assert (m & 1).tolist() == [True, False, True]
    assert (m | 0).tolist() == [True, False, True]


def test_logic_mismatch_and_junk():
    m = VectorBool([True, False])
    with pytest.raises(ValueError):
        m & VectorBool([True])
    with pytest.raises(TypeError):
        m & "x"


def test_inplace_logic():
    m = VectorBool([True, False, True])
    n = VectorBool([True, True, False])
    m &= n
    assert m.tolist() == [True, False, False]
    m |= n
    assert m.tolist() == [True, True, False]
    m ^= n
    assert m.tolist() == [False, False, False]
    # self ops
    m2 = VectorBool([True, False])
    m2 &= m2
    assert m2.tolist() == [True, False]
    m2 ^= m2
    assert m2.tolist() == [False, False]
    m3 = VectorBool([True, False])
    m3 ^= True
    assert m3.tolist() == [False, True]
    m3 &= False
    assert m3.tolist() == [False, False]
    m3 |= True
    assert m3.tolist() == [True, True]


def test_inplace_result_is_same_object():
    m = VectorBool([True, False])
    n = VectorBool([False, True])
    m &= n
    assert isinstance(m, VectorBool)
    assert m.tolist() == [False, False]


# ── numpy interop ──────────────────────────────────────────────────────────


def test_array_protocol():
    m = VectorBool([True, False, True])
    a = np.asarray(m)
    assert a.dtype == np.bool_
    assert a.tolist() == [True, False, True]
    b = np.array(m)
    assert b.dtype == np.bool_
    c = np.asarray(m, dtype=np.uint8)
    assert c.tolist() == [1, 0, 1]


def test_np_array_equal_works_on_masks():
    v = Vector([1.0, 2.0, 3.0])
    assert np.array_equal(v > 2, [False, False, True])
    assert np.array_equal(v == 2.0, [False, True, False])


# ── family integration (phase-0 paths keep working) ────────────────────────


def test_filter_by_mask_accepts_comparison_result():
    v = Vector([1.0, 2.0, 3.0, 4.0])
    got = v.filter_by_mask(v > 2.5)
    assert got.tolist() == [3.0, 4.0]


def test_mask_length_is_bits_not_bytes():
    v = Vector(np.arange(100_000, dtype=np.float64).tolist())
    m = v > 50_000.0
    assert len(m) == 100_000
    assert m.count() == 49_999
