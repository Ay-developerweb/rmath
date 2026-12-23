"""Mask consumers accept every mask type; small API aliases (issues #77-#80)."""
import pytest
import rmath as rm
import rmath.vector as rv

V = [1.0, 2.0, 3.0, 4.0, 5.0]


def test_filter_by_masks_accepts_vectorbool():
    v = rm.Vector(V)
    b1 = v.gt_mask(1.0).astype("bool")
    b2 = v.lt_mask(5.0).astype("bool")
    assert v.filter_by_masks([b1, b2]).to_list() == [2.0, 3.0, 4.0]


def test_filter_by_masks_any_mix():
    v = rm.Vector(V)
    b = v.gt_mask(1.0).astype("bool")
    f = v.lt_mask(5.0)
    lst = [True, True, True, False, True]
    assert v.filter_by_masks([b, f, lst]).to_list() == [2.0, 3.0]


def test_filter_by_masks_wrong_length():
    v = rm.Vector(V)
    with pytest.raises(ValueError):
        v.filter_by_masks([[True, False]])


def test_filter_by_masks_large_matches_reference():
    n = 200_001
    v = rv.arange(0.0, float(n), 1.0).astype("f64")
    m1 = v.gt_mask(10.0)
    m2 = v.lt_mask(150_000.0).astype("bool")
    out = v.filter_by_masks([m1, m2]).to_list()
    assert out[0] == 11.0 and out[-1] == 149_999.0 and len(out) == 149_989


def test_filter_by_masks_vector32():
    v = rm.Vector32(V)
    m = v.gt_mask(2.0)
    assert v.filter_by_masks([m, [True, True, True, True, False]]).to_list() == [3.0, 4.0]


def test_where_accepts_float_mask():
    v = rm.Vector(V)
    zeros = rm.Vector([0.0] * 5)
    assert v.where_(v.gt_mask(3.0), zeros).to_list() == [0.0, 0.0, 0.0, 4.0, 5.0]
    assert v.where_(v.gt_mask(3.0).astype("bool"), zeros).to_list() == [0.0, 0.0, 0.0, 4.0, 5.0]


def test_where_float_mask_length_checked():
    v = rm.Vector(V)
    with pytest.raises(ValueError):
        v.where_(rm.Vector([1.0, 0.0]), rm.Vector([0.0] * 5))


def test_vectorbool_to_list_alias():
    vb = rm.VectorBool([True, False, True])
    assert vb.to_list() == vb.tolist() == [True, False, True]


def test_nbytes():
    assert rm.Vector(V).nbytes == 40
    assert rm.Vector32(V).nbytes == 20
    assert rv.arange(0, 5).nbytes == 40
    assert rm.VectorBool([True] * 1_000_000).nbytes == 125_000


def test_nonzero_on_float_mask():
    m = rm.Vector([0.0, 1.0, 0.0, 1.0])
    assert m.nonzero().to_list() == [1, 3]
    assert rm.Vector32([0.0, 2.0]).nonzero().to_list() == [1]


def test_astype_accepts_python_types():
    m = rm.Vector([0.0, 2.0, 0.0])
    assert m.astype(bool).to_list() == [False, True, False]
    assert type(m.astype(float)).__name__ == "Vector"
    assert type(m.astype(int)).__name__ == "VectorInt"
    assert m.astype("bool").to_list() == [False, True, False]


def test_astype_rejects_garbage():
    with pytest.raises((TypeError, ValueError)):
        rm.Vector([1.0]).astype(3)
    with pytest.raises(ValueError):
        rm.Vector([1.0]).astype("nope")
