"""Phase-2 tests: boolean indexing (gather/scatter) and mask-driven
filter/select across all four vector classes."""

import numpy as np
import pytest

from rmath.vector import (
    Vector,
    Vector32,
    VectorBool,
    VectorInt,
    VectorInt32,
)

# ── gather: v[mask] ────────────────────────────────────────────────────────


def test_vector_gather_vb():
    v = Vector([1.0, 2.0, 3.0, 4.0])
    assert v[v > 2.5].tolist() == [3.0, 4.0]
    assert v[VectorBool([True, False, True, False])].tolist() == [1.0, 3.0]
    assert v[VectorBool([False] * 4)].tolist() == []


def test_vector_gather_list_and_np():
    v = Vector([1.0, 2.0, 3.0, 4.0])
    assert v[[True, False, True, False]].tolist() == [1.0, 3.0]
    assert v[np.array([False, True, False, True])].tolist() == [2.0, 4.0]


def test_vector_gather_keeps_int_slice():
    v = Vector([1.0, 2.0, 3.0, 4.0])
    assert v[0] == 1.0
    assert v[-1] == 4.0
    assert v[1:3].tolist() == [2.0, 3.0]
    with pytest.raises(IndexError):
        v[4]
    with pytest.raises(TypeError):
        v[1.5]
    with pytest.raises(TypeError):
        v["x"]
    with pytest.raises(ValueError):
        v[VectorBool([True])]


def test_vector32_gather_all_forms():
    v = Vector32([10.0, 20.0, 30.0, 40.0])
    assert v[1] == 20.0
    assert v[-2] == 30.0
    assert v[1:3].to_list() == [20.0, 30.0]          # slice parity (new)
    assert v[v > 25.0].to_list() == [30.0, 40.0]
    assert v[[True, False, False, True]].to_list() == [10.0, 40.0]
    with pytest.raises(TypeError):
        v["x"]


def test_vectorint_gather_all_forms():
    vi = VectorInt([1, 2, 3, 4])
    assert vi[0] == 1
    assert vi[1:3].tolist() == [2, 3]
    assert vi[vi > 2].tolist() == [3, 4]
    assert vi[np.array([True, False, True, False])].tolist() == [1, 3]
    vi32 = VectorInt32([1, 2, 3, 4])
    assert vi32[vi32 > 2].tolist() == [3, 4]
    assert vi32[[False, True, False, True]].tolist() == [2, 4]


def test_gather_mask_length_mismatch():
    v = Vector([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        v[VectorBool([True, False])]
    with pytest.raises(ValueError):
        v[[True, False]]


# ── scatter: v[mask] = x ───────────────────────────────────────────────────


def test_vector_scatter_vb():
    v = Vector([1.0, 2.0, 3.0, 4.0])
    v[v > 2.5] = 0.0
    assert v.tolist() == [1.0, 2.0, 0.0, 0.0]


def test_vector_scatter_list_np_int():
    v = Vector([1.0, 2.0, 3.0, 4.0])
    v[[True, False, True, False]] = 9.0
    assert v.tolist() == [9.0, 2.0, 9.0, 4.0]
    v[np.array([False, True, False, True])] = 7
    assert v.tolist() == [9.0, 7.0, 9.0, 7.0]
    v[0] = -1.5
    assert v[0] == -1.5
    v[-1] = 0.0
    assert v[3] == 0.0


def test_vector_scatter_requires_num_value():
    v = Vector([1.0, 2.0])
    with pytest.raises(TypeError):
        v[0] = "x"
    with pytest.raises(ValueError):
        v[VectorBool([True])] = 1.0
    with pytest.raises(TypeError):
        v["x"] = 1.0


def test_vector32_scatter():
    v = Vector32([1.0, 2.0, 3.0, 4.0])
    v[v > 2.5] = 0.0
    assert v.to_list() == [1.0, 2.0, 0.0, 0.0]
    v[[True, False, False, False]] = 5.0
    assert v[0] == 5.0
    v[1] = 2.5
    assert v[1] == 2.5


def test_int_scatter():
    vi = VectorInt([1, 2, 3, 4])
    vi[vi > 2] = 0
    assert vi.tolist() == [1, 2, 0, 0]
    vi[[False, True, False, False]] = 7
    assert vi.tolist() == [1, 7, 0, 0]
    vi[0] = 42
    assert vi[0] == 42

    vi32 = VectorInt32([1, 2, 3, 4])
    vi32[vi32 > 2] = 0
    assert vi32.tolist() == [1, 2, 0, 0]
    vi32[np.array([True, False, False, False])] = 9
    assert vi32[0] == 9
    vi32[3] = 11
    assert vi32[3] == 11


# ── filter_by_mask with VectorBool / np across classes ─────────────────────


def test_filter_by_mask_vb_int_classes():
    vi = VectorInt([1, 2, 3, 4, 5])
    assert vi.filter_by_mask(vi > 3).tolist() == [4, 5]
    assert vi.filter_by_mask(np.array([True, False, True, False, True])).tolist() == [1, 3, 5]
    assert vi.filter_by_mask([False, True, False, True, False]).tolist() == [2, 4]

    vi32 = VectorInt32([1, 2, 3, 4, 5])
    assert vi32.filter_by_mask(vi32 > 3).tolist() == [4, 5]
    with pytest.raises(ValueError):
        vi.filter_by_mask(VectorBool([True, False]))
    with pytest.raises(ValueError):
        vi.filter_by_mask([True, False])


def test_filter_by_mask_vb_vector32():
    v = Vector32([10.0, 20.0, 30.0])
    assert v.filter_by_mask(v > 15.0).to_list() == [20.0, 30.0]
    assert v.filter_by_mask(np.array([True, True, False])).to_list() == [10.0, 20.0]


def test_filter_by_mask_vb_big_parallel():
    # crosses the 250k rayon threshold
    n = 300_000
    x = np.arange(n, dtype=np.float64)
    v = Vector(x.tolist())
    m = v > (n * 0.6)
    got = v.filter_by_mask(m).to_numpy()
    want = x[x > n * 0.6]
    assert got.size == want.size
    assert np.allclose(got, want)


# ── where_ with VectorBool across classes ──────────────────────────────────


def test_where_vectorbool():
    a, b = Vector([1.0, 2.0, 3.0, 4.0]), Vector([9.0, 9.0, 9.0, 9.0])
    m = a > 2.5
    assert a.where_(m, b).tolist() == [9.0, 9.0, 3.0, 4.0]
    assert a.where_(np.array([True, False, True, False]), b).tolist() == [1.0, 9.0, 3.0, 9.0]
    with pytest.raises(ValueError):
        a.where_(VectorBool([True]), b)


def test_where_vectorbool_int_classes():
    ai, bi = VectorInt([1, 2, 3]), VectorInt([0, 0, 0])
    assert ai.where_(ai > 1, bi).tolist() == [0, 2, 3]
    a32, b32 = VectorInt32([1, 2, 3]), VectorInt32([0, 0, 0])
    assert a32.where_(a32 > 1, b32).tolist() == [0, 2, 3]


def test_where_vectorbool_parallel():
    n = 300_000
    rng = np.random.default_rng(7)
    x = rng.normal(size=n)
    y = rng.normal(size=n)
    a, b = Vector(x.tolist()), Vector(y.tolist())
    got = a.where_(a > 0.0, b).to_numpy()
    want = np.where(x > 0.0, x, y)
    assert np.allclose(got, want)


# ── chain: compare + boolean index in one expression ──────────────────────


def test_bool_index_chain():
    v = Vector(np.random.default_rng(1).normal(size=1000).tolist())
    n = np.asarray(v)
    assert np.allclose(np.asarray(v[v > 0.0]), n[n > 0.0])
    v2 = Vector(v.tolist())
    v2[v2 < 0.0] = 0.0
    n2 = n.copy()
    n2[n2 < 0.0] = 0.0
    assert np.allclose(np.asarray(v2), n2)
