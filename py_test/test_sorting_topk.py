"""
py_test/test_sorting_topk.py
============================
Unit tests for Pillar 4: Vectorized Sorting, Deduplication (unique), and Top-K Selection in rmath.vector.
"""

import pytest
import numpy as np
from rmath.vector import Vector
import rmath.vector as rv

def test_sort_ascending():
    data = [5.0, -2.0, 10.5, 0.0, -100.0, 3.14, 2.718]
    v = Vector(data)
    v_sorted = v.sort()
    assert list(v_sorted) == sorted(data)

def test_sort_descending():
    data = [5.0, -2.0, 10.5, 0.0, -100.0, 3.14, 2.718]
    v = Vector(data)
    v_desc = v.sort_desc()
    assert list(v_desc) == sorted(data, reverse=True)

def test_argsort():
    data = [50.0, 10.0, 40.0, 20.0, 30.0]
    v = Vector(data)
    idx = v.argsort()
    assert idx == [1, 3, 4, 2, 0]

def test_unique_sorted_default():
    data = [5.0, 1.0, 5.0, 2.0, 1.0, 3.0, 2.0, 5.0]
    v = Vector(data)
    u = v.unique()
    assert list(u) == [1.0, 2.0, 3.0, 5.0]

def test_unique_order_preserved():
    data = [5.0, 1.0, 5.0, 2.0, 1.0, 3.0]
    v = Vector(data)
    u = v.unique(sorted=False)
    assert list(u) == [5.0, 1.0, 2.0, 3.0]

def test_topk_largest():
    data = [10.0, 50.0, 20.0, 80.0, 30.0, 90.0, 40.0]
    v = Vector(data)
    vals, idxs = v.topk(3, largest=True)
    assert list(vals) == [90.0, 80.0, 50.0]
    assert list(idxs) == [5, 3, 1]

def test_topk_smallest():
    data = [10.0, 50.0, 20.0, 80.0, 30.0, 90.0, 40.0]
    v = Vector(data)
    vals, idxs = v.topk(3, largest=False)
    assert list(vals) == [10.0, 20.0, 30.0]
    assert list(idxs) == [0, 2, 4]

def test_large_sort_and_unique():
    N = 100_000
    np.random.seed(42)
    arr = np.random.randn(N)
    v = Vector.from_numpy(arr)
    v_sorted = v.sort()
    assert np.all(np.diff(v_sorted.to_numpy()) >= 0)

def test_array_sort_inplace_mutates_receiver():
    import rmath as rm

    a = rm.Array([[3.0, 1.0], [2.0, 0.0]])
    out = a.sort_inplace()
    assert out.shape == (4,)
    assert out.to_list() == [0.0, 1.0, 2.0, 3.0]
    # The receiver itself must be sorted now, not just the returned copy.
    assert a.shape == (4,)
    assert a.to_list() == [0.0, 1.0, 2.0, 3.0]
