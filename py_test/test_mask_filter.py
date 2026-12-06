"""
py_test/test_mask_filter.py
===========================
Unit tests for Pillar 5: Vectorized and Branchless Mask Filtering in rmath.vector.
"""

import pytest
import numpy as np
from rmath.vector import Vector

def test_filter_by_mask_vector():
    v = Vector([10.0, 20.0, 30.0, 40.0, 50.0])
    mask = v.gt_mask(25.0)
    filtered = v.filter_by_mask(mask)
    assert list(filtered) == [30.0, 40.0, 50.0]

def test_filter_by_mask_numpy_bool():
    v = Vector([1.0, 2.0, 3.0, 4.0, 5.0])
    np_mask = np.array([True, False, True, False, True], dtype=bool)
    filtered = v.filter_by_mask(np_mask)
    assert list(filtered) == [1.0, 3.0, 5.0]

def test_filter_by_mask_python_list():
    v = Vector([100.0, 200.0, 300.0])
    filtered = v.filter_by_mask([False, True, False])
    assert list(filtered) == [200.0]

def test_filter_gt_and_lt():
    v = Vector([5.0, 15.0, 25.0, 35.0, 45.0])
    assert list(v.filter_gt(20.0)) == [25.0, 35.0, 45.0]
    assert list(v.filter_lt(20.0)) == [5.0, 15.0]

def test_where():
    v1 = Vector([1.0, 2.0, 3.0, 4.0])
    v2 = Vector([10.0, 20.0, 30.0, 40.0])
    mask = [True, False, True, False]
    res = v1.where_(mask, v2)
    assert list(res) == [1.0, 20.0, 3.0, 40.0]

def test_large_mask_filter():
    N = 100_000
    np.random.seed(42)
    arr = np.random.randn(N)
    v = Vector.from_numpy(arr)
    np_mask = arr > 0.0
    v_mask = v.gt_mask(0.0)
    
    res_rm = v.filter_by_mask(v_mask).to_numpy()
    res_np = arr[np_mask]
    assert np.allclose(res_rm, res_np)
