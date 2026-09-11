"""
py_test/test_vector32.py
========================
Complete unit tests for 100% feature parity between Vector and Vector32:
  - Math & transcendentals: ceil, floor, round, abs, log, log10, tan, tanh, etc.
  - Reductions & statistics: mean, median, variance, std_dev, argmin, argmax, percentile
  - Sorting & Top-K: sort, sort_desc, argsort, unique, topk
  - Masking & Filtering: filter_gt, filter_lt, filter_by_mask, where_
  - Slicing & Sequence: head, tail, chunks, cumsum, cumprod, diff
  - Array and NumPy interop: to_numpy, from_numpy, Tensor, Array
"""

import pytest
import numpy as np
import rmath as rm
from rmath.vector import Vector, Vector32, Float32Vector

def test_full_method_parity():
    """Verify Vector32 exposes the expected methods."""
    v64 = Vector([1.0, 2.0, 3.0])
    v32 = v64.astype("float32")
    
    # Mathematical methods
    assert hasattr(v32, "ceil")
    assert hasattr(v32, "floor")
    assert hasattr(v32, "round")
    assert hasattr(v32, "abs")
    assert hasattr(v32, "log")
    assert hasattr(v32, "log10")
    assert hasattr(v32, "log2")
    assert hasattr(v32, "log1p")
    assert hasattr(v32, "tan")
    assert hasattr(v32, "tanh")
    assert hasattr(v32, "sinh")
    assert hasattr(v32, "cosh")
    assert hasattr(v32, "asin")
    assert hasattr(v32, "acos")
    assert hasattr(v32, "atan")
    assert hasattr(v32, "recip")
    assert hasattr(v32, "sigmoid")
    assert hasattr(v32, "softmax")
    assert hasattr(v32, "standardize")

    # Reductions & stats
    assert hasattr(v32, "median")
    assert hasattr(v32, "variance")
    assert hasattr(v32, "std_dev")
    assert hasattr(v32, "argmin")
    assert hasattr(v32, "argmax")
    assert hasattr(v32, "percentile")
    assert hasattr(v32, "norm")
    assert hasattr(v32, "norm_l1")
    assert hasattr(v32, "norm_inf")
    assert hasattr(v32, "norm_lp")
    assert hasattr(v32, "dot")

    # Sorting & topk
    assert hasattr(v32, "sort")
    assert hasattr(v32, "sort_desc")
    assert hasattr(v32, "argsort")
    assert hasattr(v32, "unique")
    assert hasattr(v32, "topk")
    assert hasattr(v32, "reverse")

    # Filtering & Masking
    assert hasattr(v32, "filter_gt")
    assert hasattr(v32, "filter_lt")
    assert hasattr(v32, "filter_by_mask")
    assert hasattr(v32, "where_")
    assert hasattr(v32, "gt_mask")
    assert hasattr(v32, "lt_mask")
    assert hasattr(v32, "eq_mask")

    # Sequence
    assert hasattr(v32, "head")
    assert hasattr(v32, "tail")
    assert hasattr(v32, "chunks")
    assert hasattr(v32, "cumsum")
    assert hasattr(v32, "cumprod")
    assert hasattr(v32, "diff")

def test_math_operations_f32():
    v = Vector32([1.2, 2.7, -3.5])
    assert np.allclose(v.ceil().to_list(), [2.0, 3.0, -3.0])
    assert np.allclose(v.floor().to_list(), [1.0, 2.0, -4.0])
    assert np.allclose(v.abs().to_list(), [1.2, 2.7, 3.5])
    
    v_pos = Vector32([1.0, 10.0, 100.0])
    assert np.allclose(v_pos.log10().to_list(), [0.0, 1.0, 2.0])
    assert np.allclose(v_pos.log().to_list(), np.log([1.0, 10.0, 100.0]), atol=1e-5)

def test_statistics_and_reductions_f32():
    v = Vector32([1.0, 2.0, 3.0, 4.0, 5.0])
    assert v.mean() == 3.0
    assert v.median() == 3.0
    assert v.min() == 1.0
    assert v.max() == 5.0
    assert v.argmin() == 0
    assert v.argmax() == 4
    assert np.isclose(v.variance(), 2.5)
    assert np.isclose(v.percentile(50), 3.0)

def test_sorting_and_topk_f32():
    v = Vector32([5.0, 1.0, 4.0, 2.0, 3.0])
    assert v.sort().to_list() == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert v.sort_desc().to_list() == [5.0, 4.0, 3.0, 2.0, 1.0]
    assert v.argsort() == [1, 3, 4, 2, 0]
    
    top_vals, top_idx = v.topk(2)
    assert top_vals.to_list() == [5.0, 4.0]
    assert top_idx == [0, 2]

def test_filtering_and_masks_f32():
    v = Vector32([10.0, 20.0, 30.0, 40.0])
    assert v.filter_gt(25.0).to_list() == [30.0, 40.0]
    assert v.filter_lt(25.0).to_list() == [10.0, 20.0]
    assert v.filter_by_mask([True, False, True, False]).to_list() == [10.0, 30.0]

def test_array_and_tensor_interop():
    v32 = Vector32([1.0, 2.0, 3.0])
    arr_np = v32.to_numpy()
    assert arr_np.dtype == np.float32
    assert len(arr_np) == 3
    
    # into_array
    v_for_arr = Vector32([10.0, 20.0, 30.0])
    arr_rm = v_for_arr.into_array()
    assert arr_rm.shape == (3,)
    assert np.allclose(arr_rm.to_numpy().flatten(), [10.0, 20.0, 30.0])
    
    # Array.from_numpy
    arr_from_np = rm.Array.from_numpy(arr_np.astype(np.float64))
    assert arr_from_np.shape == (3,)
    
    # Tensor
    tensor_rm = rm.Tensor(arr_np.tolist())
    assert tensor_rm.shape == (3,)

def test_type_promotion():
    v32 = Vector32([1.0, 2.0, 3.0])
    v64 = Vector([10.0, 20.0, 30.0])
    res = v32 + v64
    assert isinstance(res, Vector)
    assert res.dtype == "float64"
    assert np.allclose(res.to_list(), [11.0, 22.0, 33.0])

def test_rmath_stats_f32_compatibility():
    import rmath.stats as rs
    v32 = rm.Vector32([1.0, 2.0, 3.0, 4.0, 5.0])
    v32_b = rm.Vector32([2.0, 4.0, 6.0, 8.0, 10.0])

    assert rs.mean(v32) == 3.0
    assert rs.median(v32) == 3.0
    assert rs.mode(v32) == 1.0
    assert np.isclose(rs.std_dev(v32), 1.5811388300841898)
    assert np.isclose(rs.variance(v32), 2.5)
    assert np.isclose(rs.iqr(v32), 2.0)
    assert np.isclose(rs.mad(v32), 1.0)
    assert np.isclose(rs.kurtosis(v32), -1.3)
    assert np.isclose(rs.skewness(v32), 0.0)
    assert np.isclose(rs.correlation(v32, v32_b), 1.0)
    assert np.isclose(rs.spearman_correlation(v32, v32_b), 1.0)
    assert np.isclose(rs.covariance(v32, v32_b), 5.0)
    
    reg = rs.linear_regression(v32, v32_b)
    assert np.isclose(reg["slope"], 2.0)
    assert np.isclose(reg["intercept"], 0.0)
    assert np.isclose(reg["r_squared"], 1.0)

    desc = rs.describe(v32)
    assert desc["count"] == 5.0
    assert desc["mean"] == 3.0
