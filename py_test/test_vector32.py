"""
py_test/test_vector32.py
========================
Unit tests for Pillar 6: Multi-Precision Float Engine (Vector32 & Float32Vector).
"""

import pytest
import numpy as np
from rmath.vector import Vector, Vector32, Float32Vector

def test_vector32_init_list():
    v = Vector32([1.5, 2.5, 3.5])
    assert len(v) == 3
    assert v.dtype == "float32"
    assert np.allclose(v.to_list(), [1.5, 2.5, 3.5])

def test_vector32_alias():
    v = Float32Vector([10.0, 20.0])
    assert isinstance(v, Vector32)
    assert v.dtype == "float32"

def test_vector32_from_numpy():
    arr32 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    v = Vector32.from_numpy(arr32)
    assert len(v) == 4
    assert np.allclose(v.to_numpy(), arr32)

def test_vector32_arithmetic():
    v1 = Vector32([1.0, 2.0, 3.0])
    v2 = Vector32([10.0, 20.0, 30.0])
    
    v_add = v1 + v2
    assert np.allclose(v_add.to_list(), [11.0, 22.0, 33.0])
    
    v_mul = v1 * 3.0
    assert np.allclose(v_mul.to_list(), [3.0, 6.0, 9.0])
    
    assert np.allclose(v1.sum(), 6.0)
    assert np.allclose(v1.mean(), 2.0)
    assert np.allclose(v1.dot(v2), 140.0)

def test_vector32_inplace_ops():
    v = Vector32([1.0, 2.0, 3.0])
    v.add_(5.0)
    assert np.allclose(v.to_list(), [6.0, 7.0, 8.0])
    
    v.mul_(2.0)
    assert np.allclose(v.to_list(), [12.0, 14.0, 16.0])

def test_vector32_math_kernels():
    x = [0.0, 0.5, 1.0, 2.0]
    v = Vector32(x)
    
    assert np.allclose(v.sin().to_numpy(), np.sin(x, dtype=np.float32), atol=1e-6)
    assert np.allclose(v.cos().to_numpy(), np.cos(x, dtype=np.float32), atol=1e-6)
    assert np.allclose(v.exp().to_numpy(), np.exp(x, dtype=np.float32), atol=1e-5)
    assert np.allclose(v.sqrt().to_numpy(), np.sqrt(x, dtype=np.float32), atol=1e-6)

def test_vector32_sorting():
    v = Vector32([50.0, 10.0, 40.0, 20.0, 30.0])
    assert v.sort().to_list() == [10.0, 20.0, 30.0, 40.0, 50.0]
    assert v.sort_desc().to_list() == [50.0, 40.0, 30.0, 20.0, 10.0]
    
    v_dup = Vector32([3.0, 1.0, 3.0, 2.0, 1.0])
    assert v_dup.unique().to_list() == [1.0, 2.0, 3.0]

def test_precision_casting():
    v64 = Vector([1.0, 2.0, 3.0])
    assert v64.dtype == "float64"
    
    v32 = v64.to_f32()
    assert isinstance(v32, Vector32)
    assert v32.dtype == "float32"
    
    v64_back = v32.astype("float64")
    assert isinstance(v64_back, Vector)
    assert v64_back.dtype == "float64"
    assert np.allclose(v64_back.to_numpy(), [1.0, 2.0, 3.0])
    
    v32_from_ctor = Vector32(v64)
    assert isinstance(v32_from_ctor, Vector32)
    assert v32_from_ctor.dtype == "float32"
