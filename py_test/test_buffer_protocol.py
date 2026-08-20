"""
py_test/test_buffer_protocol.py
===============================
Unit tests for Pillar 2: Zero-Copy Python Buffer Protocol & NumPy Bridge in rmath.vector.
"""

import pytest
import numpy as np
from rmath.vector import Vector
import rmath.vector as rv

def test_from_numpy_1d():
    np_arr = np.array([1.0, 2.5, 3.75, 4.125], dtype=np.float64)
    v = Vector.from_numpy(np_arr)
    assert len(v) == 4
    assert list(v) == [1.0, 2.5, 3.75, 4.125]

def test_constructor_with_numpy():
    np_arr = np.arange(100, dtype=np.float64)
    v = Vector(np_arr)
    assert len(v) == 100
    assert v.sum() == float(np_arr.sum())

def test_from_numpy_large():
    N = 100_000
    np_arr = np.linspace(0.0, 1000.0, N, dtype=np.float64)
    v = Vector.from_numpy(np_arr)
    assert len(v) == N
    assert abs(v[0] - 0.0) < 1e-9
    assert abs(v[N - 1] - 1000.0) < 1e-9

def test_to_numpy():
    v = Vector([10.0, 20.0, 30.0, 40.0])
    np_out = v.to_numpy()
    assert isinstance(np_out, np.ndarray)
    assert np_out.dtype == np.float64
    assert np_out.shape == (4,)
    assert np.allclose(np_out, [10.0, 20.0, 30.0, 40.0])

def test_np_asarray_integration():
    v = Vector.arange(50)
    np_out = np.asarray(v)
    assert isinstance(np_out, np.ndarray)
    assert np_out.shape == (50,)
    assert np_out.sum() == float(v.sum())

def test_np_array_integration():
    v = Vector([1.0, 2.0, 3.0])
    np_out = np.array(v, dtype=np.float32)
    assert np_out.dtype == np.float32
    assert np_out.shape == (3,)
    assert np.allclose(np_out, [1.0, 2.0, 3.0])

def test_rv_from_numpy_free_fn():
    np_arr = np.array([4.0, 5.0, 6.0], dtype=np.float64)
    v = rv.from_numpy(np_arr)
    assert list(v) == [4.0, 5.0, 6.0]
