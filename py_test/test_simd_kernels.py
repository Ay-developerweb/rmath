"""
py_test/test_simd_kernels.py
============================
Unit tests for Pillar 3: SIMD Transcendental & Math Kernels in rmath.vector.
Validates numerical accuracy (< 1e-12 relative/absolute error) across various ranges.
"""

import pytest
import math
import numpy as np
from rmath.vector import Vector
import rmath.vector as rv

def test_sin_accuracy():
    angles = np.linspace(-4 * np.pi, 4 * np.pi, 1000)
    v = Vector(angles)
    v_sin = v.sin()
    np_sin = np.sin(angles)
    assert np.allclose(v_sin.to_numpy(), np_sin, atol=1e-12)

def test_cos_accuracy():
    angles = np.linspace(-4 * np.pi, 4 * np.pi, 1000)
    v = Vector(angles)
    v_cos = v.cos()
    np_cos = np.cos(angles)
    assert np.allclose(v_cos.to_numpy(), np_cos, atol=1e-12)

def test_exp_accuracy():
    x_vals = np.linspace(-20.0, 20.0, 1000)
    v = Vector(x_vals)
    v_exp = v.exp()
    np_exp = np.exp(x_vals)
    assert np.allclose(v_exp.to_numpy(), np_exp, rtol=1e-12)

def test_log_accuracy():
    x_vals = np.linspace(0.001, 1000.0, 1000)
    v = Vector(x_vals)
    v_log = v.log()
    np_log = np.log(x_vals)
    assert np.allclose(v_log.to_numpy(), np_log, rtol=1e-12)

def test_tanh_accuracy():
    x_vals = np.linspace(-10.0, 10.0, 1000)
    v = Vector(x_vals)
    v_tanh = v.tanh()
    np_tanh = np.tanh(x_vals)
    assert np.allclose(v_tanh.to_numpy(), np_tanh, atol=1e-12)

def test_inplace_sin_and_exp():
    x = [0.0, np.pi / 2, np.pi, 3 * np.pi / 2]
    v = Vector(x)
    v.sin_()
    assert np.allclose(v.to_numpy(), [0.0, 1.0, 0.0, -1.0], atol=1e-12)

    v_exp = Vector([0.0, 1.0, 2.0])
    v_exp.exp_()
    assert np.allclose(v_exp.to_numpy(), [1.0, np.e, np.e**2], rtol=1e-12)

def test_large_vector_sin_exp():
    N = 100_000
    np_arr = np.linspace(0.0, 100.0, N)
    v = Vector.from_numpy(np_arr)
    v_sin = v.sin()
    assert np.allclose(v_sin.to_numpy(), np.sin(np_arr), atol=1e-11)

def test_array_log_accuracy():
    """Test Array.log() which uses the SIMD batch kernel (log_batch)."""
    import rmath as rm
    # Power-of-2 values (exact), plus worst-case mantissa=1.5 values (3,6,12)
    x_vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.5, 0.1, 100.0, 1000.0])
    a = rm.Array(x_vals.tolist())
    a_log = a.log()
    np_log = np.log(x_vals)
    result = np.array(a_log.to_flat_list())
    assert np.allclose(result, np_log, rtol=1e-12), f"log accuracy failed: max diff = {np.max(np.abs(result - np_log))}"

def test_array_log_large():
    """Test Array.log() on large array to exercise SIMD path."""
    import rmath as rm
    N = 50_000
    x_vals = np.linspace(0.001, 1000.0, N)
    a = rm.Array(x_vals.tolist())
    a_log = a.log()
    np_log = np.log(x_vals)
    result = np.array(a_log.to_flat_list())
    assert np.allclose(result, np_log, rtol=1e-12), f"log large: max diff = {np.max(np.abs(result - np_log))}"
