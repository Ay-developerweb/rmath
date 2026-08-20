"""
py_test/test_inplace_ops.py
===========================
Unit tests for Pillar 1: In-Place Mutation & Output Buffering in rmath.vector.
"""

import pytest
import math
from rmath.vector import Vector
import rmath.vector as rv

def test_inplace_add_scalar():
    v = Vector([1.0, 2.0, 3.0])
    res = v.add_(5.0)
    assert res is v
    assert list(v) == [6.0, 7.0, 8.0]

def test_inplace_add_vector():
    v1 = Vector([1.0, 2.0, 3.0])
    v2 = Vector([10.0, 20.0, 30.0])
    res = v1.add_(v2)
    assert res is v1
    assert list(v1) == [11.0, 22.0, 33.0]
    assert list(v2) == [10.0, 20.0, 30.0]

def test_inplace_sub():
    v = Vector([10.0, 20.0, 30.0])
    v.sub_(5.0)
    assert list(v) == [5.0, 15.0, 25.0]
    
    v2 = Vector([1.0, 2.0, 3.0])
    v.sub_(v2)
    assert list(v) == [4.0, 13.0, 22.0]

def test_inplace_mul():
    v = Vector([2.0, 3.0, 4.0])
    v.mul_(3.0)
    assert list(v) == [6.0, 9.0, 12.0]
    
    v2 = Vector([2.0, 0.5, 3.0])
    v.mul_(v2)
    assert list(v) == [12.0, 4.5, 36.0]

def test_inplace_div():
    v = Vector([10.0, 20.0, 30.0])
    v.div_(2.0)
    assert list(v) == [5.0, 10.0, 15.0]

def test_inplace_dunders():
    v = Vector([1.0, 2.0, 3.0])
    v += 10.0
    assert list(v) == [11.0, 12.0, 13.0]
    
    v2 = Vector([1.0, 2.0, 3.0])
    v += v2
    assert list(v) == [12.0, 14.0, 16.0]
    
    v -= 2.0
    assert list(v) == [10.0, 12.0, 14.0]
    
    v *= 2.0
    assert list(v) == [20.0, 24.0, 28.0]
    
    v /= 4.0
    assert list(v) == [5.0, 6.0, 7.0]

def test_inplace_transforms():
    v = Vector([0.0, math.pi / 2.0, math.pi])
    v.sin_()
    assert abs(v[0] - 0.0) < 1e-6
    assert abs(v[1] - 1.0) < 1e-6
    assert abs(v[2] - 0.0) < 1e-6
    
    v2 = Vector([4.0, 9.0, 16.0])
    v2.sqrt_()
    assert list(v2) == [2.0, 3.0, 4.0]
    
    v3 = Vector([-10.0, 5.0, 20.0])
    v3.clamp_(0.0, 10.0)
    assert list(v3) == [0.0, 5.0, 10.0]

def test_inplace_chaining():
    v = Vector([1.0, 2.0, 3.0])
    other = Vector([10.0, 10.0, 10.0])
    res = v.mul_(2.0).add_(other).sub_(1.0)
    assert res is v
    assert list(v) == [11.0, 13.0, 15.0]

def test_inplace_large_vector():
    N = 100_000
    v = Vector.ones(N)
    v2 = Vector.ones(N)
    v.mul_(3.0).add_(v2)
    assert v[0] == 4.0
    assert v[N - 1] == 4.0
    assert v.sum() == 400_000.0
