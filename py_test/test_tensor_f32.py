"""
test_tensor_f32.py
------------------
Validates Tensor float32 (f32) multi-precision autograd:
  - Tensor creation with f32 / astype("float32")
  - Autograd backward pass in f32
  - Mixed-type arithmetic: Tensor + Array, Tensor + Vector, Tensor + Vector32
"""

import sys
import pytest
import rmath as rm
import rmath.array as ra


class TestTensorF32:
    def test_tensor_f32_dtype(self):
        t = ra.Tensor([1.0, 2.0, 3.0], dtype="float32")
        assert t.dtype == "float32"

    def test_tensor_astype_f32(self):
        t = ra.Tensor([1.0, 2.0, 3.0])
        t32 = t.astype("float32")
        assert t32.dtype == "float32"

    def test_tensor_to_f32_and_to_f64(self):
        t = ra.Tensor([1.0, 2.0]).to_f32()
        assert t.dtype == "float32"
        t64 = t.to_f64()
        assert t64.dtype == "float64"

    def test_tensor_f32_autograd_simple(self):
        x = ra.Tensor([2.0, 3.0], requires_grad=True, dtype="float32")
        y = x * 3.0 + 1.0
        z = y.sum()
        z.backward()
        assert x.grad is not None
        assert abs(x.grad[0] - 3.0) < 1e-4
        assert abs(x.grad[1] - 3.0) < 1e-4

    def test_tensor_from_vector32(self):
        v32 = rm.Vector32([1.0, 2.0, 3.0])
        t = ra.Tensor(v32)
        assert t.dtype == "float32"
        assert t.shape == (3,)

    def test_tensor_mixed_add_vector32(self):
        t = ra.Tensor([1.0, 2.0, 3.0], dtype="float32")
        v32 = rm.Vector32([10.0, 20.0, 30.0])
        res = t + v32
        assert abs(res.data[0] - 11.0) < 1e-4
        assert abs(res.data[2] - 33.0) < 1e-4

    def test_tensor_mixed_add_array_f32(self):
        t = ra.Tensor([1.0, 2.0], dtype="float32")
        a = ra.Array([10.0, 20.0]).astype("float32")
        res = t + a
        assert abs(res.data[0] - 11.0) < 1e-4


if __name__ == "__main__":
    import subprocess
    result = subprocess.run(
        [sys.executable, "-m", "pytest", __file__, "-v", "--tb=short"],
        capture_output=False
    )
    sys.exit(result.returncode)
