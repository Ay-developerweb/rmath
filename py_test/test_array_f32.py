"""
test_array_f32.py
-----------------
Validates Array float32 (f32) multi-precision support:
  - Phase 1: construction / astype / dtype attribute
  - Phase 2: arithmetic ops (scalar + vector-broadcast) stay in f32
  - Phase 3: numpy interop (to_numpy / from_numpy dtype preservation)
  - Phase 4: Vector32 → Array handshake
  - Phase 5: N-D (1D, 2D, 3D, 4D) indexing / slicing
  - Phase 6: mixed-type promotion  (f32 array op f64 array → f64)
  - Phase 7: diagnostics / profile dtype-aware memory_bytes
"""

import sys
import pytest
import numpy as np
import rmath as rm
import rmath.array as ra


# ── helpers ─────────────────────────────────────────────────────────────────

def make_f32(*shape):
    """Create an f32 Array of given shape filled with incremental floats."""
    n = 1
    for s in shape:
        n *= s
    data = [float(i) * 0.5 for i in range(n)]
    # Flatten to 1D then reshape if needed
    a = ra.Array(data).astype("float32")
    if len(shape) > 1:
        a = a.reshape(list(shape))
    return a


def make_f64(*shape):
    n = 1
    for s in shape:
        n *= s
    data = [float(i) * 0.5 for i in range(n)]
    a = ra.Array(data)
    if len(shape) > 1:
        a = a.reshape(list(shape))
    return a


# ── Phase 1: Construction & astype ──────────────────────────────────────────

class TestConstruction:
    def test_astype_float32_sets_dtype(self):
        a = ra.Array([1.0, 2.0, 3.0]).astype("float32")
        assert a.dtype == "float32", f"Expected float32, got {a.dtype}"

    def test_astype_float64_roundtrip(self):
        a = ra.Array([1.0, 2.0, 3.0]).astype("float32")
        b = a.astype("float64")
        assert b.dtype == "float64"
        assert abs(b[0] - 1.0) < 1e-9

    def test_to_f32_helper(self):
        a = ra.Array([1.0, 2.0]).to_f32()
        assert a.dtype == "float32"

    def test_to_f64_helper(self):
        a = ra.Array([1.0, 2.0]).astype("float32").to_f64()
        assert a.dtype == "float64"

    def test_astype_idempotent_f32(self):
        a = ra.Array([1.0, 2.0]).astype("float32")
        b = a.astype("float32")
        assert b.dtype == "float32"

    def test_astype_idempotent_f64(self):
        a = ra.Array([1.0, 2.0])
        b = a.astype("float64")
        assert b.dtype == "float64"

    def test_astype_aliases(self):
        a = ra.Array([1.0, 2.0])
        assert a.astype("f32").dtype == "float32"
        assert a.astype("single").dtype == "float32"
        assert a.astype("f64").dtype == "float64"
        assert a.astype("double").dtype == "float64"
        assert a.astype("float").dtype == "float64"

    def test_astype_bad_dtype_raises(self):
        a = ra.Array([1.0])
        with pytest.raises(Exception):
            a.astype("int32")

    def test_from_vector32_constructor(self):
        v32 = rm.Vector32([1.0, 2.0, 3.0])
        a = ra.Array(v32)
        assert a.dtype == "float32"

    def test_from_vector32_constructor_with_dtype(self):
        v32 = rm.Vector32([1.0, 2.0, 3.0])
        a = ra.Array(v32, dtype="float64")
        assert a.dtype == "float64"

    def test_2d_f32_shape(self):
        a = make_f32(3, 4)
        assert a.shape == (3, 4)
        assert a.dtype == "float32"

    def test_3d_f32_shape(self):
        a = make_f32(2, 3, 4)
        assert a.shape == (2, 3, 4)
        assert a.dtype == "float32"


# ── Phase 2: Arithmetic stays in f32 ────────────────────────────────────────

class TestArithmetic:
    def test_scalar_add_preserves_f32(self):
        a = ra.Array([1.0, 2.0, 3.0]).astype("float32")
        b = a + 10.0
        assert b.dtype == "float32", f"Expected float32, got {b.dtype}"
        assert abs(b[0] - 11.0) < 1e-5

    def test_scalar_mul_preserves_f32(self):
        a = ra.Array([2.0, 4.0]).astype("float32")
        b = a * 3.0
        assert b.dtype == "float32"
        assert abs(b[1] - 12.0) < 1e-5

    def test_scalar_sub_preserves_f32(self):
        a = ra.Array([5.0, 10.0]).astype("float32")
        b = a - 2.5
        assert b.dtype == "float32"
        assert abs(b[0] - 2.5) < 1e-5

    def test_scalar_div_preserves_f32(self):
        a = ra.Array([6.0, 9.0]).astype("float32")
        b = a / 3.0
        assert b.dtype == "float32"
        assert abs(b[0] - 2.0) < 1e-5

    def test_f32_array_add_f32_array(self):
        a = ra.Array([1.0, 2.0]).astype("float32")
        b = ra.Array([3.0, 4.0]).astype("float32")
        c = a + b
        assert c.dtype == "float32"
        assert abs(c[0] - 4.0) < 1e-5

    def test_f32_array_mul_f32_array(self):
        a = ra.Array([2.0, 3.0]).astype("float32")
        b = ra.Array([4.0, 5.0]).astype("float32")
        c = a * b
        assert c.dtype == "float32"
        assert abs(c[0] - 8.0) < 1e-5


# ── Phase 3: NumPy interop ───────────────────────────────────────────────────

class TestNumpyInterop:
    def test_to_numpy_preserves_float32(self):
        a = ra.Array([1.0, 2.0, 3.0]).astype("float32")
        np_arr = a.to_numpy()
        assert np_arr.dtype == np.float32, f"Expected float32, got {np_arr.dtype}"

    def test_to_numpy_preserves_float64(self):
        a = ra.Array([1.0, 2.0, 3.0])
        np_arr = a.to_numpy()
        assert np_arr.dtype == np.float64

    def test_to_numpy_f32_values_correct(self):
        a = ra.Array([1.5, 2.5, 3.5]).astype("float32")
        np_arr = a.to_numpy()
        np.testing.assert_allclose(np_arr, [1.5, 2.5, 3.5], rtol=1e-5)

    def test_from_numpy_float32(self):
        np_arr = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        a = ra.Array.from_numpy(np_arr)
        assert a.dtype == "float32"
        assert abs(a[0] - 1.0) < 1e-5

    def test_from_numpy_float64(self):
        np_arr = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        a = ra.Array.from_numpy(np_arr)
        assert a.dtype == "float64"

    def test_numpy_array_protocol_f32(self):
        a = ra.Array([1.0, 2.0]).astype("float32")
        np_arr = np.array(a)
        assert np_arr.dtype == np.float32

    def test_2d_f32_to_numpy_shape(self):
        a = make_f32(3, 4)
        np_arr = a.to_numpy()
        assert np_arr.shape == (3, 4)
        assert np_arr.dtype == np.float32

    def test_3d_f32_roundtrip_numpy(self):
        a = make_f32(2, 3, 4)
        np_arr = a.to_numpy()
        a2 = ra.Array.from_numpy(np_arr)
        assert a2.dtype == "float32"
        assert a2.shape == (2, 3, 4)


# ── Phase 4: Vector32 → Array handshake ─────────────────────────────────────

class TestVector32Handshake:
    def test_array_from_vector32_is_f32(self):
        v = rm.Vector32([1.0, 2.0, 3.0])
        a = ra.Array(v)
        assert a.dtype == "float32"
        assert a.shape == (3,)

    def test_array_from_vector32_values(self):
        v = rm.Vector32([10.0, 20.0, 30.0])
        a = ra.Array(v)
        assert abs(a[0] - 10.0) < 1e-5
        assert abs(a[2] - 30.0) < 1e-5

    def test_array_from_vector32_promote_to_f64(self):
        v = rm.Vector32([1.0, 2.0])
        a = ra.Array(v, dtype="float64")
        assert a.dtype == "float64"

    def test_array_from_vector_f64_default(self):
        v = rm.Vector([1.0, 2.0])
        a = ra.Array(v)
        assert a.dtype == "float64"

    def test_array_from_vector_f64_astype_f32(self):
        v = rm.Vector([1.0, 2.0])
        a = ra.Array(v, dtype="float32")
        assert a.dtype == "float32"


# ── Phase 5: N-D indexing / slicing ─────────────────────────────────────────

class TestNDIndexing:
    def test_1d_f32_index(self):
        a = ra.Array([10.0, 20.0, 30.0]).astype("float32")
        assert abs(a[1] - 20.0) < 1e-5

    def test_2d_f32_index(self):
        a = make_f32(3, 4)
        val = a[0, 0]
        assert isinstance(val, float)

    def test_2d_f32_slice_dtype(self):
        a = make_f32(4, 4)
        sliced = a[1:3, :]
        assert sliced.dtype == "float32"

    def test_3d_f32_slice_dtype(self):
        a = make_f32(2, 3, 4)
        sliced = a[:, 1:, :]
        assert sliced.dtype == "float32"

    def test_3d_f32_fancy_index_dtype(self):
        a = make_f32(3, 3, 3)
        sliced = a[[0, 2], :, :]
        assert sliced.dtype == "float32"

    def test_4d_f32_shape_preserved(self):
        a = make_f32(2, 2, 2, 2)
        sliced = a[0, :, :, :]
        assert sliced.dtype == "float32"
        assert len(sliced.shape) == 3

    def test_setitem_f32_scalar(self):
        a = make_f32(3, 3)
        a[0, 0] = 99.0
        assert abs(a[0, 0] - 99.0) < 1e-4


# ── Phase 6: Mixed-type promotion ───────────────────────────────────────────

class TestMixedPromotion:
    def test_f32_plus_f64_promotes_to_f64(self):
        a32 = ra.Array([1.0, 2.0]).astype("float32")
        a64 = ra.Array([3.0, 4.0])
        c = a32 + a64
        assert c.dtype == "float64", f"Expected float64 (promoted), got {c.dtype}"

    def test_f64_plus_f32_promotes_to_f64(self):
        a64 = ra.Array([3.0, 4.0])
        a32 = ra.Array([1.0, 2.0]).astype("float32")
        c = a64 + a32
        assert c.dtype == "float64"


# ── Phase 7: Diagnostics ─────────────────────────────────────────────────────

class TestDiagnostics:
    def test_profile_dtype_f32(self):
        # pyrefly: ignore [missing-import]
        import rmath.diagnostics as rd
        a = ra.Array([1.0, 2.0, 3.0, 4.0]).astype("float32")
        info = rd.profile(a)
        assert info["dtype"] == "float32"

    def test_profile_memory_bytes_f32(self):
        """f32 should report 4 bytes/element, not 8."""
        # pyrefly: ignore [missing-import]
        import rmath.diagnostics as rd
        a = ra.Array([1.0] * 8).astype("float32")
        info = rd.profile(a)
        assert info["memory_bytes"] == 32, f"Expected 32 bytes, got {info['memory_bytes']}"

    def test_profile_memory_bytes_f64(self):
        # pyrefly: ignore [missing-import]
        import rmath.diagnostics as rd
        a = ra.Array([1.0] * 8)
        info = rd.profile(a)
        assert info["memory_bytes"] == 64


if __name__ == "__main__":
    import subprocess, sys
    result = subprocess.run(
        [sys.executable, "-m", "pytest", __file__, "-v", "--tb=short"],
        capture_output=False
    )
    sys.exit(result.returncode)
