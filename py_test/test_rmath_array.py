import pytest
import numpy as np
from rmath.array import Array
from rmath.vector import Vector
import rmath.array as ra

def test_array_creation():
    data = [[1.0, 2.0], [3.0, 4.0]]
    arr = Array(data)
    assert arr.to_list() == data
    # `shape` is a property (list) on Array, not a method
    assert list(arr.shape) == [2, 2]

def test_array_factory_methods():
    z = Array.zeros(3, 3)
    assert z.to_list() == [[0.0, 0.0, 0.0]] * 3
    
    o = Array.ones(2, 4)
    assert o.to_list() == [[1.0] * 4] * 2
    
    e = Array.eye(3)
    assert e.to_list() == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

def test_array_matmul():
    m1 = Array([[1.0, 2.0], [3.0, 4.0]])
    m2 = Array([[5.0, 6.0], [7.0, 8.0]])
    res = m1 @ m2
    # Expected: [[19.0, 22.0], [43.0, 50.0]]
    assert res.to_list() == [[19.0, 22.0], [43.0, 50.0]]

def test_array_broadcasting():
    m = Array([[1.0, 2.0], [3.0, 4.0]])
    v = Vector([10.0, 20.0])
    res = m + v
    assert res.to_list() == [[11.0, 22.0], [13.0, 24.0]]
    
    # Scalar broadcasting
    res_s = m + 100.0
    assert res_s.to_list() == [[101.0, 102.0], [103.0, 104.0]]
    
    # Reflected scalar
    res_rs = 100.0 + m
    assert res_rs.to_list() == [[101.0, 102.0], [103.0, 104.0]]

def test_array_linear_algebra():
    m = Array([[1.0, 2.0], [3.0, 4.0]])
    det = m.det()
    # det = 1*4 - 2*3 = -2
    assert det == pytest.approx(-2.0)
    
    inv = m.inv()
    ident = m @ inv
    # check if identity matrix (approx)
    for i, row in enumerate(ident.to_list()):
        for j, val in enumerate(row):
            if i == j: assert val == pytest.approx(1.0)
            else: assert val == pytest.approx(0.0)

def test_array_tools():
    m = Array([[1.0, 2.0], [3.0, 4.0]])
    assert m.transpose().to_list() == [[1.0, 3.0], [2.0, 4.0]]
    
    # Sum axis=0 (across rows -> cols); sum(axis) returns a Vector
    assert m.sum(axis=0).tolist() == pytest.approx([4.0, 6.0])
    # Sum axis=1 (across columns -> rows)
    assert m.sum(axis=1).tolist() == pytest.approx([3.0, 7.0])
    # Sum axis=None (total)
    assert m.sum() == pytest.approx(10.0)

def test_array_from_numpy():
    data = np.random.rand(10, 10)
    ra_arr = Array.from_numpy(data)
    # `shape` is a property (list) on Array, not a method
    assert list(ra_arr.shape) == [10] * 2
    assert ra_arr.to_list()[0][0] == pytest.approx(data[0, 0])

def test_array_sigmoid():
    m = Array([[0.0, 1.0], [-1.0, 100.0]])
    res = m.sigmoid()
    assert res.to_list()[0][0] == pytest.approx(0.5)
    assert res.to_list()[0][1] == pytest.approx(1.0 / (1.0 + np.exp(-1.0)))
    assert res.to_list()[1][1] == pytest.approx(1.0) # approx


def test_array_dtype_error_messages():
    # constructor must NOT advertise 'bool' (it can only return Array)
    with pytest.raises(ValueError, match="use ArrayBool"):
        Array([1.5], dtype="bool")
    with pytest.raises(ValueError, match=r"Supported dtypes: 'float32', 'float64'"):
        Array([1.5], dtype="int32")
    # astype CAN do bool, so its message lists it
    with pytest.raises(ValueError, match=r"Supported dtypes: 'bool', 'float32', 'float64'"):
        Array([1.5]).astype("int32")


def test_array_repr_2d_and_empty():
    a = Array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert repr(a) == "Array([\n       [1.0, 2.0, 3.0],\n       [4.0, 5.0, 6.0]], dtype=float64)"
    f32 = a.astype("float32")
    assert repr(f32) == "Array([\n       [1.0, 2.0, 3.0],\n       [4.0, 5.0, 6.0]], dtype=float32)"
    assert repr(Array([])) == "Array([], dtype=float64)"
    assert repr(Array([1.0, 2.0])) == "Array([1.0, 2.0], dtype=float64)"


def test_norm_frobenius_f32_direct_path():
    import numpy as np
    import rmath.array as ra
    a64 = np.array([[1.0, 2.0], [3.0, 4.0]])
    r64 = ra.Array(a64).norm_frobenius()
    assert r64 == pytest.approx(np.linalg.norm(a64, "fro"), rel=1e-12)
    a32 = a64.astype(np.float32)
    r32 = ra.Array(a32).norm_frobenius()
    assert r32 == pytest.approx(np.linalg.norm(a64, "fro"), rel=1e-6)
    # big enough to hit the rayon branch (>= 65536 elements)
    big32 = np.random.default_rng(0).standard_normal((300, 300)).astype(np.float32)
    rb = ra.Array(big32).norm_frobenius()
    ref = float(np.linalg.norm(big32.astype(np.float64), "fro"))
    assert rb == pytest.approx(ref, rel=1e-4)
    # norm() shares the kernel and must agree
    assert ra.Array(big32).norm() == pytest.approx(rb, rel=1e-6)


def test_tensor_linalg_no_copy_still_correct():
    import numpy as np
    from rmath import Tensor
    from rmath.vector import Vector
    A = np.array([[4.0, 7.0], [2.0, 6.0]])
    t = Tensor(A)
    inv = np.array(t.inv().tolist())
    assert np.allclose(inv, np.linalg.inv(A))
    b = np.array([1.0, 2.0])
    # Vector rhs -> 1-D result (numpy-style shape)
    x = np.array(t.solve(Vector([1.0, 2.0])).tolist())
    assert np.allclose(A @ x, b)
    # Array/Tensor rhs -> column (n, 1) result; same solution values
    xc = np.array(t.solve(Tensor(b)).tolist()).ravel()
    assert np.allclose(A @ xc, b)
    sign, logabs = t.slogdet()
    np_sign, np_logabs = np.linalg.slogdet(A)
    assert sign == pytest.approx(np_sign)
    assert logabs == pytest.approx(np_logabs)
    assert t.norm_frobenius() == pytest.approx(np.linalg.norm(A, "fro"), rel=1e-12)
