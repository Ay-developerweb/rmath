"""Regression tests for the issues found by probing the 0.2.0 PyPI package."""
import subprocess
import sys

import pytest

import rmath
from rmath.array import Tensor
from rmath.stats import describe, skewness, kurtosis
from rmath.vector import ComplexVector, Vector


# -- describe() skewness agrees with skewness() ------------------------------------------------
@pytest.mark.parametrize("data", [
    [1, 1, 1, 10],
    [2.0, 3.5, 3.5, 9.0, -1.0, 0.25],
    [float(i * i % 17) for i in range(500)],
])
def test_describe_skewness_matches_skewness(data):
    assert describe(data)["skewness"] == pytest.approx(skewness(data), rel=1e-12)


def test_describe_skewness_known_value():
    assert describe([1, 1, 1, 10])["skewness"] == pytest.approx(2.0)
    assert describe([1, 2, 3, 4, 5])["skewness"] == pytest.approx(0.0, abs=1e-12)


def test_kurtosis_unchanged_by_the_fix():
    data = [2.0, 3.5, 3.5, 9.0, -1.0, 0.25]
    assert kurtosis(data) == pytest.approx(describe(data)["kurtosis"])


# -- ComplexVector is readable -----------------------------------------------------------------
def test_complex_vector_indexing_iteration_and_export():
    cv = ComplexVector([1.0, 2.0, 3.0], [0.0, 1.0, -2.0])
    assert cv[0] == 1 + 0j
    assert cv[-1] == 3 - 2j
    assert list(cv) == [1 + 0j, 2 + 1j, 3 - 2j]
    assert cv.to_list() == [1 + 0j, 2 + 1j, 3 - 2j]
    assert [c for c in cv[1:]] == [2 + 1j, 3 - 2j]
    assert cv.real.to_list() == [1.0, 2.0, 3.0]
    assert cv.imag.to_list() == [0.0, 1.0, -2.0]
    with pytest.raises(IndexError):
        cv[3]


def test_complex_vector_repr_and_from_complex():
    cv = ComplexVector.from_complex([1 + 2j, 3j, 4])
    assert repr(cv) == "ComplexVector([1+2j, 0+3j, 4+0j])"
    assert len(cv) == 3


def test_complex_vector_to_numpy():
    np = pytest.importorskip("numpy")
    cv = ComplexVector([1.0, 2.0], [0.5, -1.0])
    out = cv.to_numpy()
    assert out.dtype == np.complex128
    np.testing.assert_array_equal(out, np.array([1 + 0.5j, 2 - 1j]))


# -- second backward() ------------------------------------------------------------------------
def _loss():
    x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    return x, (x * x).sum()


def test_second_backward_raises():
    x, loss = _loss()
    loss.backward()
    with pytest.raises(RuntimeError, match="second time"):
        loss.backward()
    assert x.grad.to_flat_list() == [2.0, 4.0, 6.0]


def test_retain_graph_accumulates_on_purpose():
    x, loss = _loss()
    loss.backward(retain_graph=True)
    loss.backward()
    assert x.grad.to_flat_list() == [4.0, 8.0, 12.0]


def test_a_fresh_forward_pass_can_backward_again():
    x, loss = _loss()
    loss.backward()
    x.zero_grad()
    loss2 = (x * x).sum()
    loss2.backward()
    assert x.grad.to_flat_list() == [2.0, 4.0, 6.0]


# -- NumPy is optional -------------------------------------------------------------------------
_NO_NUMPY = (
    "import sys; sys.modules['numpy'] = None\n"
    "import rmath\n"
    "from rmath.vector import Vector\n"
    "from rmath.array import Array\n"
    "print(Vector([1.0, 2.0, 3.0]).sum())\n"
    "print(Array([[1.0, 2.0], [3.0, 4.0]]).sum())\n"
    "{extra}"
)


def _run_without_numpy(extra=""):
    return subprocess.run(
        [sys.executable, "-c", _NO_NUMPY.format(extra=extra)],
        capture_output=True, text=True, timeout=120,
    )


def test_core_types_work_without_numpy():
    r = _run_without_numpy()
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["6.0", "10.0"]


def test_numpy_interop_without_numpy_does_not_abort():
    extra = (
        "try:\n"
        "    Vector.from_numpy([1.0])\n"
        "except BaseException as e:\n"
        "    print(type(e).__name__)\n"
    )
    r = _run_without_numpy(extra)
    assert r.returncode == 0, r.stderr  # an exception, not SIGABRT
