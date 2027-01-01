"""np.asarray gives values for every rmath container."""
import pytest

from rmath import array as ra
from rmath import vector as rv

np = pytest.importorskip("numpy")


def check(obj, expected, dtype):
    got = np.asarray(obj)
    assert got.dtype == dtype
    assert got.tolist() == expected


def test_lazy_containers():
    check(ra.Array([1.0, 2.0]).lazy().add(1.0), [2.0, 3.0], np.float64)
    check(rv.Vector([1.0, 2.0]).lazy().add(1.0), [2.0, 3.0], np.float64)


def test_complex_vector():
    check(rv.ComplexVector([1.0, 3.0], [2.0, -4.0]), [1 + 2j, 3 - 4j], np.complex128)


def test_mmap_array(tmp_path):
    path = str(tmp_path / "a.rmath")
    ra.Array([[1.0, 2.0]]).save(path)
    check(ra.MmapArray.open(path), [[1.0, 2.0]], np.float64)
