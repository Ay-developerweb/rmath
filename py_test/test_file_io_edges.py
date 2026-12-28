import numpy as np
import pytest

from rmath.array import Array


def test_load_npy_rejects_an_overflowing_shape(tmp_path):
    header = "{'descr': '<f8', 'fortran_order': False, 'shape': (4294967296, 4294967296), }"
    header = header.ljust(117) + "\n"
    path = tmp_path / "huge.npy"
    path.write_bytes(b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header.encode())
    with pytest.raises(ValueError, match="too large"):
        Array.load_npy(str(path))


@pytest.mark.parametrize("n", [10, 9000, 100_000])
def test_load_npz_reads_large_archives(tmp_path, n):
    path = tmp_path / "a.npz"
    np.savez(path, a=np.arange(float(n)))
    np.testing.assert_array_equal(Array.load_npz(str(path))["a"].to_numpy(), np.arange(float(n)))


@pytest.mark.parametrize("text", ["1,2\n3\n4,5\n", "1,2\n3,4,5\n"])
def test_load_csv_rejects_ragged_rows(tmp_path, text):
    path = tmp_path / "a.csv"
    path.write_text(text)
    with pytest.raises(ValueError, match="row 2"):
        Array.load_csv(str(path))


def test_save_csv_rejects_three_dimensions(tmp_path):
    with pytest.raises(ValueError, match="dimensions"):
        Array.zeros(2, 2, 2).save_csv(str(tmp_path / "a.csv"))
