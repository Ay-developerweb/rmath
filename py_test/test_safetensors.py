import json
import struct

import numpy as np
import pytest

from rmath import Array

SHAPES = [(1, 1), (10,), (3, 4), (2, 3), (5, 5), (100, 100)]


def read_payload(path, key):
    """Parse the file directly, so the loader cannot hide a bad save."""
    raw = path.read_bytes()
    size = struct.unpack("<Q", raw[:8])[0]
    meta = json.loads(raw[8:8 + size])[key]
    start, end = meta["data_offsets"]
    dtype = {"F32": "<f4", "F64": "<f8"}[meta["dtype"]]
    return np.frombuffer(raw[8 + size + start:8 + size + end], dtype).reshape(meta["shape"])


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("shape", SHAPES)
def test_round_trip(tmp_path, shape, dtype):
    expected = (np.arange(np.prod(shape), dtype=dtype) + 42).reshape(shape)
    array = Array(expected.tolist())
    if dtype == "float32":
        array = array.astype("float32")
    path = tmp_path / "t.safetensors"
    array.save_safetensors(str(path), "x")

    saved = read_payload(path, "x")
    assert saved.dtype == expected.dtype
    np.testing.assert_array_equal(saved, expected)
    np.testing.assert_array_equal(Array.load_safetensors(str(path), "x").to_numpy(), expected)


def test_unsupported_dtype_raises(tmp_path):
    header = json.dumps({"x": {"dtype": "I64", "shape": [2], "data_offsets": [0, 16]}}).encode()
    header += b" " * (-len(header) % 8)
    path = tmp_path / "i64.safetensors"
    path.write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<qq", 1, 2))
    with pytest.raises(ValueError, match="dtype"):
        Array.load_safetensors(str(path), "x")
