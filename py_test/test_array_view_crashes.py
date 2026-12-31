"""Views and float32 arrays that used to panic."""
import pytest

import rmath.array as ra
import rmath.linalg as la
from rmath.vector import Vector

MATRIX = [[4, 1], [1, 5], [3, 2]]


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_vector_from_column_view_and_float32(dtype):
    a = ra.Array(MATRIX).astype(dtype)
    assert Vector(a[:, 1]).to_list() == [1.0, 5.0, 2.0]
    assert Vector(ra.Array([1, 2, 3]).astype(dtype)).to_list() == [1.0, 2.0, 3.0]


def test_float32_flat_export():
    a = ra.Array(MATRIX).astype("float32")
    assert a.t().to_flat_py() == [4.0, 1.0, 3.0, 1.0, 5.0, 2.0]
    a.validate_sklearn()


@pytest.mark.parametrize("call", [
    lambda a: a.svd(),
    lambda a: a.svd(compute_uv=False),
    lambda a: a.rank(),
    lambda a: a.pseudo_inv(),
    la.svd,
    la.rank,
    la.pseudo_inv,
])
def test_decompositions_reject_bad_input(call):
    with pytest.raises(ValueError):
        call(ra.Array([1, 2, 3]))
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError):
            call(ra.Array([[bad, 1], [1, 1]]))
