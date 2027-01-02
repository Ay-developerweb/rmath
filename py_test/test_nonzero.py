"""`nonzero` returns a VectorInt of flat indices on every container."""
import pytest

from rmath import array as ra
from rmath.vector import VectorInt


@pytest.mark.parametrize("n", [1, 63, 64, 65, 20_000])
def test_indices(n):
    values = [float(i % 3 == 0) for i in range(n)]
    want = list(range(0, n, 3))
    a = ra.Array(values)
    for obj in (a, a > 0, ra.Tensor(values)):
        got = obj.nonzero()
        assert isinstance(got, VectorInt)
        assert got.to_list() == want


def test_none_set():
    a = ra.Array([0.0, 0.0])
    assert (a > 0).nonzero().to_list() == []
    assert a.nonzero().to_list() == []
