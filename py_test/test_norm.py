"""`norm` matches NumPy around the lane width and the parallel thresholds."""
import math

import pytest

from rmath import array as ra
from rmath import vector as rv

np = pytest.importorskip("numpy")


@pytest.mark.parametrize("n", [0, 1, 15, 16, 17, 1000, 8192, 65_535, 65_536, 100_003])
def test_norm(n):
    x = np.random.default_rng(n).standard_normal(n)
    want = pytest.approx(np.linalg.norm(x), rel=1e-12)
    assert rv.Vector.from_numpy(x).norm() == want
    if n:
        assert ra.Array.from_numpy(x.reshape(1, n)).norm() == want


def test_special_values():
    for container in (ra.Array, rv.Vector):
        assert math.isnan(container([1.0] * 40 + [float("nan")]).norm())
        assert container([1.0] * 40 + [float("inf")]).norm() == float("inf")
        assert container([3e200, 4e200]).norm() == pytest.approx(5e200)
        assert container([3e-200, 4e-200]).norm() == pytest.approx(5e-200)
