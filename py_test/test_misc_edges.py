import math

import numpy as np
import pytest

from rmath import scalar
from rmath.calculus import Dual, find_root_newton, integrate_simpson, integrate_simpson_array
from rmath.geometry import Quaternion, convex_hull, is_point_in_polygon
from rmath.vector import Vector, VectorInt


@pytest.mark.parametrize("lo,hi", [(2.0, 1.0), (float("nan"), 1.0), (0.0, float("nan"))])
def test_clamp_bad_bounds_follow_numpy(lo, hi):
    data = [0.0, 1.5, 3.0]
    # Spelled out because older NumPy releases treat a NaN bound in np.clip differently.
    expected = [math.nan] * 3 if math.isnan(lo) or math.isnan(hi) else [hi] * 3
    np.testing.assert_array_equal(np.asarray(Vector(data).clamp(lo, hi)), expected)


def test_integer_clamp_inverted_bounds():
    v = VectorInt([0, 5])
    v.clamp_(3, 1)
    assert list(v.to_list()) == [1, 1]


def test_scalar_clamp_rejects_nan_bound():
    with pytest.raises(ValueError):
        scalar.clamp(1.0, float("nan"), 2.0)


def test_newton_converges_with_defaults():
    assert find_root_newton(lambda x: x**2 - 2, 1.5) == pytest.approx(math.sqrt(2))


def test_newton_reports_failure():
    with pytest.raises(ValueError):
        find_root_newton(lambda x: x**2 + 1, 0.7)


def test_dual_val_der():
    d = Dual(3.0, 1.0) * Dual(3.0, 1.0)
    assert (d.val, d.der) == (9.0, 6.0)


def test_simpson_even_points_exact_for_cubic():
    for n in (4, 6, 8):
        x = np.arange(n, dtype=float)
        got = integrate_simpson_array(Vector((x**3).tolist()), 1.0)
        assert got == pytest.approx((n - 1) ** 4 / 4, rel=1e-13)


def test_simpson_zero_intervals():
    with pytest.raises(ValueError):
        integrate_simpson(lambda x: x, 0.0, 1.0, 0)


def test_rotate_vector_ignores_quaternion_norm():
    q = Quaternion(2.0, 0.0, 0.0, 2.0)
    np.testing.assert_allclose(np.asarray(q.rotate_vector(Vector([1.0, 0.0, 0.0]))), [0.0, 1.0, 0.0], atol=1e-15)


def test_geometry_input_checks():
    with pytest.raises(ValueError):
        convex_hull([0.0, float("nan"), 1.0], [0.0, 1.0, 0.0])
    with pytest.raises(ValueError):
        is_point_in_polygon(0.0, 0.0, [0.0, 1.0, 1.0], [0.0, 1.0])
