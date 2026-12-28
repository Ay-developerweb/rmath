import cmath
import math

import pytest

import rmath as rm


@pytest.mark.parametrize("z", [(-1, 0.0), (-1, -0.0), (-4, 1e-300), (3, -4), (0, 0), (1e300, 1e300)])
def test_complex_sqrt_matches_cmath(z):
    got = complex(rm.scalar.Complex(*z).sqrt())
    want = cmath.sqrt(complex(*z))
    assert got.real == pytest.approx(want.real) and got.imag == pytest.approx(want.imag)


@pytest.mark.parametrize("scale", [1e200, 1e-200, 1.0])
def test_complex_division_does_not_overflow(scale):
    z = rm.scalar.Complex(scale, scale)
    assert complex(z / z) == pytest.approx(1 + 0j)


@pytest.mark.parametrize("n", [2**63 - 25, 2**61 - 1, 1_000_000_007, 3_215_031_751, 561, 97, 1])
def test_is_prime_large_values(n):
    def trial(m):
        return m > 1 and all(m % d for d in range(2, math.isqrt(m) + 1))

    want = {2**63 - 25: True, 2**61 - 1: True}.get(n)
    assert rm.scalar.is_prime(n) is (trial(n) if want is None else want)


@pytest.mark.parametrize("cls", [rm.Vector, rm.Vector32])
def test_non_integers_and_negatives_are_not_prime(cls):
    assert cls([2.5, -7.0, 7.0]).is_prime().to_list() == [False, False, True]


def test_gamma_functions_match_math():
    for x in [170.0, 142.5, 0.5, -0.5, -2.5]:
        assert rm.special.gamma(x) == pytest.approx(math.gamma(x), rel=1e-12)
        assert rm.special.ln_gamma(x) == pytest.approx(math.lgamma(x), rel=1e-12)


def test_nextafter_and_ulp_match_math():
    if not hasattr(math, "ulp"):
        pytest.skip("math.ulp needs Python 3.9")
    assert rm.scalar.nextafter(0.0, 1.0) == math.nextafter(0.0, 1.0)
    assert rm.scalar.nextafter(0.0, -1.0) == math.nextafter(0.0, -1.0)
    for x in [-1.0, -2.0, 0.0, 1.0, 1.7976931348623157e308]:
        assert rm.scalar.ulp(x) == math.ulp(x)


def test_gcd_lcm_and_integer_power_at_the_limits():
    assert rm.scalar.gcd(-2**63, 0) == 2**63
    assert rm.scalar.lcm(-2**63, 1) == 2**63
    assert (rm.VectorInt([2, 3]) ** (2**32)).to_list()[0] == 0
    assert (rm.VectorInt([-1]) ** (2**32 + 1)).to_list() == [-1]
