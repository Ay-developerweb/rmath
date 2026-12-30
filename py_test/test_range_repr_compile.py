import math

import pytest

from rmath import scalar
from rmath.vector import Vector


def test_huge_range_conversion_raises_memory_error():
    with pytest.raises(MemoryError):
        Vector.range(0, 1e18).to_list()


def test_scalar_repr_shows_a_float():
    assert repr(scalar.Scalar(4.0)) == "Scalar(4.0)"
    assert repr(scalar.Scalar(0.5)) == "Scalar(0.5)"


@pytest.mark.parametrize("name", ["sin", "cos", "exp", "log", "tanh"])
@pytest.mark.parametrize("size", [5, 1000, 20_003])
def test_compiled_functions_match_vector_methods(name, size):
    values = [-3.0, 0.0, 1e7, math.inf, -math.inf, math.nan] + [i / 97 for i in range(size)]
    v = Vector(values)
    got = scalar.compile(lambda x: getattr(x, name)())(v).to_list()
    want = getattr(v, name)().to_list()
    assert got == pytest.approx(want, rel=1e-12, abs=1e-12, nan_ok=True)


def test_compile_reads_a_range_input():
    assert scalar.compile(lambda x: x * 2)(Vector.range(0, 5)).to_list() == [0, 2, 4, 6, 8]
