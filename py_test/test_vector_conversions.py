import pytest

from rmath.array import Generator
from rmath.vector import Vector, VectorBool, VectorInt


@pytest.mark.parametrize("n", [0, 1, 63, 64, 65, 10_000])
def test_vector_from_bool_and_int_vectors(n):
    bits = [i % 3 == 0 for i in range(n)]
    assert Vector(VectorBool(bits)).to_list() == [float(b) for b in bits]
    assert Vector(VectorInt(list(range(-n, 0)))).to_list() == [float(i) for i in range(-n, 0)]


@pytest.mark.parametrize("n,size", [(1000, 1000), (1000, 500), (1000, 125), (1000, 124), (10**9, 5)])
def test_choice_without_repeats(n, size):
    picked = Generator(3).choice(n, size, False).to_list()
    assert len(picked) == len(set(picked)) == size
    assert all(0 <= v < n for v in picked)


def test_choice_dense_and_sparse_paths_agree():
    # The same seed gives the same leading draws on both sides of the switch.
    dense = Generator(4).choice(80_000, 10_000, False).to_list()
    sparse = Generator(4).choice(80_000, 9_999, False).to_list()
    assert dense[:9_999] == sparse
