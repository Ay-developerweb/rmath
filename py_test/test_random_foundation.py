import copy
import math
import pickle

import pytest

from rmath import stats
from rmath.array import Array, Generator
from rmath.vector import choice, integers, permutation

HUGE = 10**15


@pytest.mark.parametrize(
    "build",
    [
        lambda: integers(0, 5, HUGE),
        lambda: permutation(HUGE),
        lambda: choice(10, HUGE),
        lambda: choice(HUGE, HUGE, False),
        lambda: Generator(1).integers(0, 5, HUGE),
        lambda: Generator(1).permutation(HUGE),
        lambda: stats.Normal(0, 1).sample(HUGE),
        lambda: stats.StudentT(0, 1, 5).sample(HUGE),
        lambda: stats.Poisson(2).sample(HUGE),
        lambda: stats.Exponential(2).sample(HUGE),
    ],
)
def test_huge_requests_raise_memory_error(build):
    with pytest.raises(MemoryError):
        build()


@pytest.mark.parametrize("low,high", [(5, 1), (0, math.inf), (math.nan, 1), (-1e308, 1e308)])
def test_uniform_rejects_bad_bounds(low, high):
    for draw in (lambda: Array.uniform(low, high, 3), lambda: Generator(1).uniform(low, high, 3)):
        with pytest.raises(ValueError):
            draw()


@pytest.mark.parametrize("loc,scale", [(0, -1), (math.nan, 1), (0, math.inf)])
def test_normal_rejects_bad_parameters(loc, scale):
    for draw in (lambda: Array.normal(loc, scale, 3), lambda: Generator(1).normal(loc, scale, 3)):
        with pytest.raises(ValueError):
            draw()


def test_integers_over_the_full_range():
    values = integers(-(2**63), 2**63 - 1, 1000, seed=1).to_list()
    assert min(values) < 0 < max(values)


def draws(g):
    return g.rand(5).to_flat_list()


def test_spawn_is_reproducible_and_independent():
    first = [draws(g) for g in Generator(7).spawn(3)]
    assert first == [draws(g) for g in Generator(7).spawn(3)]
    parent = Generator(7)
    streams = first + [draws(g) for g in (parent.spawn(3), parent.spawn(3))[1]] + [draws(parent)]
    assert len({tuple(s) for s in streams}) == len(streams)


@pytest.mark.parametrize("clone", [copy.copy, lambda g: pickle.loads(pickle.dumps(g))])
def test_generator_copies_keep_their_position(clone):
    g = Generator(3)
    draws(g)
    g.spawn(2)
    other = clone(g)
    assert other.position == g.position
    assert draws(other) == draws(g)
    assert draws(other.spawn(1)[0]) == draws(g.spawn(1)[0])
