import math

import numpy as np
import pytest

from rmath.array import Array, Generator
from rmath.vector import Vector, VectorInt


def table(a):
    return np.asarray(a.to_flat_list()).reshape(tuple(a.shape))


def test_random_walk():
    x = table(Generator(1).random_walk(100, paths=20_000, start=5.0, drift=0.5, volatility=2.0))
    assert x.shape == (20_000, 101)
    assert (x[:, 0] == 5.0).all()
    assert x[:, -1].mean() == pytest.approx(55.0, rel=0.02)
    assert x[:, -1].std() == pytest.approx(20.0, rel=0.03)


def test_price_paths():
    x = table(Generator(2).price_paths(100.0, 0.08, 0.2, 252, paths=50_000))
    assert x.shape == (50_000, 253)
    assert (x > 0).all()
    assert x[:, -1].mean() == pytest.approx(100.0 * math.exp(0.08), rel=0.01)


def test_mean_reverting():
    x = table(Generator(3).mean_reverting(10.0, 2.0, 0.5, 1.0, 40, paths=50_000))
    assert x[:, -1].mean() == pytest.approx(2.0, abs=0.02)
    assert x[:, -1].var() == pytest.approx(1.0, rel=0.03)


def test_markov_chain():
    chain = Generator(4).markov_chain([[0.9, 0.1], [0.5, 0.5]], 200_000)
    assert isinstance(chain, VectorInt)
    states = np.asarray(chain.to_list())
    assert len(states) == 200_001 and states[0] == 0
    assert states.mean() == pytest.approx(1 / 6, rel=0.04)


def test_markov_chain_accepts_array_and_never_takes_zero_moves():
    chain = Generator(4).markov_chain(Array([[0.0, 1.0], [1.0, 0.0]]), 4, start=1)
    assert chain.to_list() == [1, 0, 1, 0, 1]


def test_event_times():
    times = Generator(5).event_times(12.0, 1000.0)
    assert isinstance(times, Vector)
    t = np.asarray(times.to_list())
    assert len(t) == pytest.approx(12_000, rel=0.04)
    assert (np.diff(t) >= 0).all() and t[-1] <= 1000.0
    assert len(Generator(5).event_times(1.0, 0.0).to_list()) == 0


def test_reproducible():
    a, b = Generator(9), Generator(9)
    np.testing.assert_array_equal(table(a.random_walk(50, paths=8)), table(b.random_walk(50, paths=8)))
    assert not np.array_equal(table(a.random_walk(50, paths=8)), table(Generator(9).random_walk(50, paths=8)))


@pytest.mark.parametrize(
    "call",
    [
        lambda g: g.random_walk(5, volatility=-1),
        lambda g: g.price_paths(0, 0.1, 0.2, 5),
        lambda g: g.price_paths(1, math.nan, 0.2, 5),
        lambda g: g.mean_reverting(0, 0, 0, 1, 5),
        lambda g: g.markov_chain([[0.5, 0.4], [0.5, 0.5]], 5),
        lambda g: g.markov_chain([[1.0]], 5, start=1),
        lambda g: g.markov_chain([[1.0, 0.0]], 5),
        lambda g: g.markov_chain([], 5),
        lambda g: g.event_times(0, 1),
        lambda g: g.event_times(1, -1),
    ],
)
def test_invalid_parameters(call):
    with pytest.raises(ValueError):
        call(Generator(0))


@pytest.mark.parametrize(
    "call",
    [
        lambda g: g.random_walk(10**9, paths=10**6),
        lambda g: g.markov_chain([[1.0]], 10**15),
        lambda g: g.event_times(1e9, 1e9),
    ],
)
def test_huge_requests(call):
    with pytest.raises(MemoryError):
        call(Generator(0))
