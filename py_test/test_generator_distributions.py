import math

import numpy as np
import pytest

from rmath.array import Array, Generator
from rmath.vector import Vector, VectorBool, VectorInt

N = 200_000


def values(x):
    return np.asarray(x.to_flat_list() if isinstance(x, Array) else x.to_list())


@pytest.mark.parametrize(
    "draw,mean,variance,kind",
    [
        (lambda g: g.bernoulli(0.3, N), 0.3, 0.21, VectorBool),
        (lambda g: g.binomial(20, 0.25, N), 5.0, 3.75, VectorInt),
        (lambda g: g.poisson(4.0, N), 4.0, 4.0, VectorInt),
        (lambda g: g.categorical([1, 2, 1], N), 1.0, 0.5, VectorInt),
        (lambda g: g.exponential(2.0, N), 0.5, 0.25, Array),
        (lambda g: g.gamma(3.0, 2.0, N), 6.0, 12.0, Array),
        (lambda g: g.beta(2.0, 3.0, N), 0.4, 0.04, Array),
        (lambda g: g.lognormal(0.0, 0.5, N), math.exp(0.125), (math.exp(0.25) - 1) * math.exp(0.25), Array),
    ],
)
def test_distribution(draw, mean, variance, kind):
    result = draw(Generator(11))
    assert isinstance(result, kind)
    x = values(result).astype(float)
    assert x.mean() == pytest.approx(mean, rel=0.03)
    assert x.var() == pytest.approx(variance, rel=0.05)
    np.testing.assert_array_equal(x, values(draw(Generator(11))).astype(float))


def test_successive_draws_differ():
    g = Generator(1)
    assert g.poisson(4.0, 50).to_list() != g.poisson(4.0, 50).to_list()


def test_categorical_skips_zero_weights():
    picks = Generator(2).categorical(Vector([0.0, 1.0, 0.0]), 10_000)
    assert set(picks.to_list()) == {1}


@pytest.mark.parametrize("cov", [[[4.0, 2.4], [2.4, 9.0]], Array([[4.0, 2.4], [2.4, 9.0]])])
def test_multivariate_normal(cov):
    rows = Generator(5).multivariate_normal([1.0, -2.0], cov, N)
    assert rows.shape == [N, 2] or rows.shape == (N, 2)
    x = values(rows).reshape(N, 2)
    np.testing.assert_allclose(x.mean(axis=0), [1.0, -2.0], atol=0.05)
    np.testing.assert_allclose(np.cov(x.T), [[4.0, 2.4], [2.4, 9.0]], rtol=0.03)


def test_multivariate_normal_perfect_correlation():
    x = values(Generator(5).multivariate_normal([0, 0], [[1, 1], [1, 1]], 100)).reshape(100, 2)
    np.testing.assert_allclose(x[:, 0], x[:, 1])


@pytest.mark.parametrize(
    "call",
    [
        lambda g: g.bernoulli(1.5, 3),
        lambda g: g.binomial(10, math.nan, 3),
        lambda g: g.poisson(0, 3),
        lambda g: g.categorical([], 3),
        lambda g: g.categorical([1, -1], 3),
        lambda g: g.exponential(0, 3),
        lambda g: g.gamma(-1, 1, 3),
        lambda g: g.beta(1, math.inf, 3),
        lambda g: g.lognormal(0, -1, 3),
        lambda g: g.multivariate_normal([0, 0], [[1, 2], [2, 1]], 3),
        lambda g: g.multivariate_normal([0, 0], [[1, 0.5], [0, 1]], 3),
        lambda g: g.multivariate_normal([0], [[1, 0], [0, 1]], 3),
    ],
)
def test_invalid_parameters(call):
    with pytest.raises(ValueError):
        call(Generator(0))


@pytest.mark.parametrize("method,args", [("bernoulli", (0.5,)), ("poisson", (1.0,)), ("gamma", (1.0, 1.0))])
def test_huge_requests(method, args):
    with pytest.raises(MemoryError):
        getattr(Generator(0), method)(*args, 10**15)


def test_poisson_is_never_negative():
    assert set(Generator(1).poisson(1e-300, 100).to_list()) == {0}


@pytest.mark.parametrize("small,large", [(1.0, 1e12), (1e-30, 1.0)])
def test_multivariate_normal_keeps_small_variances(small, large):
    cov = [[large, 0, 0], [0, small, 0.9 * small], [0, 0.9 * small, small]]
    x = values(Generator(6).multivariate_normal([0, 0, 0], cov, N)).reshape(N, 3)
    np.testing.assert_allclose(x.var(axis=0), [large, small, small], rtol=0.02)
    assert np.corrcoef(x.T)[1, 2] == pytest.approx(0.9, abs=0.01)


@pytest.mark.parametrize("lam", [3.0, 9.99, 10.0, 12.5, 90.0, 1000.0])
def test_poisson_matches_exact_probabilities(lam):
    counts = np.bincount(np.asarray(Generator(8).poisson(lam, N).to_list()))
    k = np.arange(len(counts))
    expected = N * np.exp(k * math.log(lam) - lam - np.array([math.lgamma(i + 1) for i in k]))
    common = expected >= 5
    observed = np.append(counts[common], N - counts[common].sum())
    expected = np.append(expected[common], N - expected[common].sum())
    chi2 = ((observed - expected) ** 2 / expected).sum()
    bins = len(expected) - 1
    assert chi2 < bins + 6 * math.sqrt(2 * bins)


@pytest.mark.parametrize("lam", [1e9, 1e15])
def test_poisson_large_means(lam):
    x = np.asarray(Generator(9).poisson(lam, N).to_list(), dtype=float) - lam
    assert x.mean() == pytest.approx(0, abs=6 * math.sqrt(lam / N))
    assert x.var() == pytest.approx(lam, rel=0.03)
