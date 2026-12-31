import pytest

from rmath import synth
from rmath.vector import Vector


def shop(runs=5000, steps=30, seed=42, history=True):
    return synth.simulate(
        start={"cash": 100, "days": 0},
        random={"sales": lambda g, n: g.poisson(90, n)},
        rules={"cash": lambda cash, sales: cash + 5 * sales - 450, "days": lambda days: days + 1},
        steps=steps, runs=runs, seed=seed, history=history)


def test_shop():
    sim = shop()
    assert tuple(sim["cash"].shape) == (5000, 31)
    assert isinstance(sim.final("cash"), Vector) and sim.mean("days") == 30
    assert sim.mean("cash") == pytest.approx(100, abs=15)
    assert sim.percentile("cash", 5) < sim.percentile("cash", 50) < sim.percentile("cash", 95)
    assert 0 < sim.chance(lambda cash: cash < 0) < sim.chance(lambda cash: cash < 0, ever=True) < 1


def test_final_values_only_by_default():
    sim, full = shop(500, history=False), shop(500)
    assert sim.final("cash").to_list() == full.final("cash").to_list()
    assert sim.chance(lambda cash: cash < 0) == full.chance(lambda cash: cash < 0)
    with pytest.raises(ValueError):
        sim["cash"]
    with pytest.raises(ValueError):
        sim.chance(lambda cash: cash < 0, ever=True)


def test_reproducible():
    assert shop(50).final("cash").to_list() == shop(50).final("cash").to_list()
    assert shop(50).final("cash").to_list() != shop(50, seed=1).final("cash").to_list()


def test_rules_read_the_previous_step():
    sim = synth.simulate({"a": 1, "b": 2}, {"a": lambda b: b, "b": lambda a: a}, steps=1, runs=2)
    assert sim.final("a").to_list() == [2, 2] and sim.final("b").to_list() == [1, 1]


def test_array_draws_and_no_steps():
    sim = synth.simulate({"x": 0}, {"x": lambda x, z: x + z}, steps=3, runs=4, history=True,
                         random={"z": lambda g, n: g.normal(0, 1, n)}, seed=1)
    assert tuple(sim["x"].shape) == (4, 4)
    assert synth.simulate({"x": 7}, {}, steps=0, runs=3).final("x").to_list() == [7, 7, 7]


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(start={}, rules={"x": lambda x: x}, steps=1),
        dict(start={"x": 0}, rules={"x": lambda y: y}, steps=1),
        dict(start={"x": 0}, rules={}, steps=-1),
        dict(start={"x": 0}, rules={}, steps=1, runs=0),
        dict(start={"x": 0}, rules={}, steps=1, random={"x": lambda g, n: g.normal(0, 1, n)}),
        dict(start={"x": 0}, rules={}, steps=1, random={"z": lambda g, n: g.normal(0, 1, 2)}, runs=5),
    ],
)
def test_invalid(kwargs):
    with pytest.raises(ValueError):
        synth.simulate(**kwargs)


def test_history_that_cannot_fit_is_refused():
    with pytest.raises(MemoryError):
        synth.simulate({"x": 0}, {"x": lambda x: x}, steps=10**9, runs=10**6, history=True)


def test_chance_ignores_nan_and_rejects_unknown_names():
    sim = shop(10)
    assert sim.chance(lambda cash: cash * float("nan")) == 0.0
    with pytest.raises(ValueError):
        sim.chance(lambda nope: nope > 0)
