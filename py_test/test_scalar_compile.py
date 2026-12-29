import math

import numpy as np
import pytest

from rmath import scalar
from rmath.array import Array
from rmath.vector import Vector

X = np.linspace(0.1, 0.9, 40_001)  # spans several chunks and the parallel path
Y = np.linspace(2.0, -2.0, 40_001)


def check(function, reference, *inputs):
    got = scalar.compile(function)(*[Vector(v.tolist()) for v in inputs])
    np.testing.assert_allclose(np.asarray(got.to_list()), reference(*inputs), rtol=1e-12, atol=1e-12)


def test_formula_reusing_the_argument():
    check(lambda x: x.sin() * x + 1, lambda x: np.sin(x) * x + 1, X)


@pytest.mark.parametrize(
    "name,reference",
    [
        ("sin", np.sin), ("cos", np.cos), ("tan", np.tan), ("asin", np.arcsin),
        ("acos", np.arccos), ("atan", np.arctan), ("sinh", np.sinh), ("cosh", np.cosh),
        ("tanh", np.tanh), ("asinh", np.arcsinh), ("atanh", np.arctanh), ("exp", np.exp),
        ("exp2", np.exp2), ("expm1", np.expm1), ("log", np.log), ("log2", np.log2),
        ("log10", np.log10), ("log1p", np.log1p), ("sqrt", np.sqrt), ("cbrt", np.cbrt),
        ("floor", np.floor), ("ceil", np.ceil), ("trunc", np.trunc), ("abs", np.abs),
    ],
)
def test_unary_methods(name, reference):
    check(lambda x: getattr(x, name)(), reference, X)


def test_operators_and_two_arguments():
    check(lambda x, y: (x + y) * (x - y) / (x + 3), lambda x, y: (x + y) * (x - y) / (x + 3), X, Y)
    check(lambda x, y: 2 - x + 3 / x + y % x + y // x, lambda x, y: 2 - x + 3 / x + y % x + y // x, X, Y)
    check(lambda x, y: -x ** 2 + 2 ** y + abs(y), lambda x, y: -x ** 2 + 2 ** y + abs(y), X, Y)
    check(lambda x, y: x.atan2(y) + x.hypot(y), lambda x, y: np.arctan2(x, y) + np.hypot(x, y), X, Y)
    check(lambda x: x.clamp(0.2, 0.5).log(10), lambda x: np.log10(np.clip(x, 0.2, 0.5)), X)
    check(lambda x: np.float64(2.0) * x, lambda x: 2.0 * x, X)


def test_input_kinds():
    f = scalar.compile(lambda x, k: x * k)
    assert f(2.0, 3) == 6.0
    assert f([1.0, 2.0], 3.0).to_list() == [3.0, 6.0]
    assert f(np.array([1.0, 2.0]), np.array([4.0, 5.0])).to_list() == [4.0, 10.0]
    assert f(Array([1.0, 2.0]), 2.0).to_list() == [2.0, 4.0]
    assert f([], 2.0).to_list() == []


@pytest.mark.parametrize(
    "values", [np.arange(6.0)[::2], np.arange(6.0)[::-1], np.arange(3), np.arange(3, dtype=np.float32)]
)
def test_numpy_inputs_of_any_layout(values):
    assert scalar.compile(lambda x: x + 1)(values).to_list() == (values + 1.0).tolist()


def test_constant_and_identity():
    assert scalar.compile(lambda x: 7)([1.0, 2.0]).to_list() == [7.0, 7.0]
    assert scalar.compile(lambda x, y: x)([1.0], [2.0]).to_list() == [1.0]


def test_float_rules_do_not_raise():
    out = scalar.compile(lambda x: x.log())([-1.0, 0.0]).to_list()
    assert math.isnan(out[0]) and out[1] == -math.inf


@pytest.mark.parametrize(
    "function",
    [
        lambda x: math.sin(x),
        lambda x: x if x > 0 else -x,
        lambda x: x + "a",
        lambda x: "nope",
    ],
)
def test_unsupported_formulas_raise(function):
    with pytest.raises(TypeError):
        scalar.compile(function)


def test_wrong_inputs_raise():
    f = scalar.compile(lambda x, y: x + y)
    with pytest.raises(TypeError):
        f(1.0)
    with pytest.raises(ValueError):
        f([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        f(Array([[1.0, 2.0]]), 1.0)
    with pytest.raises(TypeError):
        scalar.compile(lambda: 1.0)
