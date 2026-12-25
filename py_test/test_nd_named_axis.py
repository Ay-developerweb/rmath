import numpy as np
import pytest

from rmath.array import Array, Tensor

REDUCTIONS = ["sum", "mean", "std", "var", "max", "min", "argmax", "argmin"]
DATA = np.random.default_rng(87).standard_normal((2, 3, 4))


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("kind", REDUCTIONS)
def test_named_axis_methods_reject_3d(kind, axis):
    method = getattr(Array(DATA.tolist()), f"{kind}_axis{axis}")
    with pytest.raises(ValueError, match="at most 2 dimensions"):
        method()


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("kind", REDUCTIONS)
def test_named_axis_methods_still_work_on_2d(kind, axis):
    data = DATA[0]
    actual = getattr(Array(data.tolist()), f"{kind}_axis{axis}")().to_list()
    kwargs = {"ddof": 1} if kind in ("std", "var") else {}
    np.testing.assert_allclose(actual, getattr(np, kind)(data, axis=axis, **kwargs))


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("kind", ["argmax", "argmin"])
def test_tensor_arg_reductions_on_3d(kind, axis):
    result = getattr(Tensor(Array(DATA.tolist())), kind)(axis=axis)
    expected = getattr(np, kind)(DATA, axis=axis)
    np.testing.assert_array_equal(result.data.to_numpy(), expected)
