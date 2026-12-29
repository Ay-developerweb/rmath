import pytest

from rmath import stats
from rmath.array import SGD, Adam, Tensor
from rmath.nn.optim import AdamW
from rmath.scalar import Scalar


@pytest.mark.parametrize("optimizer", [SGD, Adam, AdamW])
@pytest.mark.parametrize("lr", [-1.0, float("nan"), float("inf")])
def test_bad_learning_rate_raises(optimizer, lr):
    with pytest.raises(ValueError):
        optimizer([Tensor([1.0], requires_grad=True)], lr=lr)


def test_harmonic_mean_rejects_negative_values():
    with pytest.raises(ValueError):
        stats.harmonic_mean([-1.0, 2.0])


def test_scalar_operands():
    a = Scalar(6.0)
    for other in (Scalar(2.0), 2.0, 2):
        assert float(a + other) == 8.0
        assert float(a / other) == 3.0
        assert a > other
    with pytest.raises(TypeError):
        a + "x"
