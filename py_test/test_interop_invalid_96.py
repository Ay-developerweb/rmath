import pytest
from rmath.array import Array


def test_from_torch_rejects_none():
    with pytest.raises(TypeError, match="torch.Tensor"):
        Array.from_torch(None)


def test_from_jax_rejects_none():
    with pytest.raises(TypeError, match="not None"):
        Array.from_jax(None)
