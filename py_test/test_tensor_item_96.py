import pytest
from rmath.array import Tensor


def test_tensor_item_single_element():
    assert Tensor([3.5]).item() == 3.5
    assert float(Tensor([2.5])) == 2.5
    assert int(Tensor([2.5])) == 2


@pytest.mark.parametrize("values", [[1.0, 2.0], [[1.0, 2.0], [3.0, 4.0]], []])
def test_tensor_item_rejects_non_scalar(values):
    t = Tensor(values)
    with pytest.raises(ValueError, match="one-element"):
        t.item()
    with pytest.raises((TypeError, ValueError), match="one-element"):
        float(t)


def test_tensor_item_formatting_scalar():
    assert format(Tensor([1.25]), ".2f") == "1.25"
