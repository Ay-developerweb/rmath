"""copy() of a view is independent of the array it came from."""
import pytest

import rmath.array as ra


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_view_copy_is_independent(dtype):
    a = ra.Array.arange(0, 300, 1).reshape([100, 3]).astype(dtype)
    column = a[:, 1].copy()
    transposed = a.t().copy()
    a[0, 1] = 999
    assert column.dtype == transposed.dtype == dtype
    assert column.shape == (100,) and transposed.shape == (3, 100)
    assert column[0] == 1.0
    assert transposed.to_list()[1][:2] == [1.0, 4.0]
