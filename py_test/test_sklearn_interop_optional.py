"""Optional scikit-learn interoperability smoke tests.

These are integration tests, not required rmath runtime dependencies.
"""
import numpy as np
import pytest

sklearn = pytest.importorskip("sklearn")
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from rmath.array import Array


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rmath_array_as_sklearn_training_input(dtype):
    rng = np.random.default_rng(2026)
    x = rng.normal(size=(128, 4)).astype(dtype)
    y = (x.astype(np.float64) @ np.array([1.5, -2.0, 0.25, 3.0]) + 0.75)
    native = Array(x)
    exported = native.to_numpy(copy=False)
    np.testing.assert_allclose(exported, x, rtol=0, atol=0)
    model = LinearRegression().fit(exported, y)
    np.testing.assert_allclose(model.coef_, [1.5, -2.0, 0.25, 3.0], rtol=1e-5, atol=1e-5)
    assert mean_squared_error(y, model.predict(exported)) < 1e-9


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rmath_array_roundtrip_from_sklearn_predictions(dtype):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(64, 3)).astype(dtype)
    y = 2 * x[:, 0] - x[:, 1] + 0.5
    model = LinearRegression().fit(x, y)
    predictions = model.predict(x)
    native = Array(predictions)
    np.testing.assert_allclose(native.to_numpy(), predictions, rtol=0, atol=0)
