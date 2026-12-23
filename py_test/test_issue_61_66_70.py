"""Regression coverage for issues #61, #66, and #70."""

import math

import pytest
import rmath as rm


@pytest.mark.parametrize("name", ["sin", "cos", "tan"])
@pytest.mark.parametrize("value", [float("inf"), float("-inf")])
def test_trigonometric_functions_reject_infinite_inputs(name, value):
    with pytest.raises(ValueError, match="input must be finite"):
        getattr(rm.scalar, name)(value)


@pytest.mark.parametrize("name", ["sin", "cos", "tan"])
def test_trigonometric_functions_preserve_finite_and_nan_semantics(name):
    fn = getattr(rm.scalar, name)
    assert fn(0.5) == pytest.approx(getattr(math, name)(0.5))
    assert math.isnan(fn(float("nan")))


@pytest.mark.parametrize(
    "name",
    [
        "cholesky", "det", "eigh", "inv", "pseudo_inv", "qr",
        "rank", "slogdet", "solve", "svd", "transpose",
    ],
)
def test_linalg_public_functions_have_docstrings(name):
    assert getattr(rm.linalg, name).__doc__


@pytest.mark.parametrize(
    "name",
    [
        "batch_norm", "bce_with_logits_loss", "binary_cross_entropy",
        "binary_cross_entropy_with_logits", "cross_entropy_loss", "dropout",
        "gelu", "huber_loss", "kl_div", "l1_loss", "layer_norm",
        "leaky_relu", "mae_loss", "mse_loss", "nll_loss", "relu",
        "sigmoid", "smooth_l1_loss", "softmax",
    ],
)
def test_nn_public_functions_have_docstrings(name):
    assert getattr(rm.nn, name).__doc__
