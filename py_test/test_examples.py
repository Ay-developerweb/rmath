"""The scripts in examples/ must keep working and actually learn."""
import importlib.util
import pathlib

import numpy as np

EXAMPLES = pathlib.Path(__file__).resolve().parents[1] / "examples"


def load(name):
    spec = importlib.util.spec_from_file_location(f"example_{name}", EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_xor_learns():
    result = load("xor").main(verbose=False)
    assert result["loss"] < 0.01
    assert [round(p) for p in result["predictions"]] == [0, 1, 1, 0]


def test_linear_regression_recovers_the_weights():
    result = load("linear_regression").main(verbose=False)
    np.testing.assert_allclose(result["weights"], [3.0, -2.0], atol=0.05)
    assert abs(result["bias"] - 0.5) < 0.05


def test_logistic_regression_separates_the_blobs():
    assert load("logistic_regression").main(verbose=False)["accuracy"] >= 0.97


def test_blob_classifier_is_accurate():
    assert load("classify_blobs").main(verbose=False)["accuracy"] >= 0.95


def test_curve_fitting_follows_sin():
    assert load("curve_fitting").main(verbose=False)["loss"] < 0.01


def test_circles_are_separated_by_the_mlp():
    assert load("classify_circles").main(verbose=False)["accuracy"] >= 0.95


def test_minibatch_training_validates_well():
    assert load("minibatch_training").main(verbose=False)["val_accuracy"] >= 0.93
