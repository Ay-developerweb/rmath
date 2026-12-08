""""Blocked QR regression coverage for tall-skinny and boundary shapes."""

import numpy as np
import pytest

from rmath.array import Array


_CASES = [
    ((100_000, 100), "reduced"),
    ((5_000, 40), "reduced"),
    ((300, 300), "reduced"),
    ((300, 300), "complete"),
    ((200, 10), "complete"),
    ((7, 3), "reduced"),
    ((7, 3), "complete"),
    ((1, 1), "reduced"),
    ((1, 1), "complete"),
]


@pytest.mark.parametrize("shape,mode", _CASES)
def test_qr_reconstruction_orthogonality_and_r_convention(shape, mode):
    rows, cols = shape
    seed = rows * 31 + cols * 7 + (0 if mode == "reduced" else 1)
    rng = np.random.default_rng(seed)
    source = rng.standard_normal(shape)

    a = Array.from_numpy(source)
    q, r = a.qr(mode=mode)

    q_np = q.to_numpy()
    r_np = r.to_numpy()
    q_ref, r_ref = np.linalg.qr(source, mode=mode)

    assert q_np.shape == q_ref.shape
    assert r_np.shape == r_ref.shape

    # Factorization must reconstruct the original input.
    reconstructed = q.matmul(r).to_numpy()
    np.testing.assert_allclose(reconstructed, source, rtol=1e-10, atol=1e-10)

    # Q must be orthogonal in both reduced and complete modes.
    gram = q.transpose().matmul(q).to_numpy()
    np.testing.assert_allclose(
        gram, np.eye(q_np.shape[1]), rtol=1e-10, atol=1e-10
    )

    # R is upper trapezoidal (upper triangular for square cases).
    np.testing.assert_allclose(np.tril(r_np, k=-1), 0.0, rtol=0.0, atol=1e-12)

    # QR is unique up to paired row/column sign flips. Align each R row
    # to NumPy's diagonal convention before comparing the full factor.
    diagonal = min(r_np.shape[0], r_np.shape[1])
    row_signs = np.ones(r_ref.shape[0])
    for i in range(diagonal):
        if r_np[i, i] * r_ref[i, i] < 0.0:
            row_signs[i] = -1.0
    np.testing.assert_allclose(
        r_np, row_signs[:, None] * r_ref, rtol=1e-10, atol=1e-10
    )
