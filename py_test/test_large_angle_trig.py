import numpy as np
import pytest

import rmath as rm

ANGLES = [0.5, -3.0, 127.0, 129.0, 1e5, 1e6 + 1, -1e8 - 3, 1e15, 1e18, -1e22, 1e300]


@pytest.mark.parametrize("name", ["sin", "cos"])
@pytest.mark.parametrize("n", [3, 64])
def test_float64_trig_matches_numpy(name, n):
    x = np.resize(np.array(ANGLES), n)
    want = getattr(np, name)(x)
    for data in (rm.Vector(x.tolist()), rm.Array(x.tolist())):
        got = np.array(getattr(data, name)().to_numpy())
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)


@pytest.mark.parametrize("name", ["sin", "cos"])
def test_float32_trig_matches_numpy(name):
    x = np.resize(np.array(ANGLES[:8], dtype=np.float32), 64)
    got = getattr(rm.Vector32.from_numpy(x), name)().to_numpy()
    np.testing.assert_allclose(got, getattr(np, name)(x), rtol=0, atol=2e-6)
