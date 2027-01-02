"""Lazy pipelines give the same values as the eager methods."""
import pytest

from rmath import array as ra

np = pytest.importorskip("numpy")

# around the block size (2048), the parallel threshold (8192) and short tails
SIZES = [1, 31, 33, 2047, 2048, 2049, 8191, 8192, 10_007]


def source(n, dtype):
    a = ra.Array.from_numpy(np.linspace(-3.0, 3.0, n).reshape(1, n))
    return a.astype("float32") if dtype == "float32" else a


def chain(x):
    return x.sin().add(0.5).exp().mul(2.0).cos().abs().pow(1.5).sigmoid()


def expected(x):
    v = np.abs(np.cos(np.exp(np.sin(x) + 0.5) * 2.0)) ** 1.5
    return 1.0 / (1.0 + np.exp(-v))


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("n", SIZES)
def test_execute_and_sum(n, dtype):
    a = source(n, dtype)
    want = expected(np.asarray(a, dtype=np.float64))
    got = np.asarray(chain(a.lazy()).execute())
    assert got.dtype == np.dtype(dtype)
    np.testing.assert_allclose(got, want.astype(dtype), rtol=1e-6 if dtype == "float32" else 1e-12)
    assert chain(a.lazy()).sum() == pytest.approx(want.sum(), rel=1e-12)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_transposed_view(dtype):
    a = ra.Array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    t = (a.astype("float32") if dtype == "float32" else a).transpose()
    assert t.lazy().add(1.0).sum() == 27.0
    assert np.asarray(t.lazy().add(1.0).execute()).tolist() == [[2.0, 5.0], [3.0, 6.0], [4.0, 7.0]]
    assert np.asarray(t.lazy().add(1.0).load_rows(1, 2)).tolist() == [[3.0, 6.0]]


def test_nan_and_infinity():
    x = [float("nan"), float("inf"), float("-inf"), 0.0] * 20
    a = ra.Array(x)
    for name in ("sin", "cos", "exp", "sigmoid", "abs"):
        lazy = np.asarray(getattr(a.lazy(), name)().execute())
        eager = np.asarray(getattr(a, name)())
        np.testing.assert_array_equal(lazy, eager)


def test_file_chunks(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("1,2\n3,4\n5,6\n")
    chunks = [np.asarray(c).tolist() for c in ra.LazyArray.open(str(path)).mul(2.0).chunks(2)]
    assert chunks == [[[2.0, 4.0], [6.0, 8.0]], [[10.0, 12.0]]]


@pytest.mark.parametrize("p", [2.0, 3.0, 0.5, -1.0, 1.0, 2.5])
def test_pow_matches_eager(p):
    a = ra.Array([-2.0, -0.0, 0.0, 4.0, float("inf"), float("-inf"), float("nan")])
    np.testing.assert_array_equal(np.asarray(a.lazy().pow(p).execute()), np.asarray(a.pow(p)))
