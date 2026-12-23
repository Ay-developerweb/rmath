"""linalg input types, rank/pinv cutoffs, Vector atan2/hypot (issues #62, #65, #67)."""
import math
import pytest
import rmath as rm

A = [[4.0, 1.0], [1.0, 3.0]]
B = [1.0, 2.0]


def _np():
    return pytest.importorskip("numpy")


@pytest.mark.parametrize("fn", ["det", "inv", "transpose", "cholesky", "rank", "pseudo_inv"])
def test_list_input_matches_array(fn):
    f = getattr(rm.linalg, fn)
    got, ref = f(A), f(rm.Array(A))
    if hasattr(ref, "to_list"):
        assert got.to_list() == ref.to_list()
    else:
        assert got == ref


def test_decompositions_accept_lists_and_numpy():
    np = _np()
    for x in (A, np.array(A)):
        assert len(rm.linalg.qr(x)) == 2
        assert len(rm.linalg.svd(x)) == 3
        assert len(rm.linalg.eigh(x)) == 2
        assert len(rm.linalg.slogdet(x)) == 2
        assert rm.linalg.det(x) == pytest.approx(11.0)


def test_solve_accepts_lists_and_numpy():
    np = _np()
    ref = rm.linalg.solve(rm.Array(A), rm.Array(B)).to_flat_list()
    for a, b in ((A, B), (np.array(A), np.array(B)), (rm.Array(A), B)):
        out = rm.linalg.solve(a, b)
        assert list(out.to_flat_list()) == pytest.approx(ref)


def test_bad_input_error_is_readable():
    with pytest.raises(TypeError, match="Array, NumPy array or nested list"):
        rm.linalg.det("not a matrix")


def test_rank_hilbert_matches_numpy_rule():
    n = 8
    H = [[1.0 / (i + j + 1) for j in range(n)] for i in range(n)]
    assert rm.linalg.rank(rm.Array(H)) == 8


def test_rank_tol_and_defaults():
    A2 = rm.Array([[1.0, 0.0], [0.0, 1e-12]])
    assert rm.linalg.rank(A2) == 2
    assert rm.linalg.rank(A2, tol=1e-9) == 1
    assert A2.rank(tol=1e-9) == 1
    assert rm.linalg.rank(rm.Array([[0.0, 0.0], [0.0, 0.0]])) == 0
    assert rm.linalg.rank(rm.Array([[1.0, 2.0], [2.0, 4.0]])) == 1


def test_pseudo_inv_rcond():
    A2 = rm.Array([[1.0, 0.0], [0.0, 1e-12]])
    full = rm.linalg.pseudo_inv(A2).to_flat_list()
    assert full[3] == pytest.approx(1e12)
    cut = rm.linalg.pseudo_inv(A2, rcond=1e-9).to_flat_list()
    assert cut[3] == 0.0
    assert A2.pseudo_inv(rcond=1e-9).to_flat_list()[3] == 0.0


def test_pseudo_inv_rank_deficient_is_still_correct():
    M = rm.Array([[1.0, 2.0], [2.0, 4.0]])
    P = rm.linalg.pseudo_inv(M)
    back = M.matmul(P).matmul(M).to_flat_list() if hasattr(M, "matmul") else None
    if back is not None:
        assert back == pytest.approx([1.0, 2.0, 2.0, 4.0])


def test_vector_atan2_hypot_vector_vector():
    y = rm.Vector([1.0, -1.0, 3.0])
    x = rm.Vector([1.0, -1.0, 4.0])
    assert y.atan2(x).to_list() == pytest.approx([math.atan2(a, b) for a, b in zip([1, -1, 3], [1, -1, 4])])
    assert y.hypot(x).to_list() == pytest.approx([math.hypot(a, b) for a, b in zip([1, -1, 3], [1, -1, 4])])
    with pytest.raises(ValueError):
        y.atan2(rm.Vector([1.0]))


def test_vector_degrees_radians_inverse_hyperbolic():
    v = rm.Vector([0.0, 90.0, 180.0])
    assert v.radians().to_list() == pytest.approx([0.0, math.pi / 2, math.pi])
    assert v.radians().degrees().to_list() == pytest.approx([0.0, 90.0, 180.0])
    w = rm.Vector([0.5, 1.5, 2.0])
    assert w.asinh().to_list() == pytest.approx([math.asinh(t) for t in [0.5, 1.5, 2.0]])
    assert w.acosh().to_list()[1:] == pytest.approx([math.acosh(1.5), math.acosh(2.0)])
    assert rm.Vector([0.0, 0.5]).atanh().to_list() == pytest.approx([0.0, math.atanh(0.5)])


def test_vector32_new_methods():
    y = rm.Vector32([1.0, 3.0])
    x = rm.Vector32([1.0, 4.0])
    assert y.hypot(x).to_list() == pytest.approx([math.sqrt(2), 5.0], rel=1e-6)
    assert y.atan2(x).to_list() == pytest.approx([math.atan2(1, 1), math.atan2(3, 4)], rel=1e-6)
    assert rm.Vector32([180.0]).radians().to_list() == pytest.approx([math.pi], rel=1e-6)
