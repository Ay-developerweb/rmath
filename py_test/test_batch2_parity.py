"""Batch-2 parity: numpy interop (both orders), elementwise comparisons,
int**vector power, reflected pow, in-place fixes, and ==/!= masks."""

import numpy as np
import pytest

from rmath.vector import Vector, Vector32, VectorInt, VectorInt32

F = [1.5, -2.0, 3.25, 4.0]
I = [2, -3, 5, 7]
CLS_DATA = [
    (Vector, F, np.float64),
    (Vector32, F, np.float32),
    (VectorInt, I, np.int64),
    (VectorInt32, I, np.int32),
]
OPS = ["+", "-", "*", "/", "//", "%", "**"]
NPF = {
    "+": "add",
    "-": "subtract",
    "*": "multiply",
    "/": "true_divide",
    "//": "floor_divide",
    "%": "mod",
    "**": "power",
}
CMP_DUNDER = {
    "<": "__lt__",
    "<=": "__le__",
    ">": "__gt__",
    ">=": "__ge__",
    "==": "__eq__",
    "!=": "__ne__",
}


def rel_tol_for(cls):
    return 1e-6 if cls is Vector32 else 1e-9


# ── 1. numpy interop, both operand orders ──────────────────────────────────


@pytest.mark.parametrize("cls,data,dt", CLS_DATA)
@pytest.mark.parametrize("op", OPS)
def test_numpy_as_right_operand(cls, data, dt, op):
    v = cls(data)
    na = np.array(data, dt)
    exp = np.array([3, 4, 5, 6], np.int64) if op == "**" else na + 1
    with np.errstate(all="ignore"):
        want = getattr(np, NPF[op])(na, exp)
    got = getattr(np, NPF[op])(v, exp)  # must not raise
    assert np.allclose(
        np.asarray(got, dtype=np.float64), want.astype(np.float64),
        rtol=rel_tol_for(cls), atol=1e-12,
    )


@pytest.mark.parametrize("cls,data,dt", CLS_DATA)
@pytest.mark.parametrize("op", OPS)
def test_numpy_as_left_operand(cls, data, dt, op):
    v = cls(data)
    na = np.array(data, dt)
    if op == "**":
        # positive exponents only (numpy integer ** negative-integer is murky)
        exps = [3.0, 4.0, 5.0, 6.0] if dt in (np.float64, np.float32) else [3, 4, 5, 6]
        v = cls(exps)
        nexp = np.array(exps, dt)
    else:
        nexp = na
    with np.errstate(all="ignore"):
        want = getattr(np, NPF[op])(na, nexp)
    got = getattr(np, NPF[op])(na, v)  # must not raise
    assert np.allclose(
        np.asarray(got, dtype=np.float64), want.astype(np.float64),
        rtol=rel_tol_for(cls), atol=1e-12,
    )


def test_junk_add_still_typeerror():
    with pytest.raises(TypeError):
        Vector([1.0]) + "x"
    with pytest.raises(TypeError):
        VectorInt([1]) + "x"


# ── 2. ordered comparisons + ==/!= across all class pairs ─────────────────

CMPS = ["<", "<=", ">", ">=", "==", "!="]


@pytest.mark.parametrize("cls,data,dt", CLS_DATA)
@pytest.mark.parametrize("op", CMPS)
def test_cmp_vs_numpy_scalar(cls, data, dt, op):
    v = cls(data)
    na = np.array(data, dt)
    for s in (0, 2, -2.5):
        with np.errstate(all="ignore"):
            want = getattr(na, CMP_DUNDER[op])(s)
        got = eval("v %s s" % op)
        assert np.asarray(got, dtype=bool).tolist() == want.tolist(), (
            f"{cls.__name__} {op} {s}: got {got}, numpy {want.tolist()}"
        )


@pytest.mark.parametrize("cls_a,data_a,dt_a", CLS_DATA)
@pytest.mark.parametrize("cls_b,data_b,dt_b", CLS_DATA)
@pytest.mark.parametrize("op", CMPS)
def test_cmp_cross_class_vs_numpy(cls_a, data_a, dt_a, cls_b, data_b, dt_b, op):
    va, vb = cls_a(data_a), cls_b(data_b)
    na, nb = np.array(data_a, dt_a), np.array(data_b, dt_b)
    with np.errstate(all="ignore"):
        want = getattr(na, CMP_DUNDER[op])(nb)
    got = eval("va %s vb" % op)
    assert np.asarray(got, dtype=bool).tolist() == want.tolist(), (
        f"{cls_a.__name__} {op} {cls_b.__name__}: got {got}, numpy {want.tolist()}"
    )


@pytest.mark.parametrize("cls,data,dt", CLS_DATA)
@pytest.mark.parametrize("op", CMPS)
def test_cmp_list_and_numpy_operand(cls, data, dt, op):
    v = cls(data)
    na = np.array(data, dt)
    other = [x for x in data]
    with np.errstate(all="ignore"):
        want = getattr(na, CMP_DUNDER[op])(np.array(other, dt))
    got = eval("v %s other" % op)
    assert np.asarray(got, dtype=bool).tolist() == want.tolist()


def test_cmp_len_mismatch_raises():
    with pytest.raises(ValueError):
        Vector([1.0, 2.0]) < Vector([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        VectorInt([1, 2]) == VectorInt([1, 2, 3])
    with pytest.raises(ValueError):
        VectorInt([1, 2]) < VectorInt32([1, 2, 3])


def test_cmp_junk_raises():
    with pytest.raises(TypeError):
        Vector([1.0]) < "x"
    with pytest.raises(TypeError):
        VectorInt([1]) >= "x"
    with pytest.raises(TypeError):
        Vector([1.0]) == "x"
    with pytest.raises(TypeError):
        VectorInt([1]) != "x"


# ── 3. ==/!= elementwise masks (VectorBool since the VectorBool branch) ────


def test_int_eq_ne_elementwise():
    a, b = VectorInt([1, 2]), VectorInt([1, 3])
    assert (a == b).tolist() == [True, False]
    assert (a == a).tolist() == [True, True]  # identity-based __eq__ returned False
    assert (a != b).tolist() == [False, True]
    assert (a != a).tolist() == [False, False]

    a32, b32 = VectorInt32([1, 2]), VectorInt32([1, 3])
    assert (a32 == b32).tolist() == [True, False]
    assert (a32 == a32).tolist() == [True, True]
    assert (a32 != b32).tolist() == [False, True]


def test_float_ne_elementwise():
    assert (Vector([1.0, 2.0]) != Vector([1.0, 3.0])).tolist() == [False, True]
    assert (Vector([1.0, 2.0]) != Vector([1.0, 2.0])).tolist() == [False, False]
    assert (Vector32([1.0, 2.0]) != Vector32([1.0, 3.0])).tolist() == [False, True]
    assert (Vector32([1.0]) == Vector32([1.0])).tolist() == [True]  # __eq__ was missing


def test_eq_scalar_and_numpy():
    assert (VectorInt([1, 2]) == 2).tolist() == [False, True]
    assert (VectorInt([1, 2]) == 2.0).tolist() == [False, True]
    assert (Vector([1.0, 2.0]) != 1.0).tolist() == [False, True]
    assert (VectorInt([1, 2]) == np.array([1, 2])).tolist() == [True, True]
    assert (Vector([1.0, 2.0]) == np.array([1.0, 2.0])).tolist() == [True, True]


# ── 4. vector ** vector (int classes lacked exp arms; f64/f32 self-class too)


def test_intpow_nonneg_exact():
    assert (VectorInt([2, 3, 4]) ** VectorInt([3, 2, 3])).tolist() == [8, 9, 64]
    assert (VectorInt32([2, 3, 4]) ** VectorInt32([3, 2, 3])).tolist() == [8, 9, 64]
    assert (VectorInt32([2, 3]) ** VectorInt([3, 2])).tolist() == [8, 9]
    assert (VectorInt([2, 3]) ** VectorInt32([3, 2])).tolist() == [8, 9]


def test_intpow_negative_exp_returns_float():
    r = VectorInt([2, 4]) ** VectorInt([-1, 2])
    assert r.tolist() == pytest.approx([0.5, 16.0])
    r = VectorInt32([2, 4]) ** VectorInt32([-1, 2])
    assert r.tolist() == pytest.approx([0.5, 16.0])


def test_intpow_list_and_numpy_exp():
    assert (VectorInt([2, 3]) ** [3, 2]).tolist() == [8, 9]
    assert (VectorInt([2, 3]) ** np.array([3, 2])).tolist() == [8, 9]
    assert (VectorInt32([2, 3]) ** [3, 2]).tolist() == [8, 9]
    r = Vector([2.0, 3.0]) ** [0.5, 2.0]
    assert r.tolist() == pytest.approx([2 ** 0.5, 9.0], rel=1e-6)


def test_float_self_pow():
    assert (Vector([2.0, 3.0]) ** Vector([3.0, 2.0])).tolist() == pytest.approx([8, 9])
    assert (Vector32([2.0, 3.0]) ** Vector32([3.0, 2.0])).tolist() == pytest.approx([8, 9])


def test_pow_vs_numpy():
    a = np.array([2, 3, 4], np.int64)
    b = np.array([3, 2, 3], np.int64)
    with np.errstate(all="ignore"):
        want = np.power(a, b)
    got = VectorInt([2, 3, 4]) ** VectorInt([3, 2, 3])
    assert got.tolist() == want.tolist()


# ── 5. reflected pow: scalar/list/numpy base ** vector ────────────────────


def test_rpow_int_base():
    assert (2 ** VectorInt([3, 4])).tolist() == [8, 16]
    assert (3 ** VectorInt32([2, 3])).tolist() == [9, 27]
    r = 2 ** VectorInt([-1, 3])
    assert r.tolist() == pytest.approx([0.5, 8.0])


def test_rpow_float_base():
    r = 2.0 ** Vector([1.0, 3.0])
    assert r.tolist() == pytest.approx([2.0, 8.0])
    r = 2.0 ** Vector32([1.0, 3.0])
    assert r.tolist() == pytest.approx([2.0, 8.0])
    r = 2 ** Vector([1.0, 3.0])
    assert r.tolist() == pytest.approx([2.0, 8.0])


def test_rpow_list_base():
    assert ([2, 3] ** VectorInt([3, 2])).tolist() == [8, 9]
    assert ([2.0, 3.0] ** Vector([3.0, 2.0])).tolist() == pytest.approx([8, 9])


def test_rpow_numpy_left():
    got = np.array([2, 3]) ** VectorInt([3, 2])
    assert np.asarray(got).tolist() == [8, 9]
    got = np.array([2.0, 3.0]) ** Vector([3.0, 2.0])
    assert np.allclose(np.asarray(got), [8, 9])


# ── 6. in-place operators (mixed, self, sequences, div-by-zero) ──────────


def test_inplace_self():
    v = Vector([1.0, 2.0])
    v += v
    assert v.tolist() == [2.0, 4.0]

    v32 = Vector32([1.0, 2.0])
    v32 += v32
    assert v32.tolist() == [2.0, 4.0]

    vi = VectorInt([1, 2])
    vi += vi
    assert vi.tolist() == [2, 4]

    vi32 = VectorInt32([1, 2])
    vi32 += vi32
    assert vi32.tolist() == [2, 4]


def test_inplace_mixed_class():
    v = Vector([1.0, 2.0])
    v += VectorInt([10, 20])
    assert v.tolist() == [11.0, 22.0]

    vi = VectorInt([1, 2])
    vi += Vector([0.75, 1.5])  # in-place truncates float -> int (numpy semantics)
    assert vi.tolist() == [1, 3]

    v32 = Vector32([1.0, 2.0])
    v32 += VectorInt32([10, 20])
    assert v32.tolist() == pytest.approx([11.0, 22.0])

    vi32 = VectorInt32([1, 2])
    vi32 += VectorInt([10, 20])
    assert vi32.tolist() == [11, 22]


def test_inplace_sequences():
    v = Vector([1.0, 2.0])
    v += [10.0, 20.0]
    assert v.tolist() == [11.0, 22.0]
    v -= np.array([1.0, 2.0])
    assert v.tolist() == [10.0, 20.0]

    vi = VectorInt([1, 2])
    vi += [10, 20]
    assert vi.tolist() == [11, 22]
    vi += 1.5  # scalar float truncates in-place
    assert vi.tolist() == [12, 23]

    vi32 = VectorInt32([1, 2])
    vi32 *= np.array([3, 4])
    assert vi32.tolist() == [3, 8]


def test_inplace_div_zero_no_panic():
    v = Vector([4.0, 6.0])
    v /= [2.0, 0.0]
    assert v.tolist()[0] == 2.0
    assert np.isinf(v.tolist()[1])

    vi = VectorInt([4, 6])
    vi /= [2, 0]  # int convention: divisor 0 -> element 0 (must not panic)
    assert vi.tolist() == [2, 0]

    with pytest.raises(ZeroDivisionError):
        vi = VectorInt([1, 2])
        vi /= 0

    v = Vector([1.0, 2.0])
    v /= v  # self-division
    assert v.tolist() == [1.0, 1.0]
    vi = VectorInt([1, 2])
    vi /= vi
    assert vi.tolist() == [1, 1]


def test_inplace_len_mismatch():
    v = Vector([1.0, 2.0])
    with pytest.raises(ValueError):
        v += [1.0]
    vi = VectorInt([1, 2])
    with pytest.raises(ValueError):
        vi += [1, 2, 3]
    with pytest.raises(ValueError):
        vi *= VectorInt([1, 2, 3])


def test_inplace_result_is_same_object():
    v = Vector([1.0, 2.0])
    vid = id(v)
    v += [1.0, 1.0]
    assert id(v) == vid
    vi = VectorInt([1, 2])
    vid = id(vi)
    vi += 1
    assert id(vi) == vid
