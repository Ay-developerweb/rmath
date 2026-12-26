from rmath.array import Array


def test_is_prime_returns_shaped_boolean_array():
    a = Array([[2.0, 3.0, 4.0], [5.0, 9.0, 11.0]])
    result = a.is_prime()
    assert tuple(result.shape) == (2, 3)
    assert result.tolist() == [[True, True, False], [True, False, True]]


def test_is_prime_rejects_nonintegers_and_nonfinite():
    a = Array([2.5, -3.0, 0.0, 1.0, 2.0, float("nan"), float("inf")])
    assert a.is_prime().tolist() == [False, False, False, False, True, False, False]
