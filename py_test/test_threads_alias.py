import threading

import pytest

from rmath.vector import Vector, Vector32, VectorInt, VectorInt32


@pytest.mark.parametrize("cls", [Vector, Vector32, VectorInt, VectorInt32])
def test_inplace_methods_accept_self(cls):
    for name, expected in [("add_", [4, 8]), ("sub_", [0, 0]), ("mul_", [4, 16]), ("div_", [1, 1])]:
        v = cls([2, 4])
        getattr(v, name)(v)
        assert list(v.to_list()) == expected, name


def test_concurrent_inplace_writes():
    shared = Vector([0.0] * 100_000)
    errors = []

    def work():
        try:
            for _ in range(100):
                shared.add_(1.0)
                shared.sum()
        except BaseException as e:  # PanicException derives from BaseException
            errors.append(repr(e))

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert shared.sum() == 8 * 100 * 100_000
