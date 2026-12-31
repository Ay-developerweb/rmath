"""arange and linspace give 1-D arrays."""
import rmath.array as ra


def test_shapes():
    assert ra.arange(0, 3, 1).shape == (3,)
    assert ra.Array.arange(0, 3, 1).shape == (3,)
    assert ra.Array.range(0, 3, 1).shape == (3,)
    assert ra.Array.linspace(0, 1, 5).shape == (5,)
    assert ra.Array.linspace(0, 1, 1).shape == (1,)
    assert ra.Array.linspace(0, 1, 0).shape == (0,)
    assert ra.arange(0, 0, 1).shape == (0,)


def test_row_matrix_is_one_reshape_away():
    assert ra.arange(0, 3, 1).reshape([1, -1]).shape == (1, 3)


def test_stacks_as_a_column():
    out = ra.column_stack([ra.arange(0, 3, 1), ra.ones(3)])
    assert out.to_list() == [[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]]
