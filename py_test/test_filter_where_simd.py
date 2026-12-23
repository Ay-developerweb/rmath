import math

import pytest

import rmath as rm


def _matches(value, op, threshold):
    if op == "lt":
        return value < threshold
    if op == "gt":
        return value > threshold
    if op == "le":
        return value <= threshold
    if op == "ge":
        return value >= threshold
    if op == "eq":
        return value == threshold
    if op == "ne":
        return value != threshold
    raise AssertionError(op)


@pytest.mark.parametrize("size", [0, 1, 3, 4, 63, 64, 65, 127, 128, 129, 257, 249_999, 250_001])
@pytest.mark.parametrize("mode", ["all", "any"])
def test_filter_where_f64_matches_python_comparisons_at_word_boundaries(size, mode):
    values = [float((i % 13) - 6) for i in range(size)]
    secondary = [float((i % 9) - 4) for i in range(size)]
    if size > 0:
        values[0] = math.nan
    data = rm.Vector([float(i) for i in range(size)])
    first = rm.Vector(values)
    second = rm.Vector(secondary)
    conditions = [
        (first, "lt", -2.0),
        (first, "gt", 0.0),
        (second, "le", 1.0),
        (second, "ge", -1.0),
        (first, "eq", 3.0),
        (first, "ne", 2.0),
    ]

    expected = []
    for i in range(size):
        results = [
            _matches(values[i], "lt", -2.0),
            _matches(values[i], "gt", 0.0),
            _matches(secondary[i], "le", 1.0),
            _matches(secondary[i], "ge", -1.0),
            _matches(values[i], "eq", 3.0),
            _matches(values[i], "ne", 2.0),
        ]
        keep = all(results) if mode == "all" else any(results)
        if keep:
            expected.append(float(i))

    actual = data.filter_where(conditions, mode=mode).to_list()
    assert actual == expected


def test_multi_filter_where_f64_uses_same_simd_mask_semantics():
    values = [float((i % 17) - 8) for i in range(129)]
    other = [float((i % 11) - 5) for i in range(129)]
    values[64] = math.nan
    condition_a = rm.Vector(values)
    condition_b = rm.Vector(other)
    vectors = [rm.Vector([float(i) for i in range(129)]), rm.Vector(values)]
    conditions = [(condition_a, "ge", -2.0), (condition_b, "lt", 3.0)]

    expected_indices = [
        i for i in range(129)
        if values[i] >= -2.0 and other[i] < 3.0
    ]
    results = rm.Vector.multi_filter_where(vectors, conditions, mode="all")
    assert results[0].to_list() == [float(i) for i in expected_indices]
    assert results[1].to_list() == [values[i] for i in expected_indices]


@pytest.mark.parametrize("mode", ["all", "any"])
def test_filter_where_f64_preserves_empty_and_mismatched_condition_behavior(mode):
    data = rm.Vector([1.0, 2.0, 3.0])
    assert data.filter_where([], mode=mode).to_list() == [1.0, 2.0, 3.0]

    with pytest.raises(ValueError, match="condition vectors must match"):
        data.filter_where([(rm.Vector([1.0]), "gt", 0.0)], mode=mode)
