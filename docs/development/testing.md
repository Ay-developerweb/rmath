# Testing

## Test Suites

| Location | Count | Purpose |
|----------|-------|---------|
| `py_test/` | ~421 tests | Primary test suite |
| `test/` | ~50 tests | Legacy tests |

## Running Tests

```bash
# All tests
pytest py_test test -q

# Specific module
pytest py_test/test_rmath_vector.py -q

# With output
pytest py_test/test_rmath_stats.py -s

# Stop on first failure
pytest py_test test -x

# Verbose
pytest py_test test -v
```

## Test Structure

Each module has a corresponding test file:

| Module | Test File |
|--------|-----------|
| `rmath.scalar` | `py_test/test_rmath_scalar.py` |
| `rmath.vector` | `py_test/test_rmath_vector.py` |
| `rmath.array` | `py_test/test_rmath_array.py` |
| `rmath.stats` | `py_test/test_rmath_stats.py` |
| `rmath.linalg` | `py_test/test_rmath_linalg.py` |
| `rmath.special` | `py_test/test_rmath_special.py` |
| `rmath.geometry` | `py_test/test_rmath_geometry.py` |
| `rmath.signal` | `py_test/test_rmath_signal.py` |
| `rmath.nn` | `py_test/test_rmath_nn.py` |
| `rmath.calculus` | `py_test/test_rmath_calculus.py` |

## Writing Tests

### Numerical tests

Use tolerance comparisons, not exact equality:

```python
def test_mean():
    data = [1.0, 2.0, 3.0]
    assert rs.mean(data) == pytest.approx(2.0)
```

### Error tests

```python
def test_empty_raises():
    with pytest.raises(ValueError, match="mean requires at least one element"):
        rs.mean([])
```

### Vector/Array tests

Test both list and Vector/Array inputs:

```python
def test_mean_vector():
    data = [1.0, 2.0, 3.0]
    v = Vector(data)
    assert rs.mean(v) == pytest.approx(rs.mean(data))
```

## CI

GitHub Actions runs on every push/PR:
1. `cargo fmt --check`
2. `cargo clippy`
3. `cargo test`
4. `maturin develop --release`
5. `pytest py_test test -x -q`

See `.github/workflows/publish.yml` for release builds.
