# Testing

## Test Suites

| Suite | Location | Tests | Speed |
|-------|----------|-------|-------|
| Primary | `py_test/` | ~421 | Fast (except stats) |
| Legacy | `test/` | ~50 | Fast |

## Running Tests

```bash
# All tests
pytest py_test test -x -q

# Skip slow stats tests
pytest py_test test --ignore=py_test/test_rmath_stats.py -x -q

# Single file
pytest py_test/test_rmath_array.py -x -q

# Single test
pytest py_test/test_rmath_array.py::TestArrayCreation -x -q
```

## Test Organization

| File | Coverage |
|------|----------|
| `test_rmath_array.py` | Array creation, ops, matmul, interop |
| `test_rmath_vector.py` | Vector ops, reductions, methods |
| `test_rmath_vector32.py` | Vector32 parity with Vector |
| `test_rmath_vector_int.py` | VectorInt cross-type ops |
| `test_rmath_scalar.py` | 60+ scalar free functions |
| `test_rmath_stats.py` | Statistics (slow, ~187 tests) |
| `test_rmath_nn.py` | NN activations, losses |
| `test_rmath_linalg.py` | Linear algebra |
| `test_rmath_tensor.py` | Tensor autograd |
| `test_rmath_optimizers.py` | SGD, Adam optimizers |

## Writing Tests

Tests use plain pytest, no special framework:

```python
import rmath as rm
from rmath import Array, Vector, Tensor

def test_array_creation():
    a = Array([1.0, 2.0, 3.0])
    assert a.shape == [3]
    assert a.mean() == 2.0

def test_tensor_autograd():
    a = Tensor(Array([2.0, 3.0]), requires_grad=True)
    b = a * a
    loss = b.sum()
    loss.backward()
    assert a.grad.to_list() == [[4.0, 6.0]]
```
