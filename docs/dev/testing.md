# Testing

## Test Suites

| Suite | Location | Tests | Speed |
|-------|----------|-------|-------|
| Primary | `py_test/` | 388 | Fast (except stats) |
| Legacy | `test/` | 16 | Fast |
| **Total** | | **404** | |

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

### py_test/ (primary)

| File | Coverage |
|------|----------|
| `test_rmath_array.py` | Array creation, ops, matmul, interop |
| `test_rmath_vector.py` | Vector ops, reductions, methods |
| `test_rmath_scalar.py` | 60+ scalar free functions |
| `test_rmath_stats.py` | Statistics (slow, ~187 tests) |
| `test_vector32.py` | Vector32 parity with Vector |
| `test_array_f32.py` | Array f32 support |
| `test_tensor_f32.py` | Tensor f32 support |
| `test_inplace_ops.py` | In-place operations |
| `test_mask_filter.py` | Mask and filter operations |
| `test_buffer_protocol.py` | Buffer protocol interop |
| `test_simd_kernels.py` | SIMD kernel correctness |
| `test_sorting_topk.py` | Sorting and topk |

### test/ (legacy)

| File | Coverage |
|------|----------|
| `test_scalar.py` | Scalar functions |
| `test_stats.py` | Statistics |
| `test_vector.py` | Vector operations |
| `demonstrate_vector.py` | Vector demo |
| `final_benchmark.py` | Benchmark script |
| `test1.py` | Misc tests |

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
