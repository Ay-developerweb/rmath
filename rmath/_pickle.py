"""Pickle and copy support for `Array` and the `Vector` types."""
import copyreg

from .array import Array
from .vector import Vector, Vector32, VectorInt, VectorInt32


def _restore_array(values, shape, dtype):
    if values:
        out = Array(values).reshape(list(shape))
    else:
        out = Array.zeros(*shape)
    return out.to_f32() if dtype == "float32" else out


def _restore_vector(cls, values):
    return cls(values)


def _reduce_array(a):
    return _restore_array, (a.to_flat_list(), tuple(a.shape), a.dtype)


def _reduce_vector(v):
    return _restore_vector, (type(v), v.to_list())


copyreg.pickle(Array, _reduce_array)
for _cls in (Vector, Vector32, VectorInt, VectorInt32):
    copyreg.pickle(_cls, _reduce_vector)
