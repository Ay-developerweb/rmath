import sys
sys.path.insert(0, '.')
from rmath.vector import Vector, Vector32, VectorInt, VectorInt32, Int32Vector

v = Vector([1.0, 2.0])
v32 = Vector32([1.0, 2.0])
i64 = VectorInt([1, 2])
i32 = VectorInt32([1, 2])

assert (i32 + i32).tolist() == [2, 4]
assert isinstance(i32 + i64, VectorInt) and (i32 + i64).tolist() == [2, 4]
assert isinstance(i64 + i32, VectorInt) and (i64 + i32).tolist() == [2, 4]
assert (i32 * 3).tolist() == [3, 6]
assert (i32.astype('int64')).dtype == 'int64'
assert (v.astype('int32')).dtype == 'int32'
assert Int32Vector is VectorInt32
assert VectorInt32.zeros(3).tolist() == [0, 0, 0]

a = VectorInt([1, 2])
a += VectorInt32([10, 20])
assert a.tolist() == [11, 22]
# cross-class in-place is allowed (numpy same-kind casting): i64 -> i32 truncates
b = VectorInt32([1, 2])
b += VectorInt([10, 20])
assert b.tolist() == [11, 22]
b = VectorInt32([1, 2])
b += VectorInt([2**40, 0])  # 2**40 low 32 bits == 0 -> truncates to 0
assert b.tolist() == [1, 2]

print('SMOKE OK')
