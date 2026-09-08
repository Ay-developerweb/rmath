# rmath.geometry

Distance metrics, vector operations, spatial algorithms, and quaternions.

```python
from rmath.geometry import euclidean_distance, cross_product, convex_hull
from rmath import Vector

a = Vector([1.0, 2.0, 3.0])
b = Vector([4.0, 5.0, 6.0])
print(euclidean_distance(a, b))  # 5.196...
```

## Distance Metrics

### euclidean_distance(a, b) -> float

Euclidean (L2) distance between two vectors.

```python
from rmath.geometry import euclidean_distance
from rmath import Vector

euclidean_distance(Vector([1,2,3]), Vector([4,5,6]))  # 5.1961...
```

### manhattan_distance(a, b) -> float

Manhattan (L1) distance: sum of absolute differences.

```python
from rmath.geometry import manhattan_distance
from rmath import Vector

manhattan_distance(Vector([1,2,3]), Vector([4,5,6]))  # 9.0
```

### minkowski_distance(a, b, p) -> float

Minkowski (Lp) distance. `p=2` is Euclidean, `p=1` is Manhattan.

```python
from rmath.geometry import minkowski_distance
from rmath import Vector

minkowski_distance(Vector([1,2,3]), Vector([4,5,6]), 2)  # 5.1961...
```

### cdist(a, b) -> Array

Pairwise Euclidean distance matrix between two sets of points. `a` is M x D, `b` is N x D, returns M x N.

```python
from rmath.geometry import cdist
from rmath import Array

a = Array([[0.0, 0.0], [1.0, 1.0]])
b = Array([[1.0, 0.0], [0.0, 1.0]])
print(cdist(a, b))
# Array([[1.0, 1.0], [1.0, 1.0]])
```

---

## Vector Operations

### cross_product(a, b) -> Vector

Cross product (3D vectors).

```python
from rmath.geometry import cross_product
from rmath import Vector

cross_product(Vector([1,0,0]), Vector([0,1,0]))  # Vector([0, 0, 1])
```

### projection(v, target) -> Vector

Project `v` onto `target`.

```python
from rmath.geometry import projection
from rmath import Vector

projection(Vector([1,2,3]), Vector([4,5,6]))
# Vector([1.6623, 2.0779, 2.4935])
```

### angle_between(a, b) -> float

Angle between two vectors in radians.

```python
from rmath.geometry import angle_between
from rmath import Vector

angle_between(Vector([1,2,3]), Vector([4,5,6]))  # 0.2257...
```

### cosine_similarity(a, b) -> float

Cosine similarity: dot(a,b) / (|a| * |b|).

```python
from rmath.geometry import cosine_similarity
from rmath import Vector

cosine_similarity(Vector([1,2,3]), Vector([4,5,6]))  # 0.9746...
```

---

## Spatial Algorithms

### is_point_in_polygon(x, y, poly_x, poly_y) -> bool

Ray casting algorithm. Point is inside or on boundary.

```python
from rmath.geometry import is_point_in_polygon

is_point_in_polygon(1, 1, [0,2,2,0], [0,0,2,2])  # True
is_point_in_polygon(3, 3, [0,2,2,0], [0,0,2,2])  # False
```

### convex_hull(points) -> hull

Monotone Chain algorithm. Accepts Array (N x 2) or two lists.

```python
from rmath.geometry import convex_hull
from rmath import Array

# With lists
hx, hy = convex_hull([0,1,2,1,0], [0,2,0,1,0])

# With Array
pts = Array([[0.0,0.0], [1.0,2.0], [2.0,0.0], [1.0,1.0]])
hull = convex_hull(pts)
# Array([[0,0], [2,0], [1,2]])
```

---

## Quaternion

Rotation in 3D space using quaternions.

```python
from rmath.geometry import Quaternion
from rmath import Vector

q = Quaternion(1.0, 0.0, 0.0, 0.0)  # identity rotation
print(repr(q))  # Quaternion(w=1, x=0, y=0, z=0)
```

- `Quaternion(w, x, y, z)` — constructor
- `q.norm()` -> float — quaternion norm
- `q.normalize()` -> Quaternion — unit quaternion
- `q.rotate_vector(v)` -> Vector — rotate 3D vector

```python
from rmath.geometry import Quaternion
from rmath import Vector

q = Quaternion(0.0, 1.0, 0.0, 0.0)  # 180 deg around x-axis
q_norm = q.normalize()
v = q_norm.rotate_vector(Vector([1.0, 0.0, 0.0]))
print(v)  # Vector([1.0, 0.0, 0.0])
```
