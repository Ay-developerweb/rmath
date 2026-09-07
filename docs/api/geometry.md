# rmath.geometry

Computational geometry functions.

```python
from rmath.geometry import Quaternion, cdist
from rmath import Vector

q = Quaternion(0.0, 0.0, 0.0, 1.0)  # identity quaternion
```

## Classes

| Class | Description |
|-------|-------------|
| `Quaternion` | Unit quaternion for rotations |

## Functions

| Function | Description |
|----------|-------------|
| `distance(a, b)` | Euclidean distance between two points |
| `cdist(XA, XB)` | Pairwise distances between two sets of points |
| `is_point_in_polygon(point, polygon)` | Point-in-polygon test |
| `convex_hull(points)` | Convex hull (Andrew's monotone chain) |
