# rmath.geometry

Computational geometry — 1 class, 10 functions.

```python
import rmath.geometry as geo
```

## Classes

### Quaternion

Quaternion for 3D rotations.

```python
q = geo.Quaternion(0.0, 0.0, 0.0, 1.0)  # w, x, y, z
```

## Distance Functions

| Function | Signature | Description |
|----------|-----------|-------------|
| `euclidean_distance` | `(a, b) -> float` | Euclidean distance |
| `manhattan_distance` | `(a, b) -> float` | Manhattan (L1) distance |
| `minkowski_distance` | `(a, b, p) -> float` | Minkowski (Lp) distance |
| `cdist` | `(X, Y, metric) -> Array` | Pairwise distances between two sets |

## Similarity & Projections

| Function | Signature | Description |
|----------|-----------|-------------|
| `cosine_similarity` | `(a, b) -> float` | Cosine similarity |
| `angle_between` | `(a, b) -> float` | Angle between vectors (radians) |
| `cross_product` | `(a, b) -> Vector` | Cross product (3D) |
| `projection` | `(a, b) -> Vector` | Projection of a onto b |

## Spatial

| Function | Signature | Description |
|----------|-----------|-------------|
| `convex_hull` | `(points) -> Array` | Convex hull vertices |
| `is_point_in_polygon` | `(point, polygon) -> bool` | Point-in-polygon test |

## Usage

```python
import rmath.geometry as geo
from rmath import Vector

a = Vector([1.0, 0.0, 0.0])
b = Vector([0.0, 1.0, 0.0])

print(geo.euclidean_distance(a, b))    # 1.4142...
print(geo.cosine_similarity(a, b))     # 0.0
print(geo.cross_product(a, b))         # Vector([0.0, 0.0, 1.0])
print(geo.angle_between(a, b))         # 1.5708... (π/2)
```
