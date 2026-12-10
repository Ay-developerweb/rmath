"""Auto-discover which 3D ops each backend supports."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class OpSpec3D:
    tag: str
    label: str
    category: str
    impls: Dict[str, str] = field(default_factory=dict)


def _probe(b, method_name: str, b_size: int, r_size: int, c_size: int) -> bool:
    try:
        fn = getattr(b, method_name, None)
        if fn is None:
            return False
        a = b.rand(b_size, r_size, c_size)
        if method_name in ('add', 'mul', 'matmul'):
            b_mat = b.rand(b_size, r_size, c_size)
            fn(a, b_mat)
        elif method_name == 'reshape':
            fn(a, [b_size * r_size, c_size])
        else:
            fn(a)
        return True
    except Exception:
        return False


ALL_OPS_3D: List[tuple] = [
    ("matmul", "matmul", "matrix"),
    ("transpose", "transpose", "shape"),
    ("reshape", "reshape", "shape"),
    ("flatten", "flatten", "shape"),
    ("sin", "sin()", "elementwise"),
    ("cos", "cos()", "elementwise"),
    ("exp", "exp()", "elementwise"),
    ("log", "log()", "elementwise"),
    ("tanh", "tanh()", "elementwise"),
    ("sqrt", "sqrt()", "elementwise"),
    ("abs", "abs()", "elementwise"),
    ("add", "add", "arithmetic"),
    ("mul", "mul", "arithmetic"),
    ("sum", "sum()", "reduction"),
    ("mean", "mean()", "reduction"),
    ("max", "max()", "reduction"),
    ("min", "min()", "reduction"),
    ("std", "std()", "reduction"),
    ("var", "var()", "reduction"),
    ("sum_axis0", "sum(axis=0)", "reduction_axis"),
    ("sum_axis1", "sum(axis=1)", "reduction_axis"),
    ("sum_axis2", "sum(axis=2)", "reduction_axis"),
    ("mean_axis0", "mean(axis=0)", "reduction_axis"),
    ("mean_axis1", "mean(axis=1)", "reduction_axis"),
    ("mean_axis2", "mean(axis=2)", "reduction_axis"),
    ("max_axis0", "max(axis=0)", "reduction_axis"),
    ("max_axis1", "max(axis=1)", "reduction_axis"),
    ("max_axis2", "max(axis=2)", "reduction_axis"),
    ("min_axis0", "min(axis=0)", "reduction_axis"),
    ("min_axis1", "min(axis=1)", "reduction_axis"),
    ("min_axis2", "min(axis=2)", "reduction_axis"),
    ("argmax_axis0", "argmax(axis=0)", "reduction_axis"),
    ("argmax_axis1", "argmax(axis=1)", "reduction_axis"),
    ("argmax_axis2", "argmax(axis=2)", "reduction_axis"),
    ("argmin_axis0", "argmin(axis=0)", "reduction_axis"),
    ("argmin_axis1", "argmin(axis=1)", "reduction_axis"),
    ("argmin_axis2", "argmin(axis=2)", "reduction_axis"),
]


def discover_ops_3d(backends, probe_b=4, probe_n=32) -> List[OpSpec3D]:
    ops = []
    for tag, label, cat in ALL_OPS_3D:
        spec = OpSpec3D(tag=tag, label=label, category=cat)
        for b in backends:
            if _probe(b, tag, probe_b, probe_n, probe_n):
                spec.impls[b.name] = tag
        ops.append(spec)
    return ops
