"""Auto-discover which 2D ops each backend supports."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional
import numpy as np
import time


@dataclass
class OpSpec2D:
    tag: str
    label: str
    category: str
    impls: Dict[str, str] = field(default_factory=dict)
    needs_square: bool = False
    needs_symmetric: bool = False


def _probe_1arg(b, method_name: str, n: int) -> bool:
    try:
        fn = getattr(b, method_name, None)
        if fn is None:
            return False
        if method_name in ('log', 'sqrt'):
            a = b.abs(b.rand(n, n)) + 1e-3
        else:
            a = b.rand(n, n)
        fn(a)
        return True
    except Exception:
        return False


def _probe_2arg(b, method_name: str, n: int) -> bool:
    try:
        fn = getattr(b, method_name, None)
        if fn is None:
            return False
        a = b.rand(n, n)
        b_mat = b.rand(n, n)
        fn(a, b_mat)
        return True
    except Exception:
        return False


def _probe_matmul(b, n: int) -> bool:
    try:
        fn = getattr(b, 'matmul', None)
        if fn is None:
            return False
        a = b.rand(n, n)
        b_mat = b.rand(n, n)
        fn(a, b_mat)
        return True
    except Exception:
        return False


def _probe_transpose(b, n: int) -> bool:
    try:
        fn = getattr(b, 'transpose', None)
        if fn is None:
            return False
        a = b.rand(n, n)
        fn(a)
        return True
    except Exception:
        return False


def _probe_reshape(b, n: int) -> bool:
    try:
        fn = getattr(b, 'reshape', None)
        if fn is None:
            return False
        a = b.rand(n, n)
        fn(a, n * n, 1)
        return True
    except Exception:
        return False


def _probe_flatten(b, n: int) -> bool:
    try:
        fn = getattr(b, 'flatten', None)
        if fn is None:
            return False
        a = b.rand(n, n)
        fn(a)
        return True
    except Exception:
        return False


def _probe_solve(b, n: int) -> bool:
    try:
        fn = getattr(b, 'solve', None)
        if fn is None:
            return False
        a = b.eye(n)
        b_vec = b.rand(n, 1)
        fn(a, b_vec)
        return True
    except Exception:
        return False


def make_spd(b, n: int):
    """Build well-conditioned SPD: (M@M.T)/(10n) + I. Avoids det overflow for large n."""
    raw = b.rand(n, n)
    spd = b.matmul(raw, b.transpose(raw))
    scaled = spd * (1.0 / (n * 10))
    return b.add(scaled, b.eye(n))


def _probe_linalg(b, method_name: str, n: int) -> bool:
    try:
        fn = getattr(b, method_name, None)
        if fn is None:
            return False
        if method_name == 'solve':
            return _probe_solve(b, n)
        a = make_spd(b, n)
        fn(a)
        return True
    except Exception:
        return False


ALL_OPS_2D: List[tuple] = [
    # (tag, label, category, needs_square, probe_type)
    # probe_type: '1arg', '2arg', 'matmul', 'transpose', 'reshape', 'flatten', 'linalg'
    ("matmul", "matmul", "matrix", True, "matmul"),
    ("transpose", "transpose", "shape", False, "transpose"),
    ("reshape", "reshape", "shape", False, "reshape"),
    ("flatten", "flatten", "shape", False, "flatten"),
    ("sin", "sin()", "elementwise", False, "1arg"),
    ("cos", "cos()", "elementwise", False, "1arg"),
    ("exp", "exp()", "elementwise", False, "1arg"),
    ("log", "log()", "elementwise", False, "1arg"),
    ("tanh", "tanh()", "elementwise", False, "1arg"),
    ("sqrt", "sqrt()", "elementwise", False, "1arg"),
    ("abs", "abs()", "elementwise", False, "1arg"),
    ("add", "add", "arithmetic", False, "2arg"),
    ("mul", "mul", "arithmetic", False, "2arg"),
    ("sum", "sum()", "reduction", False, "1arg"),
    ("mean", "mean()", "reduction", False, "1arg"),
    ("max", "max()", "reduction", False, "1arg"),
    ("min", "min()", "reduction", False, "1arg"),
    ("std", "std()", "reduction", False, "1arg"),
    ("var", "var()", "reduction", False, "1arg"),
    ("sum_axis0", "sum(axis=0)", "reduction_axis", False, "1arg"),
    ("sum_axis1", "sum(axis=1)", "reduction_axis", False, "1arg"),
    ("mean_axis0", "mean(axis=0)", "reduction_axis", False, "1arg"),
    ("mean_axis1", "mean(axis=1)", "reduction_axis", False, "1arg"),
    ("max_axis0", "max(axis=0)", "reduction_axis", False, "1arg"),
    ("max_axis1", "max(axis=1)", "reduction_axis", False, "1arg"),
    ("min_axis0", "min(axis=0)", "reduction_axis", False, "1arg"),
    ("min_axis1", "min(axis=1)", "reduction_axis", False, "1arg"),
    ("argmax_axis0", "argmax(axis=0)", "reduction_axis", False, "1arg"),
    ("argmax_axis1", "argmax(axis=1)", "reduction_axis", False, "1arg"),
    ("argmin_axis0", "argmin(axis=0)", "reduction_axis", False, "1arg"),
    ("argmin_axis1", "argmin(axis=1)", "reduction_axis", False, "1arg"),
    ("trace", "trace()", "linalg", True, "linalg"),
    ("norm_frobenius", "frobenius_norm", "linalg", True, "linalg"),
    ("inv", "inv()", "linalg", True, "linalg"),
    ("det", "det()", "linalg", True, "linalg"),
    ("slogdet", "slogdet()", "linalg", True, "linalg"),
    ("svd", "svd()", "linalg", True, "linalg"),
    ("eigh", "eigh()", "linalg", True, "linalg"),
    ("qr", "qr()", "linalg", True, "linalg"),
    ("solve", "solve()", "linalg", True, "linalg"),
    ("cholesky", "cholesky()", "linalg", True, "linalg"),
]


def discover_ops_2d(backends, probe_n=128) -> List[OpSpec2D]:
    ops = []
    for tag, label, cat, needs_square, probe_type in ALL_OPS_2D:
        spec = OpSpec2D(tag=tag, label=label, category=cat, needs_square=needs_square)
        for b in backends:
            ok = False
            if probe_type == "1arg":
                ok = _probe_1arg(b, tag, probe_n)
            elif probe_type == "2arg":
                ok = _probe_2arg(b, tag, probe_n)
            elif probe_type == "matmul":
                ok = _probe_matmul(b, probe_n)
            elif probe_type == "transpose":
                ok = _probe_transpose(b, probe_n)
            elif probe_type == "reshape":
                ok = _probe_reshape(b, probe_n)
            elif probe_type == "flatten":
                ok = _probe_flatten(b, probe_n)
            elif probe_type == "linalg":
                ok = _probe_linalg(b, tag, probe_n)
            if ok:
                spec.impls[b.name] = tag
        ops.append(spec)
    return ops
