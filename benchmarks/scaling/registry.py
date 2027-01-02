"""
scaling/registry.py
========================
Auto-discovery: which operations can each backend perform?
Matching:       pair up equivalent operations across backends for fair comparison.

Design: impls stores METHOD NAMES (strings), not bound methods.
        The runner looks up the method on the actual data object at call time.
"""

from __future__ import annotations
import copy
import dataclasses
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .backend import Backend, NumPyBackend, ListBackend


@dataclasses.dataclass
class OpSpec:
    """One comparable operation across backends."""
    tag: str
    label: str
    category: str
    needs_pair: bool = False
    scalar_arg: Optional[float] = None

    # impls: backend_name -> method_name (string, NOT a bound method)
    impls: Dict[str, str] = dataclasses.field(default_factory=dict)

    def backend_names(self) -> List[str]:
        return sorted(self.impls.keys())


# ======================== Auto-Discovery ====================================

_UNARY_OPS = [
    ("abs",     "abs()",     "elementwise", "op_abs"),
    ("neg",     "neg()",     "elementwise", "op_neg"),
    ("sqrt",    "sqrt()",    "elementwise", "op_sqrt"),
    ("exp",     "exp()",     "elementwise", "op_exp"),
    ("log",     "log()",     "elementwise", "op_log"),
    ("sin",     "sin()",     "elementwise", "op_sin"),
    ("cos",     "cos()",     "elementwise", "op_cos"),
    ("tan",     "tan()",     "elementwise", "op_tan"),
    ("tanh",    "tanh()",    "elementwise", "op_tanh"),
    ("sigmoid", "sigmoid()", "elementwise", "op_sigmoid"),
    ("floor",   "floor()",   "elementwise", "op_floor"),
    ("ceil",    "ceil()",    "elementwise", "op_ceil"),
    ("round",   "round()",   "elementwise", "op_round"),
    ("signum",  "signum()",  "elementwise", "op_signum"),
    ("recip",   "recip()",   "elementwise", "op_recip"),
    ("exp2",    "exp2()",    "elementwise", "op_exp2"),
    ("log2",    "log2()",    "elementwise", "op_log2"),
    ("log10",   "log10()",   "elementwise", "op_log10"),
    ("log1p",   "log1p()",   "elementwise", "op_log1p"),
    ("expm1",   "expm1()",   "elementwise", "op_expm1"),
    ("cbrt",    "cbrt()",    "elementwise", "op_cbrt"),
    ("sinh",    "sinh()",    "elementwise", "op_sinh"),
    ("cosh",    "cosh()",    "elementwise", "op_cosh"),
    ("asin",    "asin()",    "elementwise", "op_asin"),
    ("acos",    "acos()",    "elementwise", "op_acos"),
    ("atan",    "atan()",    "elementwise", "op_atan"),
    ("sort",    "sort()",    "elementwise", "op_sort"),
]

_UNARY_PARAM_OPS = [
    ("pow_2",   "pow(2)",   "elementwise", "op_pow", 2.0),
    ("pow_3",   "pow(3)",   "elementwise", "op_pow", 3.0),
    ("pow_05",  "pow(0.5)", "elementwise", "op_pow", 0.5),
]

_BINARY_OPS = [
    ("add", "add", "elementwise", "op_add"),
    ("sub", "sub", "elementwise", "op_sub"),
    ("mul", "mul", "elementwise", "op_mul"),
    ("div", "div", "elementwise", "op_div"),
]

_REDUCTION_OPS = [
    ("sum",    "sum()",    "reduction"),
    ("mean",   "mean()",   "reduction"),
    ("min",    "min()",    "reduction"),
    ("max",    "max()",    "reduction"),
    ("std",    "std()",    "reduction"),
    ("var",    "var()",    "reduction"),
    ("argmin", "argmin()", "reduction"),
    ("argmax", "argmax()", "reduction"),
    ("norm",   "norm()",   "reduction"),
    ("prod",   "prod()",   "reduction"),
    ("median", "median()", "reduction"),
]


def _probe_backend(b: Backend, method_name: str, probe_vals: list, arg=None) -> bool:
    """Try calling the method on a fresh data object. Return True if it works."""
    try:
        obj = b.from_values(probe_vals)
        fn = getattr(obj, method_name, None)
        if fn is None:
            return False
        if arg is not None:
            fn(arg)
        else:
            fn()
        return True
    except Exception:
        return False


def discover_ops(backends: List[Backend]) -> List[OpSpec]:
    """Build a list of OpSpecs, each with only the backends that support it."""
    ops: List[OpSpec] = []

    for tag, label, cat, method_name in _UNARY_OPS:
        spec = OpSpec(tag=tag, label=label, category=cat)
        probe_vals = [0.1, 0.5, 0.9] if tag in ("asin", "acos") else [1.0, 2.0, 3.0]
        for b in backends:
            if _probe_backend(b, method_name, probe_vals):
                spec.impls[b.name] = method_name
        if len(spec.impls) >= 2:
            ops.append(spec)

    for tag, label, cat, method_name, arg in _UNARY_PARAM_OPS:
        spec = OpSpec(tag=tag, label=label, category=cat, scalar_arg=arg)
        for b in backends:
            if _probe_backend(b, method_name, [1.0, 2.0], arg=arg):
                spec.impls[b.name] = method_name
        if len(spec.impls) >= 2:
            ops.append(spec)

    for tag, label, cat, method_name in _BINARY_OPS:
        spec = OpSpec(tag=tag, label=label, category=cat, needs_pair=True)
        for b in backends:
            if _probe_backend(b, method_name, [1.0, 2.0], arg=copy.copy(b).from_values([2.0, 3.0])):
                spec.impls[b.name] = method_name
        if len(spec.impls) >= 2:
            ops.append(spec)

    for tag, label, cat in _REDUCTION_OPS:
        spec = OpSpec(tag=tag, label=label, category=cat)
        method_name = f"op_{tag}"
        for b in backends:
            if _probe_backend(b, method_name, [1.0, 2.0, 3.0]):
                spec.impls[b.name] = method_name
        if len(spec.impls) >= 2:
            ops.append(spec)

    return ops
