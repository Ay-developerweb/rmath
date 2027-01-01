"""
scaling/runner.py
======================
Multi-size fault-tolerant benchmark engine.
Tests each operation at multiple element counts to show scaling behaviour.

Sizes: 10K, 100K, 1M, 10M (configurable).
"""

from __future__ import annotations
import copy
import dataclasses
import statistics
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .backend import Backend, NumPyBackend, ListBackend, get_all_backends
from .registry import OpSpec, discover_ops

WARMUP = 2
REPEATS = 5

# Size tiers — list of (label, n_elements)
SIZE_TIERS = [
    ("10K",   10_000),
    ("100K",  100_000),
    ("1M",    1_000_000),
    ("10M",   10_000_000),
]


@dataclasses.dataclass
class BenchResult:
    backend: str
    op_tag: str
    op_label: str
    category: str
    size_label: str
    n_elements: int
    time_us: float
    correct: bool = True
    max_diff: float = 0.0
    error: Optional[str] = None
    skipped: bool = False


@dataclasses.dataclass
class BenchGroup:
    spec: OpSpec
    results: List[BenchResult] = dataclasses.field(default_factory=list)


def _wall_us(fn) -> Tuple[Any, float]:
    t0 = time.perf_counter()
    result = fn()
    t1 = time.perf_counter()
    return result, (t1 - t0) * 1e6


def _correctness_ok(a_vals, b_vals, tol=1e-5):
    if len(a_vals) != len(b_vals):
        return False, float("inf")
    # For large arrays, sample rather than compare all
    n = len(a_vals)
    if n > 10_000:
        step = n // 10_000
        indices = range(0, n, step)
        diffs = [abs(a_vals[i] - b_vals[i]) for i in indices]
    else:
        diffs = [abs(a - b) for a, b in zip(a_vals, b_vals)]
    mx = max(diffs) if diffs else 0.0
    return mx <= tol, mx


def _make_test_data(n, seed=42):
    rng = np.random.RandomState(seed)
    return rng.uniform(0.01, 0.99, size=n)


def _call_op(data_obj, method_name, spec, pair_obj=None):
    fn = getattr(data_obj, method_name)
    if spec.needs_pair:
        return fn(pair_obj)
    elif spec.scalar_arg is not None:
        return fn(spec.scalar_arg)
    else:
        return fn()


def run_benchmark(
    backends: Optional[List[Backend]] = None,
    size_tiers=None,
) -> List[BenchGroup]:
    if backends is None:
        backends = get_all_backends()
    if size_tiers is None:
        size_tiers = SIZE_TIERS

    ops = discover_ops(backends)
    groups: List[BenchGroup] = []
    total = len(ops)

    for idx, spec in enumerate(ops, 1):
        print(f"  [{idx:2d}/{total}] {spec.label:20s}", end="", flush=True)
        group = BenchGroup(spec=spec)

        for size_label, n_elements in size_tiers:
            print(f"    [{size_label:>4s}]", end="", flush=True)
            test_np = _make_test_data(n_elements)
            shift_np = test_np + 0.01

            backend_data = {}
            backend_pairs = {}
            for b in backends:
                try:
                    backend_data[b.name] = copy.copy(b).from_values(test_np.tolist())
                    backend_pairs[b.name] = copy.copy(b).from_values(shift_np.tolist())
                except Exception:
                    pass

            # Reference from NumPy
            ref_vals = None
            np_backend = next((b for b in backends if isinstance(b, NumPyBackend)), None)
            if np_backend and np_backend.name in spec.impls:
                data_obj = backend_data.get(np_backend.name)
                pair_obj = backend_pairs.get(np_backend.name)
                if data_obj is not None:
                    try:
                        result_obj = _call_op(data_obj, spec.impls[np_backend.name], spec, pair_obj)
                        ref_vals = result_obj.to_values()
                    except Exception:
                        pass

            for b in backends:
                br = BenchResult(
                    backend=b.name,
                    op_tag=spec.tag,
                    op_label=spec.label,
                    category=spec.category,
                    size_label=size_label,
                    n_elements=n_elements,
                    time_us=0.0,
                )

                if b.name not in spec.impls:
                    br.skipped = True
                    br.error = "not implemented"
                    group.results.append(br)
                    continue

                data_obj = backend_data.get(b.name)
                if data_obj is None:
                    br.skipped = True
                    br.error = "no data"
                    group.results.append(br)
                    continue

                method_name = spec.impls[b.name]
                pair_obj = backend_pairs.get(b.name)
                is_slow = isinstance(b, ListBackend) and n_elements >= 1_000_000

                # Warmup — skip for slow backends
                warmup_n = 0 if is_slow else (1 if n_elements >= 1_000_000 else WARMUP)
                for _ in range(warmup_n):
                    try:
                        _call_op(data_obj, method_name, spec, pair_obj)
                    except Exception:
                        break

                # Timed runs
                times = []
                repeats_n = 1 if is_slow else (3 if n_elements >= 1_000_000 else REPEATS)
                last_result_obj = None
                cutoff_us = 2_000_000  # 2 second timeout for slow backends
                timed_out = False
                for _ in range(repeats_n):
                    try:
                        obj, dt = _wall_us(lambda: _call_op(data_obj, method_name, spec, pair_obj))
                        times.append(dt)
                        last_result_obj = obj
                        if is_slow and sum(times) > cutoff_us:
                            break
                    except Exception as e:
                        br.error = repr(e)
                        break

                if not times:
                    br.skipped = True
                    if not br.error:
                        br.error = "all calls failed"
                    group.results.append(br)
                    continue

                br.time_us = statistics.median(times)

                # Correctness (only check at smallest size to save time)
                if n_elements <= 100_000 and ref_vals is not None and last_result_obj is not None:
                    try:
                        result_vals = last_result_obj.to_values()
                        br.correct, br.max_diff = _correctness_ok(result_vals, ref_vals)
                    except Exception as e:
                        br.correct = False
                        br.error = f"check: {e}"

                group.results.append(br)

            # Print results for this size tier
            parts = []
            for r in group.results:
                if r.size_label == size_label and not r.skipped and r.error is None and r.time_us > 0:
                    t = r.time_us
                    if t >= 1_000_000:
                        ts = f"{t/1e6:.2f}s"
                    elif t >= 1_000:
                        ts = f"{t/1e3:.1f}ms"
                    else:
                        ts = f"{t:.0f}us"
                    short = r.backend.replace("rmath.", "").replace("Python ", "py")
                    parts.append(f"{short}={ts}")
            print(f"  {'  '.join(parts)}", flush=True)

        groups.append(group)

    return groups
