"""Multi-size 3D benchmark runner with fault tolerance."""
from __future__ import annotations
import time
import sys
from typing import List
from comparisons_3d.backend import Backend3D, WARMUP, REPEATS
from comparisons_3d.registry import OpSpec3D


def _bench_3d(fn, *args, warmup=WARMUP, repeats=REPEATS):
    for _ in range(warmup):
        fn(*args)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(*args)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    times.sort()
    return times[len(times) // 2]


# (batch, rows, cols) — elements in parentheses
MATRIX_3D_SIZES = [
    (8, 100, 100),      # 80K elements
    (16, 256, 256),     # 1M elements
    (32, 512, 512),     # 8.4M elements
    (64, 1024, 1024),   # 67M elements
]


def format_time(secs: float) -> str:
    if secs < 1e-3:
        return f"{secs*1e6:.1f}us"
    elif secs < 1.0:
        return f"{secs*1e3:.1f}ms"
    else:
        return f"{secs:.2f}s"


def run_benchmarks_3d(
    backends: List[Backend3D],
    ops: List[OpSpec3D],
    sizes=MATRIX_3D_SIZES,
) -> dict:
    results = {}
    total = len(ops) * len(sizes)
    done = 0

    for op in ops:
        results[op.tag] = {}
        for (b_sz, r_sz, c_sz) in sizes:
            size_key = f"{b_sz}x{r_sz}x{c_sz}"
            results[op.tag][size_key] = {}

            for b in backends:
                if b.name not in op.impls:
                    results[op.tag][size_key][b.name] = None
                    continue

                method_name = op.impls[b.name]
                fn = getattr(b, method_name)

                try:
                    a = b.rand(b_sz, r_sz, c_sz)

                    if method_name in ('add', 'mul', 'matmul'):
                        b_mat = b.rand(b_sz, r_sz, c_sz)
                        t = _bench_3d(fn, a, b_mat)
                    elif method_name == 'reshape':
                        t = _bench_3d(fn, a, [b_sz * r_sz, c_sz])
                    else:
                        t = _bench_3d(fn, a)

                    results[op.tag][size_key][b.name] = t

                except Exception:
                    results[op.tag][size_key][b.name] = None

            done += 1
            pct = done * 100 // total
            vals = []
            for b in backends:
                v = results[op.tag][size_key].get(b.name)
                vals.append(f"{b.name}={format_time(v) if v is not None else 'N/A'}")
            status = "  ".join(vals)
            print(f"  [{done:2d}/{total}] {op.label:24s} [{size_key:>14s}]  {status}  ({pct}%)")
            sys.stdout.flush()

    return results


# ---------------------------------------------------------------------------
# Correctness: every backend's output is compared with NumPy before any timing
# is trusted. Uses small non-cubic shapes so wrong-axis bugs cannot hide.
# ---------------------------------------------------------------------------
import numpy as np

_CHECK_SHAPE = (3, 5, 7)
_CHECK_SHAPE_MATMUL = (3, 6, 6)


def _to_backend(b, x):
    """Convert a float64 NumPy array into backend b's native array type (None if unsupported)."""
    try:
        if b.name == "NumPy":
            return x.copy()
        if b.name == "PyTorch":
            return b.torch.from_numpy(x.copy())
        if b.name == "rmath.Array":
            return b.rmath.Array(x.copy())
        if b.name == "rmath.Tensor":
            return b.rmath.Tensor(x.copy())
    except Exception:
        return None
    return None


def _to_numpy(v):
    # rmath Array and Tensor both have to_numpy(); Tensor also has detach(), so test for it first.
    if hasattr(v, "to_numpy"):
        return np.asarray(v.to_numpy())
    if hasattr(v, "detach") and hasattr(v, "cpu"):   # torch.Tensor
        return v.detach().cpu().numpy()
    return np.asarray(v)


def _reference(np_backend, op, a, b):
    """NumPy reference. std/var are checked as sample statistics (ddof=1): rmath and PyTorch
    default to it, NumPy's default is ddof=0, and the timing is the same either way."""
    if op.tag == "std":
        return np.asarray(np.std(a, ddof=1))
    if op.tag == "var":
        return np.asarray(np.var(a, ddof=1))
    fn = getattr(np_backend, op.tag)
    if op.tag in ("add", "mul", "matmul"):
        return _to_numpy(fn(a, b))
    if op.tag == "reshape":
        return _to_numpy(fn(a, [a.shape[0] * a.shape[1], a.shape[2]]))
    return _to_numpy(fn(a))


def check_correctness_3d(backends, ops) -> dict:
    """Returns {op_tag: {backend: 'PASS' | 'FAIL' | 'SKIP'}}."""
    rng = np.random.default_rng(0)
    np_backend = next(b for b in backends if b.name == "NumPy")
    out = {}
    for op in ops:
        out[op.tag] = {}
        shape = _CHECK_SHAPE_MATMUL if op.tag == "matmul" else _CHECK_SHAPE
        a = rng.uniform(0.1, 2.0, shape)
        b = rng.uniform(0.1, 2.0, shape)
        try:
            ref = _reference(np_backend, op, a, b)
        except Exception:
            ref = None
        for be in backends:
            if be.name not in op.impls or ref is None:
                out[op.tag][be.name] = "SKIP"
                continue
            if be.name == "NumPy":      # the reference itself
                out[op.tag][be.name] = "PASS"
                continue
            ab = _to_backend(be, a)
            if ab is None:
                out[op.tag][be.name] = "SKIP"
                continue
            try:
                fn = getattr(be, op.impls[be.name])
                if op.tag in ("add", "mul", "matmul"):
                    res = fn(ab, _to_backend(be, b))
                elif op.tag == "reshape":
                    res = fn(ab, [shape[0] * shape[1], shape[2]])
                else:
                    res = fn(ab)
                got = _to_numpy(res)
                ok = got.size == ref.size and np.allclose(
                    got.reshape(-1), ref.reshape(-1), rtol=1e-6, atol=1e-9, equal_nan=True)
                # same size but different shape is also wrong (e.g. an axis mix-up)
                if ok and got.size > 1 and got.squeeze().shape != ref.squeeze().shape:
                    ok = False
                out[op.tag][be.name] = "PASS" if ok else "FAIL"
            except Exception:
                out[op.tag][be.name] = "FAIL"
    return out
