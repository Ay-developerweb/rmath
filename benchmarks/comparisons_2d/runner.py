"""Multi-size 2D benchmark runner with fault tolerance."""
from __future__ import annotations
import time
import sys
from typing import List, Optional, Tuple
import numpy as np
from comparisons_2d.backend import Backend2D, WARMUP, REPEATS, TIMEOUT
from comparisons_2d.registry import OpSpec2D, make_spd


def _bench_2d(fn, *args, warmup=WARMUP, repeats=REPEATS):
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


MATRIX_SIZES = [
    (100, 100),     # 10K elements
    (500, 500),     # 250K elements
    (1000, 1000),   # 1M elements
    (2000, 2000),   # 4M elements
]


def format_time(secs: float) -> str:
    if secs < 1e-3:
        return f"{secs*1e6:.1f}us"
    elif secs < 1.0:
        return f"{secs*1e3:.1f}ms"
    else:
        return f"{secs:.2f}s"


def run_benchmarks_2d(
    backends: List[Backend2D],
    ops: List[OpSpec2D],
    sizes=MATRIX_SIZES,
) -> dict:
    results = {}
    total = len(ops) * len(sizes)
    done = 0

    for op in ops:
        results[op.tag] = {}
        for (rows, cols) in sizes:
            size_key = f"{rows}x{cols}"
            results[op.tag][size_key] = {}
            errors = []

            for b in backends:
                if b.name not in op.impls:
                    results[op.tag][size_key][b.name] = None
                    continue

                method_name = op.impls[b.name]
                fn = getattr(b, method_name)

                try:
                    # Create matrices
                    if op.needs_square:
                        # SPD: M @ M.T + n*I (same construction as probe)
                        a_sym = make_spd(b, rows)
                        if op.tag == 'eigh':
                            a_sym = b.add(a_sym, b.transpose(a_sym)) * 0.5
                        b_raw = b.rand(rows, cols)
                    else:
                        if op.tag in ('log', 'sqrt'):
                            a_sym = b.abs(b.rand(rows, cols)) + 1e-3
                        else:
                            a_sym = b.rand(rows, cols)
                        b_raw = b.rand(rows, cols) if method_name == 'solve' else None

                    if method_name == 'solve':
                        a_id = b.eye(rows)
                        b_rhs = b.rand(rows, cols)
                        t = _bench_2d(fn, a_id, b_rhs)
                    elif method_name == 'reshape':
                        t = _bench_2d(fn, a_sym, rows * cols, 1)
                    elif method_name in ('matmul', 'add', 'mul'):
                        if b_raw is None:
                            b_raw = b.rand(rows, cols)
                        t = _bench_2d(fn, a_sym, b_raw)
                    else:
                        t = _bench_2d(fn, a_sym)

                    results[op.tag][size_key][b.name] = t

                except Exception as e:
                    results[op.tag][size_key][b.name] = None
                    errors.append(f"{b.name}: {type(e).__name__}: {e}")

            done += 1
            pct = done * 100 // total
            size_label = f"{rows}x{cols}"
            vals = []
            for b in backends:
                v = results[op.tag][size_key].get(b.name)
                if v is not None:
                    vals.append(f"{b.name}={format_time(v)}")
                else:
                    vals.append(f"{b.name}=N/A")
            status = "  ".join(vals)
            print(f"  [{done:2d}/{total}] {op.label:24s} [{size_label:>9s}]  {status}  ({pct}%)")
            for err in errors:
                print(f"    ^ {err}")
            sys.stdout.flush()

    return results


# ── Correctness checking ──────────────────────────────────────────────────

def _to_np(x):
    """Convert any backend output to numpy for comparison."""
    if isinstance(x, np.ndarray):
        return x
    if isinstance(x, (int, float)):
        return np.array(float(x))
    if isinstance(x, (tuple, list)):
        return tuple(_to_np(i) for i in x)
    # rmath (check before torch — rmath Tensor has detach() for autograd)
    if hasattr(x, 'to_numpy'):
        return x.to_numpy()
    # torch
    if hasattr(x, 'detach') and hasattr(x, 'cpu'):
        return x.detach().cpu().numpy()
    if hasattr(x, 'item'):
        return np.array(x.item())
    return np.array(x)


def _make_fixed_input(op, size=100, seed=42) -> Tuple[list, Optional[list]]:
    """Create identical input for all backends as Python lists."""
    np.random.seed(seed)
    if op.needs_square:
        raw = np.random.randn(size, size)
        a = raw @ raw.T / (size * 10) + np.eye(size)
        if op.tag == 'eigh':
            a = (a + a.T) / 2.0
    else:
        a = np.random.randn(size, size)
        if op.tag in ('log', 'sqrt'):
            a = np.abs(a) + 1e-3
    a_list = a.tolist()

    if op.tag in ('add', 'mul', 'matmul'):
        b = np.random.randn(size, size)
        return a_list, b.tolist()
    elif op.tag == 'solve':
        b = np.random.randn(size, 1)
        return a_list, b.tolist()
    return a_list, None


def _run_op(backend, op, a, b=None, size=100):
    """Run op on backend with given inputs."""
    fn = getattr(backend, op.impls[backend.name])
    if op.tag == 'reshape':
        return fn(a, size * size, 1)
    if b is not None:
        return fn(a, b)
    return fn(a)


def _compare(result, reference, op_tag, a_input=None, b_input=None):
    """Compare backend result to NumPy reference. Returns True/False."""
    try:
        # For linalg reconstruction checks, use original input
        if op_tag == 'inv' and a_input is not None:
            res = _to_np(result)
            # A @ inv(A) ≈ I
            recon = a_input @ res
            return np.allclose(recon, np.eye(a_input.shape[0]), atol=1e-6)
        if op_tag == 'cholesky' and a_input is not None:
            res = _to_np(result)
            # L @ L.T ≈ A
            recon = res @ res.T
            return np.allclose(recon, a_input, atol=1e-6)
        if op_tag == 'solve' and a_input is not None and b_input is not None:
            res = _to_np(result)
            # A @ x ≈ b
            recon = a_input @ res
            return np.allclose(recon, b_input, atol=1e-6)
        if op_tag == 'qr' and a_input is not None:
            res = _to_np(result)
            if isinstance(res, tuple) and len(res) == 2:
                q, r = res
                recon = q @ r
                return np.allclose(recon, a_input, atol=1e-6)
            return False
        if op_tag == 'svd' and a_input is not None:
            res = _to_np(result)
            if isinstance(res, tuple) and len(res) == 3:
                u, s, vh = res
                recon = u @ np.diag(s) @ vh
                return np.allclose(recon, a_input, atol=1e-6)
            return False
        if op_tag == 'eigh' and a_input is not None:
            res = _to_np(result)
            if isinstance(res, tuple) and len(res) == 2:
                # rmath returns (values, vectors) or (vectors, values)?
                # NumPy returns (w, v) where w=values, v=vectors
                w, v = res
                # Try both orderings
                try:
                    recon = v @ np.diag(w) @ v.T
                    if np.allclose(recon, a_input, atol=1e-6):
                        return True
                except Exception:
                    pass
                try:
                    recon = w @ np.diag(v) @ w.T
                    if np.allclose(recon, a_input, atol=1e-6):
                        return True
                except Exception:
                    pass
                return False
            return False

        # Default: direct comparison
        res_np = _to_np(result)
        ref_np = _to_np(reference)

        if isinstance(ref_np, tuple):
            if len(res_np) != len(ref_np):
                return False
            return all(np.allclose(r, f, atol=1e-6) for r, f in zip(res_np, ref_np))

        # Flatten both to handle scalar vs shape-(1,) mismatches
        ref_flat = np.asarray(ref_np).flatten()
        res_flat = np.asarray(res_np).flatten()
        if ref_flat.size == 1 and res_flat.size == 1:
            return np.isclose(float(res_flat[0]), float(ref_flat[0]), atol=1e-6, rtol=1e-5)
        return np.allclose(res_flat, ref_flat, atol=1e-6, rtol=1e-5)
    except Exception:
        return False


def check_correctness_2d(
    backends: List[Backend2D],
    ops: List[OpSpec2D],
    size: int = 100,
) -> dict:
    """Compare each backend's output to NumPy reference. Returns {op_tag: {backend: 'PASS'/'FAIL'/'SKIP'}}."""
    correctness = {}

    for op in ops:
        correctness[op.tag] = {}
        np_backend = next((b for b in backends if b.name == 'NumPy'), None)

        # If NumPy doesn't support this op, skip correctness for all
        if np_backend is None or 'NumPy' not in op.impls:
            for b in backends:
                correctness[op.tag][b.name] = 'SKIP'
            continue

        # Create fixed inputs
        a_list, b_list = _make_fixed_input(op, size)
        a_np = np.array(a_list)
        b_np = np.array(b_list) if b_list is not None else None

        # Get NumPy reference
        try:
            ref = _run_op(np_backend, op, a_np, b_np, size)
        except Exception:
            for b in backends:
                correctness[op.tag][b.name] = 'SKIP'
            continue

        # Compare each backend
        for b in backends:
            if b.name not in op.impls:
                correctness[op.tag][b.name] = 'SKIP'
                continue
            try:
                a_b = b.from_list(a_list)
                b_b = b.from_list(b_list) if b_list is not None else None
                result = _run_op(b, op, a_b, b_b, size)
                ok = _compare(result, ref, op.tag, a_np, b_np)
                correctness[op.tag][b.name] = 'PASS' if ok else 'FAIL'
            except Exception:
                correctness[op.tag][b.name] = 'FAIL'

    return correctness
