"""
benchmark_pillars_baseline.py
=============================
Standardized baseline benchmark runner for tracking progress across all 6 Pillars.
Compares:
  - rmath.vector (current state)
  - NumPy (v2.x / v1.x)
  - PyTorch CPU (if installed)
  - Python Standard Library

Run with:
    python benchmarks/benchmark_pillars_baseline.py
"""

from __future__ import annotations
import sys
import time
import math
from typing import Callable, Any

# Ensure stdout handles unicode
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from rmath import vector as rv
    from rmath.vector import Vector
    HAS_RMATH = True
except ImportError as e:
    sys.exit(f"Error importing rmath.vector: {e}\nPlease build first with maturin develop --release")


WARMUP = 3
RUNS = 7

def time_it(fn: Callable, n_iter: int = 1) -> float:
    for _ in range(WARMUP):
        fn()
    times = []
    for _ in range(RUNS):
        t0 = time.perf_counter_ns()
        for _ in range(n_iter):
            fn()
        t1 = time.perf_counter_ns()
        times.append((t1 - t0) / n_iter)
    times.sort()
    return times[len(times) // 2]  # median ns

def fmt_time(ns: float) -> str:
    if ns <= 0:
        return "N/A"
    if ns >= 1_000_000:
        return f"{ns/1e6:8.3f} ms"
    if ns >= 1_000:
        return f"{ns/1e3:8.3f} µs"
    return f"{ns:8.1f} ns"

def print_header(title: str):
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80)
    print(f"{'Benchmark Workload':<35} | {'rmath.vector':<12} | {'NumPy':<12} | {'PyTorch CPU':<12} | {'Python Std':<12}")
    print("-" * 80)

def print_row(name: str, rm_ns: float, np_ns: float = -1, pt_ns: float = -1, py_ns: float = -1):
    rm_str = fmt_time(rm_ns)
    np_str = fmt_time(np_ns) if HAS_NUMPY and np_ns > 0 else "N/A"
    pt_str = fmt_time(pt_ns) if HAS_TORCH and pt_ns > 0 else "N/A"
    py_str = fmt_time(py_ns) if py_ns > 0 else "N/A"
    print(f"{name:<35} | {rm_str:<12} | {np_str:<12} | {pt_str:<12} | {py_str:<12}")

def run_all_pillar_baselines():
    print("Running rmath.vector Pillar Baselines...")
    
    # ── PILLAR 1: Arithmetic & In-Place Baseline ──
    print_header("PILLAR 1: Arithmetic & Allocation Churn (N=1,000,000)")
    N = 1_000_000
    
    # Out-of-place add
    v_rm1 = Vector.ones(N)
    v_rm2 = Vector.ones(N)
    rm_add = time_it(lambda: v_rm1 + v_rm2, 5)
    
    np_1 = np.ones(N, dtype=np.float64) if HAS_NUMPY else None
    np_2 = np.ones(N, dtype=np.float64) if HAS_NUMPY else None
    np_add = time_it(lambda: np_1 + np_2, 5) if HAS_NUMPY else -1
    
    pt_1 = torch.ones(N, dtype=torch.float64) if HAS_TORCH else None
    pt_2 = torch.ones(N, dtype=torch.float64) if HAS_TORCH else None
    pt_add = time_it(lambda: pt_1 + pt_2, 5) if HAS_TORCH else -1
    print_row("Vector Add Out-of-Place (v1 + v2)", rm_add, np_add, pt_add)

    # Chained expression: a = a * 2.0 + b
    def rm_chained():
        return (v_rm1 * 2.0) + v_rm2
    rm_chain_ns = time_it(rm_chained, 5)

    def np_chained_out():
        # In-place / buffer reuse NumPy
        res = np.empty_like(np_1)
        np.multiply(np_1, 2.0, out=res)
        np.add(res, np_2, out=res)
        return res
    np_chain_ns = time_it(np_chained_out, 5) if HAS_NUMPY else -1

    def pt_chained_out():
        res = pt_1.clone()
        res.mul_(2.0).add_(pt_2)
        return res
    pt_chain_ns = time_it(pt_chained_out, 5) if HAS_TORCH else -1
    print_row("Chained Math (v1 * 2.0 + v2)", rm_chain_ns, np_chain_ns, pt_chain_ns)

    # ── PILLAR 2: FFI & Conversion Baseline ──
    print_header("PILLAR 2: Data Ingestion & Zero-Copy (N=100,000)")
    N_s = 100_000
    py_list = [float(i) for i in range(N_s)]
    np_arr = np.arange(N_s, dtype=np.float64) if HAS_NUMPY else None

    rm_from_list = time_it(lambda: Vector(py_list), 5)
    rm_from_np = time_it(lambda: Vector.from_numpy(np_arr), 100) if HAS_NUMPY else -1
    np_from_list = time_it(lambda: np.array(py_list), 5) if HAS_NUMPY else -1
    pt_from_list = time_it(lambda: torch.tensor(py_list), 5) if HAS_TORCH else -1
    pt_from_np = time_it(lambda: torch.from_numpy(np_arr), 100) if HAS_TORCH and HAS_NUMPY else -1

    print_row("Ingest from Python list", rm_from_list, np_from_list, pt_from_list)
    print_row("Ingest from NumPy array", rm_from_np, -1, pt_from_np)

    # ── PILLAR 3: Transcendental Math Baseline ──
    print_header("PILLAR 3: Transcendental SIMD Math (N=100,000)")
    v_rm_100k = Vector.arange(100_000)
    # exp() gets the same bounded input everywhere (exp of 0..100k would only time overflow)
    exp_list = [x % 10 for x in py_list]
    v_rm_exp = Vector(exp_list)
    np_exp_in = np.array(exp_list) if HAS_NUMPY else None
    rm_sin = time_it(lambda: v_rm_100k.sin(), 10)
    np_sin = time_it(lambda: np.sin(np_arr), 10) if HAS_NUMPY else -1
    pt_sin = time_it(lambda: torch.sin(torch.from_numpy(np_arr)), 10) if HAS_TORCH and HAS_NUMPY else -1
    py_sin = time_it(lambda: [math.sin(x) for x in py_list], 2)
    print_row("sin(x)", rm_sin, np_sin, pt_sin, py_sin)

    rm_exp = time_it(lambda: v_rm_exp.exp(), 10)
    np_exp = time_it(lambda: np.exp(np_exp_in), 10) if HAS_NUMPY else -1
    pt_exp = time_it(lambda: torch.exp(torch.from_numpy(np_exp_in)), 10) if HAS_TORCH and HAS_NUMPY else -1
    py_exp = time_it(lambda: [math.exp(x) for x in exp_list], 2)
    print_row("exp(x)", rm_exp, np_exp, pt_exp, py_exp)

    # ── PILLAR 4: Sorting & Deduplication Baseline ──
    print_header("PILLAR 4: Sorting & Deduplication (N=100,000)")
    import random
    rand_data = [random.random() for _ in range(100_000)]
    v_rand = Vector(rand_data)
    np_rand = np.array(rand_data) if HAS_NUMPY else None

    rm_sort = time_it(lambda: v_rand.sort(), 5)
    np_sort = time_it(lambda: np.sort(np_rand), 5) if HAS_NUMPY else -1
    py_sort = time_it(lambda: sorted(rand_data), 5)
    print_row("sort()", rm_sort, np_sort, -1, py_sort)

    rm_unique = time_it(lambda: v_rand.unique(), 5)
    np_unique = time_it(lambda: np.unique(np_rand), 5) if HAS_NUMPY else -1
    py_unique = time_it(lambda: list(set(rand_data)), 5)
    print_row("unique() (deduplication)", rm_unique, np_unique, -1, py_unique)

    print("\n" + "=" * 80)
    print("Baseline benchmark complete. All targets registered in target.md.")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    run_all_pillar_baselines()
