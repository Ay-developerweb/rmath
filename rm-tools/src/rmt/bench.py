import json
import time

import rmath as rm


def matrix_bench(as_json=False):
    sizes = [100, 500, 1000]
    results = {}

    for n in sizes:
        a = rm.Array.randn(n, n)
        b = rm.Array.randn(n, n)

        t0 = time.perf_counter()
        _ = a.matmul(b)
        t1 = time.perf_counter()
        mul_time = t1 - t0

        results[f"{n}x{n}"] = {
            "matmul_ms": round(mul_time * 1000, 2),
        }

    if as_json:
        print(json.dumps({"matrix_benchmark": results}, indent=2))
        return

    print("Matrix Benchmark")
    print(f"{'Size':>12} {'Matmul (ms)':>14}")
    for size, data in results.items():
        print(f"{size:>12} {data['matmul_ms']:>14.2f}")
