"""Focused performance benchmark for Vector.filter_where.

Run after building the extension in release mode:
    maturin develop --release
    python benchmarks/benchmark_filter_where.py

The benchmark includes Python-call overhead and result materialization for every
implementation. It compares predicate-mask filtering with chained filter_gt/filter_lt
calls and NumPy boolean indexing over a small-to-large size sweep. The chain
comparison is equivalent because every benchmark condition uses the source vector.
"""

from __future__ import annotations

import argparse
import statistics
import time

import numpy as np

from rmath import Vector


def median_ms(fn, target_seconds: float = 0.04, rounds: int = 7) -> float:
    for _ in range(2):
        fn()

    started = time.perf_counter()
    fn()
    estimate = max(time.perf_counter() - started, 1e-9)
    iterations = min(max(int(target_seconds / estimate), 1), 2_000)

    samples = []
    for _ in range(rounds):
        started = time.perf_counter_ns()
        for _ in range(iterations):
            fn()
        samples.append((time.perf_counter_ns() - started) / iterations / 1e6)
    return statistics.median(samples)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[1_000, 10_000, 100_000, 1_000_000, 10_000_000],
    )
    args = parser.parse_args()

    rng = np.random.default_rng(81)
    print(
        f"{'N':>11} {'conds':>5} {'mode':>5} "
        f"{'filter_where ms':>17} {'chain ms':>12} {'numpy ms':>12} "
        f"{'where/chain':>12}"
    )

    for size in args.sizes:
        raw = rng.standard_normal(size)
        vector = Vector(raw.tolist())

        for count in (1, 2, 3):
            conditions = [
                (vector, "gt", -0.75),
                (vector, "lt", 0.75),
                (vector, "gt", -0.50),
            ][:count]

            def numpy_filter(mode: str = "all") -> np.ndarray:
                mask = None
                for _, op, threshold in conditions:
                    if op == "gt":
                        current = raw > threshold
                    else:
                        current = raw < threshold
                    if mask is None:
                        mask = current
                    elif mode == "any":
                        mask |= current
                    else:
                        mask &= current
                return raw[mask]

            def chain_filter() -> Vector:
                result = vector
                for _, op, threshold in conditions:
                    if op == "gt":
                        result = result.filter_gt(threshold)
                    else:
                        result = result.filter_lt(threshold)
                return result

            for mode in ("all", "any"):
                expected = numpy_filter(mode)
                actual = np.asarray(vector.filter_where(conditions, mode=mode).to_list())
                if actual.shape != expected.shape or not np.array_equal(actual, expected):
                    raise AssertionError(
                        f"filter_where mismatch at N={size}, conditions={count}, mode={mode}"
                    )

                where_ms = median_ms(
                    lambda mode=mode: vector.filter_where(conditions, mode=mode)
                )
                numpy_ms = median_ms(lambda mode=mode: numpy_filter(mode))
                chain_ms = median_ms(chain_filter) if mode == "all" else float("nan")
                ratio = where_ms / chain_ms if mode == "all" and chain_ms else float("nan")
                chain_text = f"{chain_ms:12.4f}" if mode == "all" else f"{'—':>12}"
                ratio_text = f"{ratio:12.2f}x" if mode == "all" else f"{'—':>12}"
                print(
                    f"{size:11,d} {count:5d} {mode:>5} "
                    f"{where_ms:17.4f} {chain_text} {numpy_ms:12.4f} {ratio_text}"
                )


if __name__ == "__main__":
    main()
