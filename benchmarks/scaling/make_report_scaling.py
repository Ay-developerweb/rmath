#!/usr/bin/env python3
"""Build docs/benchmarks-scaling.md from the JSON written by run_scaling.py.

    python benchmarks/scaling/make_report_scaling.py \
        --in benchmarks/scaling/results/results_scaling_laptop.json \
        --out docs/benchmarks-scaling.md
"""
import argparse
import collections
import json
import math

TIE = 0.10          # within +-10 % counts as a tie
SIZES = ["10K", "100K", "1M", "10M"]


def fmt_t(us):
    if us >= 1e6:
        return f"{us / 1e6:.2f} s"
    if us >= 1e3:
        return f"{us / 1e3:.1f} ms"
    return f"{us:.0f} µs"


def fmt_x(x):
    s = f"{x:.2f}×" if x < 10 else f"{x:.1f}×"
    return f"**{s}**" if x < 1 - TIE else s


def geomean(v):
    return math.exp(sum(math.log(x) for x in v) / len(v)) if v else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = json.load(open(a.inp, encoding="utf-8"))
    m = d["machine"]
    t = collections.defaultdict(dict)       # (op, size) -> backend -> time_us
    labels, order, cat = {}, [], {}
    for r in d["results"]:
        if r["skipped"] or r["error"] or not r["correct"] or not r["time_us"] > 0:
            continue
        t[(r["op"], r["size"])][r["backend"]] = r["time_us"]
        if r["op"] not in labels:
            labels[r["op"]] = r["label"]
            cat[r["op"]] = r["category"]
            order.append(r["op"])
    bad = [r for r in d["results"] if not r["skipped"] and not r["correct"]]

    def sp(op, size, backend="rmath.Array", ref="NumPy"):
        c = t.get((op, size), {})
        if backend in c and ref in c:
            return c[ref] / c[backend]
        return None

    def stats(size, backend="rmath.Array"):
        v = [x for x in (sp(o, size, backend) for o in order) if x]
        return (sum(x > 1 + TIE for x in v), sum(1 - TIE <= x <= 1 + TIE for x in v),
                sum(x < 1 - TIE for x in v), geomean(v), len(v))

    L = []
    w = L.append
    w("---\ntitle: Element-wise and reduction benchmarks\n---\n")
    w("# Element-wise and reduction benchmarks\n")
    ops_n = len(order)
    w(f"{ops_n} element-wise and reduction operations on `Vector` and `Array`, from 10 thousand to 10 million "
      "elements, against NumPy and plain Python lists. Each number is one call, the median of a few repeats, "
      "and the result stays an rmath or NumPy object (nothing is exported). Produced by "
      "[`benchmarks/scaling/run_scaling.py`](https://github.com/Ay-developerweb/rmath/blob/main/benchmarks/scaling/run_scaling.py). "
      "Matrix, N-D and Tensor workloads are on the [Matrix benchmarks](/benchmarks-matrix) page.\n")
    w(f"**Machine:** {m['cpus']}-thread Windows laptop ({m['platform']}), Python {m['python']}, NumPy {m['numpy']}, "
      f"release wheel of rmath 0.2.0. rmath used **{m['rmath_threads']} threads**. NumPy's element-wise functions run "
      "on **one** thread, so a large part of rmath's lead at big sizes is parallelism: on a machine with fewer cores "
      "the lead is smaller (run with `--threads 2` to see it). One run on a laptop, so individual timings "
      "move by tens of percent between runs; treat anything within ±10 % as a tie.\n")
    w("## Summary: `Array` against NumPy\n")
    w("| Size | rmath faster | tie | rmath slower | Geometric-mean speed-up |\n|---|---:|---:|---:|---:|")
    for s in SIZES:
        win, tie, loss, g, n = stats(s)
        w(f"| {s} | {win} | {tie} | {loss} | {g:.2f}× |")
    w("")
    win, tie, loss, g, n = stats("10M")
    big = sorted(((sp(o, "10M"), o) for o in order if sp(o, "10M")), reverse=True)
    small = sorted((sp(o, "10K"), o) for o in order if sp(o, "10K"))
    lo = [f"`{labels[o]}`" for x, o in small[:4] if x < 1 - TIE]
    w(f"- **At 10 million elements** rmath is faster on {win} of {n} operations (geometric mean {g:.1f}×). "
      f"Biggest gains: " + ", ".join(f"`{labels[o]}` {x:.0f}×" for x, o in big[:5]) + "."
      + "".join(f" Slower than NumPy: `{labels[o]}` ({x:.2f}×)." for x, o in big if x < 1 - TIE))
    w(f"- **At 10 thousand elements** it is a different picture: {stats('10K')[0]} faster, {stats('10K')[1]} ties, "
      f"{stats('10K')[2]} slower" + (f" (slowest: {', '.join(lo)})" if lo else "") +
      ". A Python call into Rust costs a few microseconds, which dominates when the work itself takes about ten. "
      "From about 100 thousand elements up, rmath is ahead on most operations.")
    vs = [x for x in (sp(o, "1M", "rmath.Array", "Python list") for o in order) if x]
    if vs:
        w(f"- **Against plain Python lists** at 1 million elements, `Array` is {geomean(vs):.0f}× faster (geometric mean).")
    vec = stats("10M", "rmath.Vector")
    w(f"- **`Vector` and `Array` behave alike**: at 10 million elements `Vector` is faster than NumPy on {vec[0]} of {vec[4]} operations "
      f"(geometric mean {vec[3]:.1f}×).")
    w(f"- **Numerics:** " + ("every operation agrees with NumPy within 1e-5 on the sampled checks."
                             if not bad else f"{len(bad)} timings failed the correctness check, listed in the JSON."))
    w("")
    w("## Speed-up against NumPy, by operation\n")
    w("`Array` time divided into NumPy's time; above 1× rmath is faster, **bold** marks rmath slower than NumPy by more than 10 %. "
      "The last two columns are the absolute times at 10 million elements.\n")
    for c, title in (("elementwise", "Element-wise"), ("reduction", "Reductions")):
        w(f"### {title}\n")
        w("| Operation | 10K | 100K | 1M | 10M | rmath at 10M | NumPy at 10M |\n|---|---:|---:|---:|---:|---:|---:|")
        for o in order:
            if cat[o] != c:
                continue
            row = [fmt_x(sp(o, s)) if sp(o, s) else "-" for s in SIZES]
            c10 = t.get((o, "10M"), {})
            w(f"| `{labels[o]}` | " + " | ".join(row) + f" | {fmt_t(c10['rmath.Array']) if 'rmath.Array' in c10 else '-'}"
              f" | {fmt_t(c10['NumPy']) if 'NumPy' in c10 else '-'} |")
        w("")
    w("## Reproduce\n")
    w("```bash\npython benchmarks/scaling/run_scaling.py --out results_scaling.json\n"
      "python benchmarks/scaling/make_report_scaling.py --in results_scaling.json --out docs/benchmarks-scaling.md\n```\n")
    w("`--threads N` limits rmath's threads (use `--threads 2` to compare against a small machine), `--sizes 1M,10M` and "
      "`--only exp,sum` run a subset. The core count is stored in the JSON next to the timings.\n")
    open(a.out, "w", encoding="utf-8").write("\n".join(L))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
