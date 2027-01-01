#!/usr/bin/env python3
"""Build docs/benchmarks-2d.md from the JSON written by run_all.py.

    python benchmarks/comparisons_2d/make_report_2d.py \
        --in benchmarks/comparisons_2d/results/results_2d_laptop.json \
        --out docs/benchmarks-2d.md
"""
import argparse
import json
import math

TIE = 0.10
CATS = [("matrix", "Matrix multiply"), ("elementwise", "Element-wise math"), ("arithmetic", "Arithmetic"),
        ("reduction", "Reductions (whole array)"), ("reduction_axis", "Reductions along an axis"),
        ("linalg", "Linear algebra"), ("shape", "Shape operations")]


def fmt_t(s):
    if s >= 1:
        return f"{s:.2f} s"
    if s >= 1e-3:
        return f"{s * 1e3:.1f} ms"
    return f"{s * 1e6:.0f} µs"


def fmt_x(x):
    if x is None:
        return "-"
    s = f"{x:.2f}×" if x < 10 else f"{x:.1f}×"
    return f"**{s}**" if x < 1 - TIE else s


def geomean(v):
    return math.exp(sum(math.log(x) for x in v) / len(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = json.load(open(a.inp, encoding="utf-8"))
    m, ops, T = d["machine"], d["ops"], d["times_s"]
    tags = list(ops)
    sizes = list(next(iter(T.values())))
    sl = {s: s.split("x")[0] + "²" for s in sizes}

    def sp(tag, size, ref, who="rmath.Array"):
        if d.get("correctness", {}).get(tag, {}).get(who) == "FAIL":
            return None
        c = T.get(tag, {}).get(size, {})
        if c.get(who) and c.get(ref):
            return c[ref] / c[who]
        return None

    def stats(size, ref, who="rmath.Array"):
        v = [x for x in (sp(t, size, ref, who) for t in tags) if x]
        return (sum(x > 1 + TIE for x in v), sum(1 - TIE <= x <= 1 + TIE for x in v),
                sum(x < 1 - TIE for x in v), geomean(v), len(v))

    big = sizes[-1]
    L = []
    w = L.append
    w("---\ntitle: 2D benchmarks against NumPy and PyTorch\n---\n")
    w("# 2D benchmarks against NumPy and PyTorch\n")
    w(f"{len(tags)} operations on square matrices from {sizes[0]} to {big}, comparing `rmath.Array` and `rmath.Tensor` "
      "with NumPy and PyTorch (CPU). Each number is one call, the median of several repeats. Produced by "
      "[`benchmarks/comparisons_2d/run_all.py`](https://github.com/Ay-developerweb/rmath/blob/main/benchmarks/comparisons_2d/run_all.py). "
      "Element-wise and reduction scaling on `Vector`/`Array` is on the [Element-wise and reductions](/benchmarks-scaling) page.\n")
    w(f"**Machine:** {m['cpus']}-thread Windows laptop, rmath used **{m['rmath_threads']} threads**, all libraries at their default "
      "thread counts. One run, and laptop timings move by tens of percent between runs, so anything within ±10 % is "
      "counted as a tie. "
      + ("All results agree with NumPy (allclose) on the correctness check. " if not any(v == "FAIL" for c in d.get("correctness", {}).values() for v in c.values()) else "Results that failed the correctness check are left out. ") +
      "
      "`solve()` is timed with an identity matrix as `A`, so it measures the factor-and-solve path, not a hard system.\n")
    w("## Summary\n")
    for ref, name in (("NumPy", "NumPy"), ("PyTorch", "PyTorch")):
        w(f"### `Array` against {name}\n")
        w("| Size | rmath faster | tie | rmath slower | Geometric-mean speed-up |\n|---|---:|---:|---:|---:|")
        for s in sizes:
            win, tie, loss, g, n = stats(s, ref)
            w(f"| {s} | {win} | {tie} | {loss} | {g:.2f}× |")
        tw = sum(stats(s, ref)[0] for s in sizes)
        w(f"\nOver all {len(tags) * len(sizes)} cases `Array` is faster than {name} in {tw}.\n")
    tn = stats(big, "NumPy", "rmath.Tensor")
    w(f"`Tensor` tracks `Array` closely (at {big}: {tn[0]} faster than NumPy, geometric mean {tn[3]:.2f}×).\n")
    w("## What stands out\n")
    ax = [t for t in tags if ops[t]["category"] == "reduction_axis"]
    ax_g = geomean([x for x in (sp(t, big, "NumPy") for t in ax) if x])
    ew = [t for t in tags if ops[t]["category"] == "elementwise"]
    ew_np = geomean([x for x in (sp(t, big, "NumPy") for t in ew) if x])
    ew_pt = geomean([x for x in (sp(t, big, "PyTorch") for t in ew) if x])
    mm = sp("matmul", big, "NumPy")
    w(f"- **Reductions** are the strongest area: along an axis at {big} `Array` is {ax_g:.1f}× faster than NumPy (geometric mean), and "
      "ahead of PyTorch in every one of these cases at 1000² and above.")
    w(f"- **Element-wise math** ({', '.join('`' + ops[t]['label'] + '`' for t in ew[:5])}, ...) is {ew_np:.1f}× faster than NumPy at {big} "
      f"but {1 / ew_pt:.1f}× *slower* than PyTorch, which uses vectorised kernels.")
    w(f"- **Matrix multiply** is not a win: at {big} `Array` is {mm:.2f}× NumPy's speed (and behind PyTorch). "
      "This is an open performance item.")
    w("- **Linear algebra** is mixed: `qr`, `svd` and `cholesky` are ahead of NumPy at most sizes, while `det`, `slogdet`, `solve` "
      "and `eigh` are behind it at some large sizes. PyTorch is ahead on most of these.")
    w("- **At 100² (10 thousand elements)** call overhead dominates: rmath is ahead on most reductions and linalg, and behind on "
      "trivial element-wise and shape operations, where every call costs a few microseconds.\n")
    w("## Speed-up by operation\n")
    w("`Array` against each library: time of the other library divided by rmath's time. Above 1× rmath is faster; "
      "**bold** is rmath slower by more than 10 %. The last three columns are absolute times at " + big + ".\n")
    hdr = ("| Operation | " + " | ".join(f"NumPy {sl[s]}" for s in sizes) + " | " + " | ".join(f"PyTorch {sl[s]}" for s in sizes)
           + " | rmath | NumPy | PyTorch |\n|---|" + "---:|" * (2 * len(sizes) + 3))
    for c, title in CATS:
        rows = [t for t in tags if ops[t]["category"] == c]
        if not rows:
            continue
        w(f"### {title}\n")
        w(hdr)
        for t in rows:
            cell = T[t][big]
            tt = lambda k: fmt_t(cell[k]) if cell.get(k) else "-"
            w(f"| `{ops[t]['label']}` | " + " | ".join(fmt_x(sp(t, s, "NumPy")) for s in sizes) + " | "
              + " | ".join(fmt_x(sp(t, s, "PyTorch")) for s in sizes) + f" | {tt('rmath.Array')} | {tt('NumPy')} | {tt('PyTorch')} |")
        w("")
    w("## Reproduce\n")
    w("```bash\npython benchmarks/comparisons_2d/run_all.py --out results_2d.json\n"
      "python benchmarks/comparisons_2d/make_report_2d.py --in results_2d.json --out docs/benchmarks-2d.md\n```\n")
    w("`--sizes 1000,2000` and `--only matmul,inv` run a subset, `--threads N` limits rmath's threads, and `--html report.html` "
      "also writes a standalone HTML report. PyTorch must be installed to include it.\n")
    open(a.out, "w", encoding="utf-8").write("\n".join(L))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
