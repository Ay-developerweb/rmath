#!/usr/bin/env python3
"""Build docs/benchmarks-3d.md from the JSON written by run_all.py.

    python benchmarks/comparisons_3d/make_report_3d.py --in results_3d.json --out docs/benchmarks-3d.md

Several --in files are merged; for an operation present in more than one file, the later file wins
(use it to re-run a few operations with --only and patch them into a full run).

Cases whose rmath result did not match NumPy in the correctness check are never counted as
speed-ups: they are listed separately and shown as "wrong" in the tables.
"""
import argparse
import json
import math

TIE = 0.10
CATS = [("matrix", "Batched matrix multiply"), ("elementwise", "Element-wise math"), ("arithmetic", "Arithmetic"),
        ("reduction", "Reductions (whole array)"), ("reduction_axis", "Reductions along an axis"),
        ("shape", "Shape operations")]


def fmt_t(s):
    if s is None:
        return "-"
    if s >= 1:
        return f"{s:.2f} s"
    if s >= 1e-3:
        return f"{s * 1e3:.1f} ms"
    return f"{s * 1e6:.0f} µs"


def fmt_x(x):
    if x == "wrong":
        return "wrong"
    if x is None:
        return "-"
    s = f"{x:.2f}×" if x < 10 else f"{x:.1f}×"
    return f"**{s}**" if x < 1 - TIE else s


def geomean(v):
    return math.exp(sum(math.log(x) for x in v) / len(v)) if v else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--merged-json", default=None, help="also write the merged results to this file")
    a = ap.parse_args()
    d = None
    for path in a.inp:
        part = json.load(open(path, encoding="utf-8"))
        if d is None:
            d = part
            continue
        for key in ("ops", "times_s", "correctness"):
            d[key].update(part[key])
        d["machine"]["seconds"] = round(d["machine"].get("seconds", 0) + part["machine"].get("seconds", 0), 1)
    if a.merged_json:
        json.dump(d, open(a.merged_json, "w", encoding="utf-8"), indent=1)
    m, ops, T, C = d["machine"], d["ops"], d["times_s"], d["correctness"]
    tags = list(ops)
    sizes = list(next(iter(T.values())))
    big = sizes[-1]
    elems = lambda s: math.prod(int(v) for v in s.split("x"))
    wrong = {t for t in tags if C.get(t, {}).get("rmath.Array") == "FAIL"}

    def sp(tag, size, ref):
        if tag in wrong:
            return "wrong"
        c = T.get(tag, {}).get(size, {})
        if c.get("rmath.Array") and c.get(ref):
            return c[ref] / c["rmath.Array"]
        return None

    def num(tag, size, ref):
        x = sp(tag, size, ref)
        return x if isinstance(x, float) else None

    def stats(size, ref):
        v = [x for x in (num(t, size, ref) for t in tags) if x]
        return (sum(x > 1 + TIE for x in v), sum(1 - TIE <= x <= 1 + TIE for x in v),
                sum(x < 1 - TIE for x in v), geomean(v), len(v))

    L = []
    w = L.append
    w("---\ntitle: 3D benchmarks against NumPy and PyTorch\n---\n")
    w("# 3D benchmarks against NumPy and PyTorch\n")
    w(f"{len(tags)} operations on batches of matrices (batch × rows × columns, float64) from "
      f"{sizes[0]} to {big} ({elems(big) / 1e6:.0f} million elements), comparing `rmath.Array` and `rmath.Tensor` with NumPy and "
      "PyTorch (CPU). Produced by "
      "[`benchmarks/comparisons_3d/run_all.py`](https://github.com/Ay-developerweb/rmath/blob/main/benchmarks/comparisons_3d/run_all.py).\n")
    w(f"**Machine:** {m['cpus']}-thread Windows laptop, rmath used **{m['rmath_threads']} threads**, other libraries at their default "
      "thread counts. One full run (the `axis=2` reductions were re-run on their own after a harness fix and merged in), and laptop timings move by tens of percent between runs, so anything within ±10 % counts as a tie.\n")
    w("**Correctness first.** Before timing, every backend's output is compared with NumPy on small non-cubic arrays "
      "(`std` and `var` as sample statistics, `ddof=1`, which is what rmath and PyTorch compute). "
      "A result that does not match is never counted as a speed-up.\n")
    w("## Summary\n")
    for ref in ("NumPy", "PyTorch"):
        w(f"### `Array` against {ref}\n")
        w("| Size | rmath faster | tie | rmath slower | Geometric-mean speed-up |\n|---|---:|---:|---:|---:|")
        for s in sizes:
            win, tie, loss, g, n = stats(s, ref)
            w(f"| {s} | {win} | {tie} | {loss} | {g:.2f}× |")
        w("")
    w("## Notes\n")
    w("- **`rmath.Tensor`** matches `Array` on matmul, element-wise ops, whole-array reductions and `std`/`var`, with gradients. "
      "Its `axis=` reductions only support 2-D inputs, so they are not benchmarked here.")
    w("- **Axis reductions on `Array`** work along any axis of an N-D array. Reductions over a non-last axis stream across "
      "rows and are the biggest wins; `max`, `min` and `argmax` over the last axis are slower than NumPy and PyTorch.")
    w("- **Memory-bound element-wise math** (`exp`, `add`, `mul`, `abs`) is limited by memory bandwidth at these sizes, "
      "where PyTorch is ahead.")
    w("- **Batched matmul** is ahead of NumPy at the smallest sizes and behind it (about 0.7-0.9×) at the two largest; against PyTorch "
      "it is mixed. The 64 × 1024² case is long enough for the laptop to throttle, so treat that row as indicative.\n")
    if wrong:
        w("## Results excluded as wrong\n")
        w("These operations returned a result that does not match NumPy, so their timings are not reported as speed-ups. "
          "They are open bugs, not performance data:\n")
        for t in sorted(wrong):
            w(f"- `{ops[t]['label']}`")
        w("")
    w("## Speed-up by operation\n")
    w("Time of the other library divided by rmath's time for `Array`. Above 1× rmath is faster; **bold** means rmath is "
      "slower by more than 10 %; a dash means that library or operation is not available. The last three columns are absolute "
      "times at " + big + ".\n")
    hdr = ("| Operation | " + " | ".join(f"NumPy {s}" for s in sizes) + " | " + " | ".join(f"PyTorch {s}" for s in sizes)
           + " | rmath | NumPy | PyTorch |\n|---|" + "---:|" * (2 * len(sizes) + 3))
    for c, title in CATS:
        rows = [t for t in tags if ops[t]["category"] == c]
        if not rows:
            continue
        w(f"### {title}\n")
        w(hdr)
        for t in rows:
            cell = T[t][big]
            tt = lambda k: fmt_t(cell.get(k))
            w(f"| `{ops[t]['label']}` | " + " | ".join(fmt_x(sp(t, s, "NumPy")) for s in sizes) + " | "
              + " | ".join(fmt_x(sp(t, s, "PyTorch")) for s in sizes)
              + f" | {tt('rmath.Array')} | {tt('NumPy')} | {tt('PyTorch')} |")
        w("")
    w("## Reproduce\n")
    w("```bash\npython benchmarks/comparisons_3d/run_all.py --out results_3d.json\n"
      "python benchmarks/comparisons_3d/make_report_3d.py --in results_3d.json --out docs/benchmarks-3d.md\n```\n")
    w("`--sizes 16x256x256`, `--only max_axis0,matmul` and `--threads N` run a subset; `--html report.html` also writes a standalone "
      "HTML report. PyTorch must be installed to include it.\n")
    open(a.out, "w", encoding="utf-8").write("\n".join(L))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
