"""Turn run_heavy.py JSON into docs/benchmarks.md (every number on the page comes from the JSON).

    python make_report.py --main results_default.json [--single results_1thread.json] --out ../../docs/benchmarks.md
"""
from __future__ import annotations

import argparse
import json
import math
from collections import OrderedDict

ap = argparse.ArgumentParser()
ap.add_argument("--main", required=True)
ap.add_argument("--single")
ap.add_argument("--out", required=True)
args = ap.parse_args()

main = json.load(open(args.main, encoding="utf-8"))
single = json.load(open(args.single, encoding="utf-8")) if args.single else None

TITLES = OrderedDict([
    ("elementwise", "Element-wise math"),
    ("fused", "Fused chains (rmath lazy engine)"),
    ("reductions", "Reductions and softmax"),
    ("sorting", "Sorting, order statistics, unique"),
    ("masks", "Masks and filtering"),
    ("random", "Random number generation"),
    ("matmul", "Matrix multiplication"),
    ("linalg", "Linear algebra"),
    ("stats", "Statistics"),
    ("vector", "Vector vs NumPy and vs plain Python lists"),
    ("interop", "NumPy interop"),
    ("pipeline", "End-to-end pipeline"),
])
TIE = 0.05  # within +-5 % counts as a tie


def ok_rows(data):
    return [r for r in data["results"] if "error" not in r]


def verdict(sp):
    if sp >= 1 + TIE:
        return "win"
    if sp <= 1 / (1 + TIE):
        return "loss"
    return "tie"


def geo(xs):
    xs = list(xs)
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def ms(v):
    if v >= 1000:
        return f"{v/1000:.2f} s"
    if v >= 100:
        return f"{v:.0f} ms"
    if v >= 10:
        return f"{v:.1f} ms"
    return f"{v:.2f} ms"


def x(v):
    if v >= 100:
        return f"{v:.0f}×"
    if v >= 10:
        return f"{v:.1f}×"
    return f"{v:.2f}×"


def err(v):
    if v != v:
        return "n/a"
    if v == 0:
        return "0 (identical)"
    return f"{v:.0e}".replace("e-0", "e-").replace("e+0", "e+")


def bar(sp):
    """Log-scale bar, centre line = 1×.  Range 0.1× .. 100×."""
    lo, hi = math.log10(0.1), math.log10(100.0)
    pos = (min(max(math.log10(max(sp, 1e-3)), lo), hi) - lo) / (hi - lo)  # 0..1, 1× at 1/3
    cls = {"win": "bm-win", "tie": "bm-tie", "loss": "bm-loss"}[verdict(sp)]
    return (f'<span class="bm-track"><span class="bm-mid"></span>'
            f'<span class="bm-bar {cls}" style="width:{pos*100:.1f}%"></span></span>')


rows = ok_rows(main)
by_suite: "OrderedDict[str, list]" = OrderedDict((k, []) for k in TITLES)
for r in rows:
    by_suite.setdefault(r["suite"], []).append(r)

good = [r for r in rows if r.get("agrees", True)]  # wrong answers never count
wins = [r for r in good if verdict(r["speedup"]) == "win"]
ties = [r for r in good if verdict(r["speedup"]) == "tie"]
losses = [r for r in good if verdict(r["speedup"]) == "loss"]
numpy_rows = [r for r in good if r["reference"] == "numpy"]
py_rows = [r for r in good if r["reference"] == "python"]
bad = [r for r in rows if not r.get("agrees", True)]
m = main["machine"]

L: list[str] = []
w = L.append
w("---")
w("title: Benchmarks")
w("---")
w("")
w("# Benchmarks")
w("")
w("Heavy-workload measurements of rmath `Array` and `Vector` against NumPy, SciPy and plain Python, "
  "including the cases where rmath is **not** faster. Every row was produced by "
  "[`benchmarks/heavy/run_heavy.py`](https://github.com/Ay-developerweb/rmath/blob/main/benchmarks/heavy/run_heavy.py), "
  "and every row first checks that rmath returns the same answer as the reference (the last column is the largest relative error).")
w("")
w(f"**Scoreboard ({len(rows)} cases):** rmath is faster on **{len(wins)}**, within ±5 % on **{len(ties)}**, slower on **{len(losses)}**. "
  f"Geometric-mean speed-up over NumPy/SciPy: **{x(geo(r['speedup'] for r in good if r['reference'] != 'python'))}**; "
  f"over plain Python: **{x(geo(r['speedup'] for r in py_rows))}**." if py_rows else
  f"**Scoreboard ({len(rows)} cases):** rmath is faster on **{len(wins)}**, within ±5 % on **{len(ties)}**, slower on **{len(losses)}**.")
w("")
ref_rows = sorted((r for r in good if r["reference"] != "python"), key=lambda r: r["speedup"])
w("**Biggest wins over NumPy/SciPy:** " + "; ".join(f"{r['case']} ({x(r['speedup'])})" for r in reversed(ref_rows[-5:])) + ".")
w("")
w("**Biggest gaps:** " + "; ".join(f"{r['case']} ({x(r['speedup'])})" for r in ref_rows[:5]) + ". These are real performance gaps, not noise, and are listed again below.")
w("")
w("::: info How to read the numbers")
w("**Speed-up = reference time ÷ rmath time.** 3× means rmath finished in a third of the time; 0.5× means it took twice as long. "
  "Bars are on a log scale from 0.1× to 100×; the thin line marks 1×. Green = faster, grey = tie (±5 %), orange = slower.")
w(":::")
w("")
w("## Test machine and method")
w("")
w("| | |")
w("|---|---|")
w(f"| CPU | {m['cpu']} |")
w(f"| Threads | {m['logical_cpus']} logical CPUs, "
  f"{'default thread pools for every library' if m['threads_pinned']=='default' else str(m['threads_pinned'])+' thread(s) pinned for every library'} |")
w(f"| Memory | {m['memory_gb']} GB |")
w(f"| OS / Python | {m['os']}, Python {m['python']} |")
w(f"| NumPy / SciPy | {m['numpy']} / {m['scipy']} (BLAS: {m['numpy_blas']}) |")
w(f"| rmath | {m['rmath']}, **release profile built exactly as the published wheels are** (no `target-cpu=native`; AVX2/FMA are picked at run time) |")
w("")
w("- Inputs are created, and converted into rmath types, **outside** the timed region. Conversion cost is measured separately in the interop table.")
w("- Each case runs once to warm up, then repeatedly (about 1.2 s of timing per library, 3 to 15 repetitions). The table shows the **median**; the garbage collector is off while timing.")
w("- Both libraries return a new object each call, so allocation is part of the measurement for both.")
w("- This is a small 2-core virtual machine. NumPy's BLAS and rmath's Rayon pool both see only 2 cores here, so parallel speed-ups are modest compared with a many-core workstation.")
w("")

# ---- overview chart
w("## Overview")
w("")
w('<div class="bm-chart">')
for key, title in TITLES.items():
    rs = by_suite.get(key, [])
    if not rs:
        continue
    w(f'<div class="bm-group">{title}</div>')
    for r in rs:
        flag = "" if r.get("agrees", True) else " ⚠"
        w(f'<div class="bm-row"><span class="bm-name">{r["case"]}{flag}</span>{bar(r["speedup"])}<span class="bm-val">{x(r["speedup"])}</span></div>')
w("</div>")
w("")

# ---- detail tables
w("## Results in detail")
w("")
for key, title in TITLES.items():
    rs = by_suite.get(key, [])
    if not rs:
        continue
    w(f"### {title}")
    w("")
    w("| Case | Size | rmath | Reference | Speed-up | Max rel. error |")
    w("|---|---|---:|---:|---:|---:|")
    for r in rs:
        ref = {"numpy": "NumPy", "scipy": "SciPy", "python": "Python"}[r["reference"]]
        flag = "" if r.get("agrees", True) else " ⚠"
        w(f"| {r['case']}{flag} | {r['size']} | {ms(r['rmath_ms'])} | {ms(r['ref_ms'])} ({ref}) | **{x(r['speedup'])}** | {err(r['rel_err'])} |")
    notes = [r for r in rs if r.get("note")]
    if notes:
        w("")
        for r in notes:
            w(f"- *{r['case']}*: {r['note']}")
    w("")

# ---- losses
w("## Where rmath loses")
w("")
if losses:
    w("These cases are slower than the reference on this machine. They are listed so you do not have to find them yourself:")
    w("")
    w("| Case | Reference | Speed-up |")
    w("|---|---|---:|")
    for r in sorted(losses, key=lambda r: r["speedup"]):
        w(f"| {r['suite']}: {r['case']} | {r['reference']} | {x(r['speedup'])} |")
else:
    w("No case was slower than its reference by more than 5 %.")
w("")
if bad:
    w("### Cases that did not match their reference")
    w("")
    for r in bad:
        w(f"- **{r['case']}** ({r['suite']}): max relative error {err(r['rel_err'])}. {r.get('note','')}")
    w("")
errs = [r for r in main["results"] if "error" in r]
if errs:
    w("### Cases that failed to run")
    w("")
    for r in errs:
        w(f"- **{r['case']}** ({r['suite']}): `{r['error']}`")
    w("")

# ---- scaling
if single:
    s1 = {(r["suite"], r["case"]): r for r in ok_rows(single)}
    w("## Does it scale with threads?")
    w("")
    w(f"Same suite, once with every library left on its default thread pool and once with Rayon, OpenBLAS and OpenMP **pinned to 1 thread**. "
      f"Speed-up is rmath vs the reference at the same thread count.")
    w("")
    w("| Case | 1 thread | default threads |")
    w("|---|---:|---:|")
    both = [(r, s1[(r["suite"], r["case"])]) for r in rows if (r["suite"], r["case"]) in s1]
    for r, o in both:
        w(f"| {r['suite']}: {r['case']} | {x(o['speedup'])} | {x(r['speedup'])} |")
    w("")
    w(f"Geometric mean: **{x(geo(o['speedup'] for _, o in both))}** on 1 thread, **{x(geo(r['speedup'] for r, _ in both))}** with default threads.")
    w("")

# ---- accuracy
acc = main.get("accuracy")
if acc:
    w("## Numerical accuracy")
    w("")
    w("Absolute error against `math.fsum`, which is exactly rounded. Smaller is better.")
    w("")
    w("| Case | rmath error | NumPy error |")
    w("|---|---:|---:|")
    for a in acc:
        w(f"| {a['case']} | {a['rmath_abs_err']:.3g} | {a['numpy_abs_err']:.3g} |")
    w("")

mem = main.get("memory")
if mem and "error" not in mem.get("rmath", {}) and "error" not in mem.get("numpy", {}):
    w("## Memory")
    w("")
    w(f"Peak resident memory of the standardise → filter → features → stats pipeline on {mem['rows']:,} rows, each library in a fresh process. "
      "\"Extra\" is the growth after the input was already loaded.")
    w("")
    w("| | Before pipeline | Peak | Extra |")
    w("|---|---:|---:|---:|")
    for k, label in (("rmath", "rmath Vector"), ("numpy", "NumPy")):
        d = mem[k]
        w(f"| {label} | {d['before_mb']} MB | {d['peak_mb']} MB | {d['extra_mb']} MB |")
    w("")

w("## The pipeline benchmark")
w("")
w("```python")
w("# rmath                                       # NumPy")
w("m, sd = v.mean(), v.std_dev()                 z = (x - x.mean()) / x.std(ddof=1)")
w("z = (v - m) / sd                              kept = z[(z > -3) & (z < 3)]")
w("kept = z.filter_gt(-3.0).filter_lt(3.0)       f1 = np.tanh(kept)")
w("f1 = kept.tanh(); f2 = kept * kept            f2 = kept * kept")
w("e = f1 * f2 + kept                            e = f1 * f2 + kept")
w("e.mean(), e.std_dev(), correlation(f1, f2),   e.mean(), e.std(ddof=1), np.corrcoef(f1, f2)[0, 1],")
w("e.percentile(95)                              np.percentile(e, 95)")
w("```")
w("")
w("## Reproduce it")
w("")
w("```bash")
w("pip install rmath-py numpy scipy")
w("git clone https://github.com/Ay-developerweb/rmath && cd rmath/benchmarks/heavy")
w("python run_heavy.py --out results.json                 # default threads")
w("python run_heavy.py --threads 1 --out results_1t.json  # everything pinned to 1 thread")
w("python make_report.py --main results.json --single results_1t.json --out report.md")
w("```")
w("")
w("`--scale 0.1` runs a ten-times-smaller version in about a minute. The raw results behind this page are committed next to the script "
  f"(`benchmarks/heavy/results/`), measured in {main['wall_seconds']/60:.0f} minutes of wall-clock time.")
w("")
w("<style>")
w(".bm-chart{margin:16px 0;font-size:13px}")
w(".bm-group{margin:18px 0 6px;font-weight:600;color:var(--vp-c-text-1)}")
w(".bm-row{display:grid;grid-template-columns:minmax(120px,38%) 1fr 64px;align-items:center;gap:10px;padding:2px 0}")
w(".bm-name{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:var(--vp-c-text-2)}")
w(".bm-track{position:relative;display:block;height:10px;background:var(--vp-c-bg-soft);border-radius:5px}")
w(".bm-bar{position:absolute;left:0;top:0;bottom:0;border-radius:5px}")
w(".bm-mid{position:absolute;left:33.33%;top:-3px;bottom:-3px;width:1px;background:var(--vp-c-text-3);z-index:1}")
w(".bm-win{background:#2da44e}.bm-tie{background:#8b949e}.bm-loss{background:#e8710a}")
w(".bm-val{text-align:right;font-variant-numeric:tabular-nums;color:var(--vp-c-text-1)}")
w("</style>")

open(args.out, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")

# summary for the README / console
print(f"cases {len(rows)}  wins {len(wins)}  ties {len(ties)}  losses {len(losses)}  mismatches {len(bad)}")
print(f"geomean vs numpy/scipy {geo(r['speedup'] for r in good if r['reference']!='python'):.2f}   vs python {geo(r['speedup'] for r in py_rows):.2f}")
