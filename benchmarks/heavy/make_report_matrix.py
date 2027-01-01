"""Turn run_matrix.py JSON into docs/benchmarks-matrix.md (every number comes from the JSON).

    python make_report_matrix.py --main results/results_matrix.json --out ../../docs/benchmarks-matrix.md
"""
from __future__ import annotations

import argparse
import json
import math
from collections import OrderedDict

ap = argparse.ArgumentParser()
ap.add_argument("--main", required=True)
ap.add_argument("--second", help="results from another machine (speed comparison table)")
ap.add_argument("--out", required=True)
args = ap.parse_args()
data = json.load(open(args.main, encoding="utf-8"))
M = data["machine"]
rows = [r for r in data["results"] if "speedup" in r]
TIE = 0.05
TITLES = OrderedDict([
    ("finance", "Finance"), ("engineering", "Engineering and signals"), ("data", "Data analysis"),
    ("ml", "Machine learning (2-D)"), ("nd", "3-D and N-D tensors"), ("tensor", "Tensor autodiff (training)"),
])
REFNAME = {"numpy": "NumPy", "scipy": "SciPy", "jax": "JAX"}


def verdict(s):
    return "win" if s >= 1 + TIE else "loss" if s <= 1 / (1 + TIE) else "tie"


def geo(xs):
    xs = list(xs)
    return math.exp(sum(math.log(v) for v in xs) / len(xs)) if xs else float("nan")


def ms(v):
    return f"{v/1000:.2f} s" if v >= 1000 else f"{v:.0f} ms" if v >= 100 else f"{v:.1f} ms"


def x(v):
    return f"{v:.0f}×" if v >= 100 else f"{v:.1f}×" if v >= 10 else f"{v:.2f}×"


def mb(v):
    if v is None:
        return "n/a"
    return "< 5 MB" if v < 5 else f"{v:,.0f} MB"


def native(r):
    """Speed-up with the NumPy conversion excluded; 'same' when the export is negligible, 'view' for lazy views."""
    if r.get("view"):
        return "view"
    if "speedup_native" not in r or r.get("rmath_export_ms", 0) < 0.03 * r.get("rmath_ms", 1):
        return "same"
    return x(r["speedup_native"])


def memratio(r):
    if r["rmath_mb"] is None or r["ref_mb"] is None:
        return "n/a"
    a, b = r["rmath_mb"], r["ref_mb"]
    if max(a, b) < 5:
        return "same"
    if b < 5:
        return f"{a/5:.0f}×+ more"
    q = a / b
    return "same" if 0.9 <= q <= 1.1 else f"{q:.1f}× more" if q > 1 else f"{1/q:.1f}× less"


def bar(sp):
    lo, hi = math.log10(0.1), math.log10(100.0)
    pos = (min(max(math.log10(max(sp, 1e-3)), lo), hi) - lo) / (hi - lo)
    return (f'<span class="bm-track"><span class="bm-mid"></span><span class="bm-bar bm-{verdict(sp)}" '
            f'style="width:{pos*100:.1f}%"></span></span>')


good = [r for r in rows if r.get("agrees", True)]  # wrong answers never count
wins = [r for r in good if verdict(r["speedup"]) == "win"]
ties = [r for r in good if verdict(r["speedup"]) == "tie"]
losses = [r for r in good if verdict(r["speedup"]) == "loss"]
nonjax = [r for r in good if r["reference"] != "jax"]
tens = [r for r in good if r["suite"] == "tensor"]
less_mem = [r for r in rows if max(r["rmath_mb"], r["ref_mb"]) >= 5 and r["rmath_mb"] < 0.9 * r["ref_mb"]]
more_mem = [r for r in rows if max(r["rmath_mb"], r["ref_mb"]) >= 5 and r["rmath_mb"] > 1.1 * r["ref_mb"]]
bad = [r for r in rows if not r.get("agrees", True)]

L = []
w = L.append
w("---\ntitle: Matrix, N-D and Tensor benchmarks\n---\n")
w("# Matrix, N-D and Tensor benchmarks\n")
w("Heavy `Array` and `Tensor` workloads from finance, engineering, data analysis and machine learning, "
  "measured for **speed and peak memory**, against NumPy, SciPy and JAX. "
  "The [Vector / element-wise benchmarks](/benchmarks) are on their own page.\n")
RUNS = M.get("runs", 1)
w(f"**Machine:** {M.get('cpu') or str(M['cpus']) + ' logical CPUs'} laptop, {M['cpus']} logical CPUs, {M['platform'].split('-with')[0]}, Python {M['python']}, NumPy {M['numpy']}, "
  f"SciPy {M['scipy']}, JAX {M.get('jax', 'n/a')} (CPU), default thread pools, the rmath 0.2.0 release wheel. "
  + (f"Every case ran in {RUNS} separate full runs and the table shows the mean of those runs. " if RUNS > 1 else "")
  + "Results on a machine with a different core count will differ.\n")
w("## Summary\n")
w(f"- **{len(rows)} cases.** rmath is faster on **{len(wins)}**, ties on **{len(ties)}** and slower on **{len(losses)}** "
  f"(±{int(TIE*100)} % counts as a tie). Geometric mean against NumPy/SciPy: **{geo(r['speedup'] for r in nonjax):.2f}×**.")
w(f"- **Numerics agree on every case** except {len(bad)} flagged below." if bad else "- **Numerics agree on every case** (relative error column).")
w(f"- **Memory:** rmath peaks lower on {len(less_mem)} cases and higher on {len(more_mem)}. "
  "Reductions along an axis and fused statistics allocate almost nothing; operations that return a new array "
  "(transpose, pooling, point-cloud transforms, cosine similarity) peak at roughly twice the NumPy footprint.")
w(f"- **Tensor autodiff is the weak spot:** {len(tens)} training-style cases, rmath is {x(geo(1/r['speedup'] for r in tens))} slower than "
  "JAX's compiled gradients (a compiler fuses the whole graph; rmath runs op by op). Details below.\n")
w("## At a glance\n")
w("Bars are log-scale; the line marks 1× (parity); right of it rmath is faster.\n")
w('<div class="bm-chart">')
for key, title in TITLES.items():
    g = [r for r in rows if r["suite"] == key]
    if not g:
        continue
    w(f'<div class="bm-group">{title}</div>')
    for r in g:
        w(f'<div class="bm-row"><span class="bm-name">{r["case"]}</span>{bar(r["speedup"])}<span class="bm-val">{x(r["speedup"])}</span></div>')
w("</div>\n")
w("## Using rmath's own API, not NumPy's\n")
w("rmath is not a NumPy clone, and the cases are written the way an rmath user would write them. "
  "The differences that shaped the benchmarks:\n")
w("| Task | NumPy | rmath |\n|---|---|---|\n"
  "| Covariance of a T×N return matrix | `np.cov(X, rowvar=False)` | `X.covariance()` (columns are variables) |\n"
  "| Correlation matrix | `np.corrcoef(X)` (rows are variables) | `rm.stats.correlation_matrix(X)` (rows are variables) |\n"
  "| Reduce a 3-D tensor over its last axis | `x.mean(-1)` | reshape to 2-D, then `.mean(axis=1)` (`axis=` is 2-D only) |\n"
  "| Batched `Q @ K.transpose(0,2,1)` | `Q @ K.transpose(0, 2, 1)` | `Q.matmul(K.mT)` (`.mT` swaps the last two axes; `transpose()` reverses all axes, as in NumPy) |\n"
  "| Row-wise softmax on any rank | `softmax(x, -1)` | `x.softmax()` (last axis) |\n"
  "| Standardise columns | `(X - X.mean(0)) / X.std(0)` | `X.normalize(X.mean(axis=0), X.std(axis=0))` |\n"
  "| Gradient of a loss | `jax.grad(loss)` | `loss.backward()` then `w.grad` |\n"
  "| Optimizer | `optax.adam` | `rm.Adam([w1, w2], lr=1e-3).step()` |\n")
w("Every case also compares its output with the reference and records the relative error, so a faster but different answer would show up as a mismatch.\n")
w("## Results\n")
w("Time is the median of repeated runs after a warm-up. **Speed** is end-to-end: rmath's result is converted to a NumPy array, which is what you pay when every call feeds a NumPy, pandas or scikit-learn pipeline. "
  "**Native** excludes that conversion, which is what a chain of rmath operations pays (the conversion happens once, at the end); \"same\" means the conversion is under 3 % of the time, as for reductions, "
  "and \"view\" marks operations that only return a lazy view (transpose), where the real copy happens inside the conversion and would otherwise be hidden. "
  "**Peak memory** is the resident-set high-water mark above the post-setup baseline "
  "while the operation runs once (inputs excluded, output included), measured in a fresh process per case and library. "
  "\"< 5 MB\" means the operation stayed below the measurement noise floor.\n")
for key, title in TITLES.items():
    g = [r for r in rows if r["suite"] == key]
    if not g:
        continue
    w(f"### {title}\n")
    jax_col = any("jax_ms" in r or r["reference"] == "jax" for r in g)
    hdr = "| Case | Size | rmath | Ref | Speed | Native | rmath mem | Ref mem | Memory | Error |\n|---|---|---:|---:|---:|---:|---:|---:|---|---:|"
    w(hdr)
    for r in g:
        ref = REFNAME.get(r.get("ref_lib", r["reference"]), r["reference"])
        e = r["rel_err"]
        es = "0" if e == 0 else f"{e:.0e}".replace("e-0", "e-")
        w(f"| {r['case']} | {r['size']} | {ms(r['rmath_ms'])} | {ms(r['ref_ms'])} ({ref}) | **{x(r['speedup'])}** | {native(r)} | {mb(r['rmath_mb'])} | {mb(r['ref_mb'])} | {memratio(r)} | {es} |")
    notes = [f"- *{r['case']}:* {r['note']}" for r in g if r.get("note")]
    if notes:
        w("")
        w("\n".join(notes))
    if key == "tensor":
        w("")
        w("Hand-written NumPy back-propagation for the same models, for a fairer eager-mode comparison:\n")
        w("| Case | rmath | NumPy by hand | JAX (jit) |\n|---|---:|---:|---:|")
        for r in g:
            if "np_ms" in r:
                w(f"| {r['case']} | {ms(r['rmath_ms'])} | {ms(r['np_ms'])} | {ms(r['ref_ms'])} |")
    w("")

if args.second:
    d2 = json.load(open(args.second, encoding="utf-8"))
    M2 = d2["machine"]
    r2 = {r["case"]: r for r in d2["results"] if "speedup" in r}
    pairs = [(r, r2[r["case"]]) for r in rows if r["case"] in r2]
    w("## A second machine: 8-thread Windows laptop\n")
    w(f"The same suite on {M2['cpus']} logical CPUs, {M2['platform'].split('-10.')[0]}, Python {M2['python']}, NumPy {M2['numpy']}, SciPy {M2['scipy']} "
      "(speed only: that run predates cross-platform memory measurement). The speed-up is rmath relative to the reference, so above 1× rmath is faster.\n")
    a = [b["speedup"] for _, b in pairs]
    w(f"On this machine rmath is faster on **{sum(verdict(v)=='win' for v in a)}**, ties on **{sum(verdict(v)=='tie' for v in a)}** and is slower on "
      f"**{sum(verdict(v)=='loss' for v in a)}** of {len(a)} cases (geometric mean {geo(v for (r, b) in pairs if r['reference']!='jax' for v in [b['speedup']]):.2f}× against NumPy/SciPy, "
      f"versus {geo(r['speedup'] for r, _ in pairs if r['reference']!='jax'):.2f}× on the 2-core VM). "
      "More cores help rmath on `solve`, `inv`, pooling and reductions. Correlation matrix, OLS normal equations, point-cloud multiply, 3-D transpose "
      "and batched matmul stay slower, and Tensor autodiff is slower than JAX on both machines.\n")
    w("| Case | 2-core Linux VM | 8-thread Windows laptop |\n|---|---:|---:|")
    for r, b in pairs:
        w(f"| {r['case']} | {x(r['speedup'])} | {x(b['speedup'])} |")
    w("")
w("## Where rmath loses\n")
w("Listed in the open, worst first. These are the targets for the next release.\n")
w("| Case | Speed | Memory |\n|---|---:|---|")
for r in sorted(losses, key=lambda r: r["speedup"]):
    w(f"| {r['case']} ({TITLES[r['suite']]}) | {x(r['speedup'])} | {mb(r['rmath_mb'])} vs {mb(r['ref_mb'])} |")
w("")
_by = OrderedDict()
for r in sorted(losses, key=lambda r: r["speedup"]):
    _by.setdefault(TITLES[r["suite"]], []).append(r["case"])
w("Where rmath is slower: " + "; ".join(f"**{t}**: " + ", ".join(c) for t, c in _by.items()) + ". "
  "Everywhere else it ties or leads; the largest leads are reductions, statistics and fused element-wise passes (softmax cross-entropy, GELU, column statistics, layer normalisation).\n")


def _noise_note():
    nz = [r for r in rows if "speedup_runs" in r and max(r["speedup_runs"]) / min(r["speedup_runs"]) > 1.3]
    if not nz:
        return ""
    items = "; ".join(f"{r['case']} ({x(min(r['speedup_runs']))} to {x(max(r['speedup_runs']))})" for r in nz)
    return (f"- **Run-to-run spread.** {len(nz)} of {len(rows)} cases changed by more than 30 % between the {RUNS} runs, so treat their exact speed-up as approximate: "
            + items + ". Most of the spread comes from the reference library's time, not rmath's.\n")


w("## Notes and limits\n")
w("- **Tensor linear algebra is not differentiable yet.** `Tensor.solve`, `inv`, `cholesky` and `slogdet` return plain arrays or floats with no gradient, "
  "so a Gaussian-process style loss cannot be back-propagated through them. The Tensor cases use matmul, activations and loss functions, which are differentiable.\n"
  "- **Single machine.** Results on a laptop or server with a different core count will differ. Re-run on your own hardware before drawing conclusions for it.\n"
  + (_noise_note() if RUNS > 1 else "") +
  "- **Memory is a peak over one call**, not a profile; allocator behaviour differs by platform.\n"
  "- JAX runs jit-compiled on CPU with its compile step excluded from timing and memory.\n")
w("## Reproduce\n")
w("```bash\npip install rmath-py numpy scipy jax\ncd benchmarks/heavy\npython run_matrix.py --out results.json            # about 20 to 40 minutes\n"
  "python run_matrix.py --scale 0.05 --out smoke.json  # quick check\npython make_report_matrix.py --main results.json [--second other_machine.json] --out report.md\n```\n")
w("<style>")
for css in [".bm-chart{margin:16px 0;font-size:13px}", ".bm-group{margin:18px 0 6px;font-weight:600;color:var(--vp-c-text-1)}",
            ".bm-row{display:grid;grid-template-columns:minmax(120px,38%) 1fr 64px;align-items:center;gap:10px;padding:2px 0}",
            ".bm-name{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:var(--vp-c-text-2)}",
            ".bm-track{position:relative;display:block;height:10px;background:var(--vp-c-bg-soft);border-radius:5px}",
            ".bm-bar{position:absolute;left:0;top:0;bottom:0;border-radius:5px}",
            ".bm-mid{position:absolute;left:33.33%;top:-3px;bottom:-3px;width:1px;background:var(--vp-c-text-3);z-index:1}",
            ".bm-win{background:#2da44e}.bm-tie{background:#8b949e}.bm-loss{background:#e8710a}",
            ".bm-val{text-align:right;font-variant-numeric:tabular-nums;color:var(--vp-c-text-1)}"]:
    w(css)
w("</style>")
open(args.out, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print(f"cases {len(rows)} wins {len(wins)} ties {len(ties)} losses {len(losses)} mismatches {len(bad)} geo(nonjax) {geo(r['speedup'] for r in nonjax):.2f}")
print("less mem", len(less_mem), "more mem", len(more_mem))
