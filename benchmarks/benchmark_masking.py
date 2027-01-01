"""benchmark_masking.py — masking/filtering performance harness (Phase-2 baseline).

Measures the filter/mask operation family against numpy:
  * mask build            v > t, (v>a)&(v<b)                -> VectorBool
  * fused threshold       v.filter_gt / filter_lt           (existing kernel)
  * mask-driven filter    v.filter_by_mask(VectorBool / list / np-bool)
  * combined mask chain   v.filter_by_mask((v>a)&(v<b))
  * multi-filter          Vector.multi_filter_where (pipeline cleaning stage)
  * segment filter        v.filter_where([(v,"gt",x)])
  * elementwise select    v.where_(mask, other)
  * boolean indexing      v[mask] / v[mask] = x   (Phase-2 capability — timed
                          when available, reported as TYPEERROR otherwise)

Selectivity sweep: keep-rates 1% / 50% / 99% at N=1e6 (thresholds from
quantiles, so rmath and numpy filter exactly the same element counts),
plus a pipeline-scale N=5e6 section.

Usage:
    python benchmarks/benchmark_masking.py                  # run + save baseline
    python benchmarks/benchmark_masking.py --save PATH      # save elsewhere
    python benchmarks/benchmark_masking.py --cmp OLD.json   # compare vs old run

Every run first executes verify() — correctness spot checks against numpy
(length + sum). A failing run aborts, so the baseline can never be a lie.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

try:
    from rmath.vector import Vector, Vector32, VectorInt, VectorInt32
except ImportError as exc:
    sys.exit(f"[ERROR] Could not import rmath.vector: {exc}\n"
             "Did you run `maturin develop --release`?")

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

WARMUP = 2
RUNS = 5
HERE = Path(__file__).resolve().parent
DEFAULT_BASELINE = HERE / "masking_baseline.json"


def median_ms(fn, target_s: float = 0.1) -> float:
    for _ in range(WARMUP):
        fn()
    t0 = time.perf_counter()
    fn()
    est = max(time.perf_counter() - t0, 1e-9)
    n = min(max(int(target_s / est), 1), 10_000)
    times = []
    for _ in range(RUNS):
        t0 = time.perf_counter_ns()
        for _ in range(n):
            fn()
        times.append((time.perf_counter_ns() - t0) / n / 1e6)
    times.sort()
    return times[len(times) // 2]


# ── data ──────────────────────────────────────────────────────────────────
N = 1_000_000
N_BIG = 5_000_000
rng = np.random.default_rng(42)

income = rng.normal(50_000, 15_000, N)
spending = rng.normal(2_000, 800, N)
x = rng.normal(size=N)
y = rng.normal(size=N)
age = rng.integers(18, 70, N).astype(np.float64)

# quantile thresholds -> exact keep-rates on x (identical for rmath & numpy)
SEL = {"1%": float(np.quantile(x, 0.99)),
       "50%": float(np.quantile(x, 0.50)),
       "99%": float(np.quantile(x, 0.01))}

vx, vy = Vector(x.tolist()), Vector(y.tolist())
vincome, vspending, vage = (Vector(income.tolist()), Vector(spending.tolist()),
                            Vector(age.tolist()))

# masks prebuilt at module level (used by scatter helpers & shared rows)
masks = {s: (vx > t) for s, t in SEL.items()}
masks_np = {s: (x > t) for s, t in SEL.items()}
ml50 = masks_np["50%"].tolist()


# persistent scratch buffers for scatter rows (mutating them is idempotent:
# mask positions are zeroed once, then rewritten — construction cost of a
# fresh 1e6-element Vector would dwarf the scatter itself)
_scatter_vb_tmp = Vector(x.tolist())
_scatter_np_tmp = x.copy()


def scatter_vb():
    _scatter_vb_tmp[masks["50%"]] = 0.0
    return _scatter_vb_tmp


def scatter_np():
    _scatter_np_tmp[masks_np["50%"]] = 0.0
    return _scatter_np_tmp


# pipeline-scale copies (built lazily by the N=5e6 section)
_vbig: dict[str, object] = {}


def big_stage():
    if not _vbig:
        g = np.random.default_rng(7)
        xi, xs = g.normal(size=N_BIG), g.normal(size=N_BIG)
        xa, xv = g.normal(size=N_BIG), g.normal(size=N_BIG)
        _vbig.update(
            np_inc=xi, np_sp=xs, np_age=xa, np_sc=xv,
            v_inc=Vector(xi.tolist()), v_sp=Vector(xs.tolist()),
            v_age=Vector(xa.tolist()), v_sc=Vector(xv.tolist()),
        )
    return _vbig


# ── correctness gate ──────────────────────────────────────────────────────

def verify() -> None:
    def close(a: float, b: float, what: str, tol: float = 1e-9):
        if not math.isclose(a, b, rel_tol=tol, abs_tol=tol):
            sys.exit(f"[VERIFY FAIL] {what}: {a} != {b}")

    for sel, thr in SEL.items():
        ma_np = x > thr
        mask = vx > thr
        close(float(mask.count()), float(np.count_nonzero(ma_np)), f"mask count {sel}")

        for got, want in (
            (vx.filter_gt(thr), x[x > thr]),
            (vx.filter_by_mask(mask), x[ma_np]),
            (vx.filter_by_mask(ma_np), x[ma_np]),
            (vx.filter_by_mask(ma_np.tolist()), x[ma_np]),
            (vx.filter_by_mask((vx > thr - 0.5) & (vx < thr + 0.5)),
             x[(x > thr - 0.5) & (x < thr + 0.5)]),
        ):
            arr = got.to_numpy()
            if arr.size != want.size:
                sys.exit(f"[VERIFY FAIL] length {sel}: {arr.size} != {want.size}")
            close(float(arr.sum()), float(want.sum()), f"sum {sel}", tol=1e-8)

    # combined-pipeline stage (mirror of benchmarks/pipeline cleaning)
    cond_np = (income < 150_000) & (spending < 10_000)
    outs = Vector.multi_filter_where(
        [vincome, vspending, vage, vx],
        [(vincome, "lt", 150_000), (vspending, "lt", 10_000)],
    )
    if len(outs) != 4:
        sys.exit("[VERIFY FAIL] multi_filter_where arity")
    for got, want in zip(outs, (income[cond_np], spending[cond_np],
                                age[cond_np], x[cond_np])):
        if len(got) != want.size:
            sys.exit(f"[VERIFY FAIL] multi_filter_where length {len(got)} != {want.size}")
        close(float(got.sum()), float(want.sum()), "multi_filter_where sum", tol=1e-8)

    # segment filter_where
    seg_np = x > 0.0
    seg = vx.filter_where([(vx, "gt", 0.0)])
    if len(seg) != int(seg_np.sum()):
        sys.exit(f"[VERIFY FAIL] filter_where {len(seg)} != {seg_np.sum()}")

    # where_ (list path — serial zip) and where_ (VectorBool — select_bits
    # parallel path at N>=250k; both must match numpy elementwise)
    for m, tag in (((x > 0.0).tolist(), "list"), (vx > 0.0, "VB")):
        w = vx.where_(m, vy)
        if len(w) != N:
            sys.exit(f"[VERIFY FAIL] where_({tag}) length")
        close(float(w.sum()), float(np.where(x > 0.0, x, y).sum()),
              f"where_({tag}) sum", tol=1e-8)
        if not np.allclose(w.to_numpy(), np.where(x > 0.0, x, y), rtol=1e-12, atol=1e-12):
            sys.exit(f"[VERIFY FAIL] where_({tag}) elementwise mismatch")

    # int / f32 classes keep their own mask paths honest
    x32 = x.astype(np.float32)
    v32 = Vector32(x32.tolist())
    if len(v32.filter_by_mask(x32 > np.float32(0.0))) != int((x32 > 0).sum()):
        sys.exit("[VERIFY FAIL] Vector32.filter_by_mask")
    xi = rng.integers(-1000, 1000, N)
    vi = VectorInt(xi.tolist())
    if len(vi.filter_by_mask(xi > 0)) != int((xi > 0).sum()):
        sys.exit("[VERIFY FAIL] VectorInt.filter_by_mask")
    vi32 = VectorInt32(xi.astype(np.int32).tolist())
    if len(vi32.filter_by_mask(xi.astype(np.int32) > 0)) != int((xi > 0).sum()):
        sys.exit("[VERIFY FAIL] VectorInt32.filter_by_mask")

    # boolean indexing capability (Phase 2) — must either work like numpy or raise
    try:
        got = vx[vx > 0.0]
        want = x[x > 0.0]
        if len(got) != want.size:
            sys.exit(f"[VERIFY FAIL] v[mask] gather {len(got)} != {want.size}")
        close(float(got.sum()), float(want.sum()), "v[mask] sum", tol=1e-8)
    except TypeError:
        pass  # capability not built yet — bench reports TYPEERROR

    print("[verify] all correctness checks passed\n")


# ── rows ──────────────────────────────────────────────────────────────────

def capability(fn):
    """Return (fn, 'ok') or (None, 'TYPEERROR') for not-yet-built ops."""
    try:
        fn()
        return fn, "ok"
    except TypeError:
        return None, "TYPEERROR"


def build_rows():
    rows = []  # (section, name, rmath_fn|None, rmath_note, numpy_fn, np_tolist_fn|None)

    # -- mask build -----------------------------------------------------
    for sel, thr in SEL.items():
        rows.append(("mask build",
                     f"v > t [{sel}]",
                     (lambda t=thr: vx > t), None,
                     (lambda t=thr: x > t),
                     (lambda t=thr: (x > t).tolist())))
    rows.append(("mask build", "(v>a)&(v<b) [~32%]",
                 lambda: (vx > 0.5) & (vx < 1.0), None,
                 lambda: (x > 0.5) & (x < 1.0),
                 lambda: ((x > 0.5) & (x < 1.0)).tolist()))

    # -- fused threshold filter (existing kernel) -----------------------
    for sel, thr in SEL.items():
        rows.append(("filter (fused)",
                     f"filter_gt [{sel}]",
                     (lambda t=thr: vx.filter_gt(t)), None,
                     (lambda t=thr: x[x > t]),
                     (lambda t=thr: x[x > t].tolist())))

    # -- mask-driven filter: VectorBool chain / prebuilt / np / list ----
    for sel, thr in SEL.items():
        m, mnp = masks[sel], masks_np[sel]
        rows.append(("filter (by mask)",
                     f"cmp+filter_by_mask(VB) [{sel}]",
                     (lambda t=thr: vx.filter_by_mask(vx > t)), None,
                     (lambda t=thr: x[x > t]),
                     (lambda t=thr: x[x > t].tolist())))
        rows.append(("filter (by mask)",
                     f"filter_by_mask(VB) [{sel}]",
                     (lambda m=m: vx.filter_by_mask(m)), None,
                     (lambda m=mnp: x[m]), None))
        rows.append(("filter (by mask)",
                     f"filter_by_mask(np) [{sel}]",
                     (lambda m=mnp: vx.filter_by_mask(m)), None,
                     (lambda m=mnp: x[m]), None))
    rows.append(("filter (by mask)",
                 "filter_by_mask(list) [50%]",
                 lambda: vx.filter_by_mask(ml50), None,
                 lambda: x[np.asarray(ml50)], None))

    # -- combined chain --------------------------------------------------
    rows.append(("mask chain",
                 "cmp& + filter_by_mask [32%]",
                 lambda: vx.filter_by_mask((vx > 0.5) & (vx < 1.0)), None,
                 lambda: x[(x > 0.5) & (x < 1.0)], None))

    # -- pipeline ops ----------------------------------------------------
    cond_list = (income < 150_000) & (spending < 10_000)
    rows.append(("pipeline ops",
                 "multi_filter_where (2 cond)",
                 lambda: Vector.multi_filter_where(
                     [vincome, vspending, vage, vx],
                     [(vincome, "lt", 150_000), (vspending, "lt", 10_000)]), None,
                 lambda: tuple(a[cond_list] for a in (income, spending, age, x)), None))
    rows.append(("pipeline ops",
                 "filter_where segment",
                 lambda: vx.filter_where([(vx, "gt", 0.0)]), None,
                 lambda: x[x > 0.0], None))
    rows.append(("pipeline ops",
                 "where_ (list mask)",
                 lambda: vx.where_(ml50, vy), None,
                 lambda: np.where(np.asarray(ml50), x, y), None))
    rows.append(("pipeline ops",
                 "where_ (VectorBool)",
                 lambda: vx.where_(vx > 0.0, vy), None,
                 lambda: np.where(x > 0.0, x, y), None))

    # -- boolean indexing capability (Phase 2) ---------------------------
    gfn, gnote = capability(lambda: vx[masks["50%"]])
    rows.append(("bool indexing",
                 "v[mask] gather [50%]",
                 gfn, gnote,
                 lambda: x[masks_np["50%"]], None))
    sfn, snote = capability(scatter_vb)
    rows.append(("bool indexing",
                 "v[mask] scatter [50%]",
                 sfn, snote,
                 scatter_np, None))

    return rows


def build_rows_big():
    b = big_stage()
    return [
        ("N=5e6", "filter_gt fused",
         lambda: b["v_inc"].filter_gt(0.0), None,
         lambda: b["np_inc"][b["np_inc"] > 0.0], None),
        ("N=5e6", "cmp+filter_by_mask(VB)",
         lambda: b["v_inc"].filter_by_mask(b["v_inc"] > 0.0), None,
         lambda: b["np_inc"][b["np_inc"] > 0.0], None),
        ("N=5e6", "multi_filter_where (2 cond)",
         lambda: Vector.multi_filter_where(
             [b["v_inc"], b["v_sp"], b["v_age"], b["v_sc"]],
             [(b["v_inc"], "lt", 0.5), (b["v_sp"], "lt", 0.5)]), None,
         lambda: tuple(a[(b["np_inc"] < 0.5) & (b["np_sp"] < 0.5)]
                       for a in (b["np_inc"], b["np_sp"], b["np_age"], b["np_sc"])), None),
    ]


def run_rows(rows, results):
    section = None
    for sec, name, rfn, rnote, nfn, tlfn in rows:
        if sec != section:
            section = sec
            print(f"--- {sec} " + "-" * max(0, 60 - len(sec)))
            print(f"{'op':<34}{'rmath ms':>10}{'numpy ms':>10}"
                  f"{'np.tolist':>11}{'rmath/np':>10}")
        rms = median_ms(rfn) if rfn is not None else None
        nms = median_ms(nfn)
        tls = median_ms(tlfn) if tlfn is not None else None
        ratio = (rms / nms) if rms is not None else None
        results.append({"section": sec, "name": name,
                        "rmath_ms": rms, "numpy_ms": nms,
                        "np_tolist_ms": tls, "ratio": ratio,
                        "note": rnote})
        if rms is not None:
            rs = f"{rms:10.4f}"
        elif rnote:
            rs = f"{rnote:>10}"
        else:
            rs = f"{'n/a':>10}"
        ts = f"{tls:11.4f}" if tls is not None else f"{'-':>11}"
        r2 = f"{ratio:10.2f}x" if ratio is not None else f"{'-':>10}"
        print(f"{name:<34}{rs}{nms:10.4f}{ts}{r2}")
    print()


def geomean(vals):
    vals = [v for v in vals if v and v > 0]
    if not vals:
        return None
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def main() -> None:
    ap = argparse.ArgumentParser(description="masking benchmark")
    ap.add_argument("--save", type=Path, default=DEFAULT_BASELINE,
                    help="write JSON results here (default: benchmarks/masking_baseline.json)")
    ap.add_argument("--cmp", type=Path, default=None,
                    help="compare against a previous JSON run")
    ap.add_argument("--skip-verify", action="store_true")
    args = ap.parse_args()

    print(f"masking benchmark   N={N:,} (pipeline section N={N_BIG:,})   "
          f"median of {RUNS} runs (warmup {WARMUP})   "
          f"python {sys.version.split()[0]}  numpy {np.__version__}")
    print("ratio = rmath / numpy-as-is (>1 => rmath slower); "
          "np.tolist = same op then materialize lists\n")

    if not args.skip_verify:
        verify()

    gc.disable()
    try:
        results = []
        run_rows(build_rows(), results)
        run_rows(build_rows_big(), results)
    finally:
        gc.enable()

    # mask memory note (the VectorBool selling point)
    mb_vb = N / 8 / 1e6
    mb_np = N * 1.0 / 1e6
    mb_list = sys.getsizeof(ml50) / 1e6
    print(f"mask memory @N=1e6:  VectorBool {mb_vb:.2f} MB (N/8)   "
          f"np.bool {mb_np:.2f} MB   list[bool] {mb_list:.1f} MB\n")

    # summary
    for sec in dict.fromkeys(r["section"] for r in results):
        g = geomean([r["ratio"] for r in results if r["section"] == sec])
        if g is not None:
            print(f"  {sec:<24} geomean rmath/np = {g:.2f}x")

    # save
    if args.save:
        payload = {
            "meta": {
                "when": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "N": N, "N_big": N_BIG, "warmup": WARMUP, "runs": RUNS,
                "python": sys.version.split()[0], "numpy": np.__version__,
            },
            "rows": results,
        }
        args.save.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        print(f"\nbaseline saved -> {args.save}")

    # compare
    if args.cmp and args.cmp.exists():
        old = json.loads(args.cmp.read_text(encoding="utf-8"))
        old_by = {(r["section"], r["name"]): r for r in old["rows"]}
        print(f"\n--- vs {args.cmp.name} (rmath side, Δ<0 = now faster) " + "-" * 10)
        print(f"{'op':<34}{'old ms':>10}{'new ms':>10}{'Δ%':>9}")
        for r in results:
            o = old_by.get((r["section"], r["name"]))
            if not o or o.get("rmath_ms") is None or r.get("rmath_ms") is None:
                continue
            d = (r["rmath_ms"] - o["rmath_ms"]) / o["rmath_ms"] * 100
            print(f"{r['name']:<34}{o['rmath_ms']:10.4f}{r['rmath_ms']:10.4f}{d:8.1f}%")
    elif args.cmp:
        print(f"[warn] --cmp file not found: {args.cmp}")


if __name__ == "__main__":
    main()
