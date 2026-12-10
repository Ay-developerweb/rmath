"""Generate dark-themed HTML report for 3D benchmarks."""
from __future__ import annotations
from comparisons_3d.runner import format_time, MATRIX_3D_SIZES


def _speedup(rmath_time, other_time):
    if rmath_time is None or other_time is None or other_time == 0:
        return None
    return other_time / rmath_time


def generate_html_3d(results: dict, output_path: str):
    backend_names = ["NumPy", "PyTorch", "rmath.Array", "rmath.Tensor"]

    html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>rmath 3D Benchmark Report</title>
<style>
body { background: #0d1117; color: #c9d1d9; font-family: 'Segoe UI', monospace; margin: 20px; }
h1 { color: #58a6ff; border-bottom: 1px solid #30363d; padding-bottom: 10px; }
h2 { color: #79c0ff; margin-top: 30px; }
h3 { color: #d2a8ff; }
table { border-collapse: collapse; margin: 10px 0; width: 100%%; }
th { background: #161b22; color: #58a6ff; padding: 8px 12px; text-align: left; border: 1px solid #30363d; }
td { padding: 6px 12px; border: 1px solid #30363d; font-family: monospace; }
tr:nth-child(even) { background: #161b22; }
tr:nth-child(odd) { background: #0d1117; }
.fast { color: #3fb950; font-weight: bold; }
.slow { color: #f85149; }
.na { color: #8b949e; }
</style>
</head>
<body>
<h1>rmath 3D Benchmark Report</h1>
<p>Sizes: """ + ", ".join(f"{b}x{r}x{c} ({b*r*c:,} elem)" for b, r, c in MATRIX_3D_SIZES) + """</p>
<p>Backends: NumPy, PyTorch (CPU), rmath.Array, rmath.Tensor</p>
<p>Warmup=3, Repeats=5, median reported</p>
"""

    # Summary table at largest size
    html += "<h2>Summary: rmath.Array vs competitors at largest 3D tensor</h2>\n"
    html += "<table><tr><th>Operation</th>"
    for bn in backend_names:
        html += f"<th>vs {bn}</th>"
    html += "</tr>\n"

    largest = f"{MATRIX_3D_SIZES[-1][0]}x{MATRIX_3D_SIZES[-1][1]}x{MATRIX_3D_SIZES[-1][2]}"

    for op_tag, size_data in results.items():
        largest_data = size_data.get(largest, {})
        rmath_a_time = largest_data.get("rmath.Array")
        if rmath_a_time is None:
            continue
        html += f"<tr><td>{op_tag}</td>"
        for bn in backend_names:
            if bn == "rmath.Array":
                html += "<td class='na'>-</td>"
                continue
            other_time = largest_data.get(bn)
            sp = _speedup(rmath_a_time, other_time)
            if sp is not None:
                if sp > 1.5:
                    html += f"<td class='fast'>{sp:.1f}x faster</td>"
                elif sp < 0.67:
                    html += f"<td class='slow'>{1/sp:.1f}x slower</td>"
                else:
                    html += "<td class='na'>~parity</td>"
            else:
                html += "<td class='na'>N/A</td>"
        html += "</tr>\n"
    html += "</table>\n"

    # Detailed tables per category
    html += "<h2>Detailed Results by Operation</h2>\n"

    categories = {}
    for op_tag in results:
        cat = "other"
        if "axis" in op_tag:
            cat = "reduction_axis"
        elif op_tag in ("sin","cos","exp","log","tanh","sqrt","abs"):
            cat = "elementwise"
        elif op_tag in ("add","mul"):
            cat = "arithmetic"
        elif op_tag in ("sum","mean","max","min","std","var"):
            cat = "reduction"
        elif op_tag in ("matmul",):
            cat = "matrix"
        elif op_tag in ("transpose","reshape","flatten"):
            cat = "shape"
        categories.setdefault(cat, []).append(op_tag)

    for cat, op_tags in categories.items():
        html += f"<h3>{cat.upper()}</h3>\n"
        for op_tag in op_tags:
            size_data = results[op_tag]
            html += f"<h4>{op_tag}</h4>\n"
            html += "<table><tr><th>Size</th>"
            for bn in backend_names:
                html += f"<th>{bn}</th>"
            html += "<th>Array vs NumPy</th><th>Array vs Torch</th></tr>\n"

            for (b_sz, r_sz, c_sz) in MATRIX_3D_SIZES:
                size_key = f"{b_sz}x{r_sz}x{c_sz}"
                row_data = size_data.get(size_key, {})
                html += f"<tr><td>{size_key}</td>"
                for bn in backend_names:
                    t = row_data.get(bn)
                    html += f"<td>{format_time(t) if t is not None else 'N/A'}</td>"

                rmath_t = row_data.get("rmath.Array")
                np_t = row_data.get("NumPy")
                torch_t = row_data.get("PyTorch")

                sp_np = _speedup(rmath_t, np_t)
                sp_torch = _speedup(rmath_t, torch_t)

                for sp in [sp_np, sp_torch]:
                    if sp is not None:
                        cls = "fast" if sp > 1.2 else ("slow" if sp < 0.8 else "na")
                        html += f"<td class='{cls}'>{sp:.1f}x</td>"
                    else:
                        html += "<td class='na'>N/A</td>"

                html += "</tr>\n"
            html += "</table>\n"

    html += "</body></html>"

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
