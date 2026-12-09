"""Generate dark-themed HTML report for 2D benchmarks."""
from __future__ import annotations
from comparisons_2d.runner import format_time, MATRIX_SIZES


def _speedup(rmath_time, other_time):
    if rmath_time is None or other_time is None or other_time == 0:
        return None
    return other_time / rmath_time


def generate_html_2d(results: dict, output_path: str):
    html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>rmath 2D Benchmark Report</title>
<style>
body { background: #0d1117; color: #c9d1d9; font-family: 'Segoe UI', monospace; margin: 20px; }
h1 { color: #58a6ff; border-bottom: 1px solid #30363d; padding-bottom: 10px; }
h2 { color: #79c0ff; margin-top: 30px; }
h3 { color: #d2a8ff; }
table { border-collapse: collapse; margin: 10px 0; width: 100%; }
th { background: #161b22; color: #58a6ff; padding: 8px 12px; text-align: left; border: 1px solid #30363d; }
td { padding: 6px 12px; border: 1px solid #30363d; font-family: monospace; }
tr:nth-child(even) { background: #161b22; }
tr:nth-child(odd) { background: #0d1117; }
.fast { color: #3fb950; font-weight: bold; }
.slow { color: #f85149; }
.na { color: #8b949e; }
.summary { background: #161b22; padding: 15px; border-radius: 8px; margin: 15px 0; border: 1px solid #30363d; }
.badge { display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 0.85em; margin: 2px; }
.badge-fast { background: #1a3a2a; color: #3fb950; }
.badge-slow { background: #3a1a1a; color: #f85149; }
.badge-even { background: #2a2a1a; color: #d29922; }
</style>
</head>
<body>
<h1>rmath 2D Benchmark Report</h1>
<p>Matrix sizes: """ + ", ".join(f"{r}x{c} ({r*c:,} elem)" for r, c in MATRIX_SIZES) + """</p>
<p>Backends: NumPy, PyTorch (CPU), rmath.Array, rmath.Tensor</p>
<p>Warmup=3, Repeats=5, median reported</p>
"""

    # Summary table
    html += "<h2>Summary: rmath.Array vs competitors at largest matrix</h2>\n"
    html += "<table><tr><th>Operation</th>"
    backend_names = ["NumPy", "PyTorch", "rmath.Array", "rmath.Tensor"]
    for bn in backend_names:
        html += f"<th>vs {bn}</th>"
    html += "</tr>\n"

    largest = f"{MATRIX_SIZES[-1][0]}x{MATRIX_SIZES[-1][1]}"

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
                    html += f"<td class='na'>~parity</td>"
            else:
                html += "<td class='na'>N/A</td>"
        html += "</tr>\n"
    html += "</table>\n"

    # Detailed per-operation tables
    html += "<h2>Detailed Results by Operation</h2>\n"

    categories = {}
    for op_tag, size_data in results.items():
        # determine category from first result
        for bn in backend_names:
            if bn in size_data.get(largest, {}):
                pass
        cat = "other"
        if "axis" in op_tag:
            cat = "reduction_axis"
        elif op_tag in ("sin","cos","exp","log","tanh","sqrt","abs"):
            cat = "elementwise"
        elif op_tag in ("add","mul"):
            cat = "arithmetic"
        elif op_tag in ("sum","mean","max","min","std","var"):
            cat = "reduction"
        elif op_tag in ("matmul","trace","norm_frobenius","inv","det","svd","eigh","qr","solve","cholesky"):
            cat = "matrix/linalg"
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

            for (rows, cols) in MATRIX_SIZES:
                size_key = f"{rows}x{cols}"
                row_data = size_data.get(size_key, {})
                html += f"<tr><td>{rows}x{cols}</td>"
                for bn in backend_names:
                    t = row_data.get(bn)
                    if t is not None:
                        html += f"<td>{format_time(t)}</td>"
                    else:
                        html += "<td class='na'>N/A</td>"

                rmath_t = row_data.get("rmath.Array")
                np_t = row_data.get("NumPy")
                torch_t = row_data.get("PyTorch")

                sp_np = _speedup(rmath_t, np_t)
                sp_torch = _speedup(rmath_t, torch_t)

                if sp_np is not None:
                    cls = "fast" if sp_np > 1.2 else ("slow" if sp_np < 0.8 else "na")
                    html += f"<td class='{cls}'>{sp_np:.1f}x</td>"
                else:
                    html += "<td class='na'>N/A</td>"

                if sp_torch is not None:
                    cls = "fast" if sp_torch > 1.2 else ("slow" if sp_torch < 0.8 else "na")
                    html += f"<td class='{cls}'>{sp_torch:.1f}x</td>"
                else:
                    html += "<td class='na'>N/A</td>"

                html += "</tr>\n"
            html += "</table>\n"

    html += "</body></html>"

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
