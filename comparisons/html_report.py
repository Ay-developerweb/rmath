"""
comparisons/html_report.py
============================
Generate a self-contained HTML comparison report with multi-size scaling tables.
"""

from __future__ import annotations
import html
import os
from datetime import datetime
from typing import List

from .runner import BenchGroup, BenchResult, SIZE_TIERS, WARMUP, REPEATS


def _color_for_speedup(x: float) -> str:
    if x >= 10.0:  return "#0d7c3d"
    if x >= 5.0:   return "#2d8f4e"
    if x >= 2.0:   return "#5a9e3e"
    if x >= 1.0:   return "#8a7d3e"
    if x >= 0.5:   return "#b8860b"
    return "#c0392b"


def _badge(correct: bool, skipped: bool, error) -> str:
    if skipped:
        return '<span class="badge skip">SKIP</span>'
    if error:
        return f'<span class="badge err">ERR</span>'
    if correct:
        return '<span class="badge ok">OK</span>'
    return '<span class="badge warn">DIFF</span>'


def generate_html(groups: List[BenchGroup], out_path: str, n_elements: int = 0):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Unique backend names & size labels
    backend_names = []
    size_labels = []
    for g in groups:
        for r in g.results:
            if r.backend not in backend_names:
                backend_names.append(r.backend)
            if r.size_label not in size_labels:
                size_labels.append(r.size_label)

    total_ops = len(groups)

    # Count wins at each size
    wins = {bn: 0 for bn in backend_names}
    total_comparisons = 0
    for g in groups:
        for sl in size_labels:
            active = [r for r in g.results if r.size_label == sl and not r.skipped and r.error is None and r.time_us > 0]
            if len(active) < 2:
                continue
            total_comparisons += 1
            best = min(active, key=lambda r: r.time_us)
            if best.backend in wins:
                wins[best.backend] += 1

    # Summary cards
    summary_html = ""
    summary_html += f'<div class="stat"><div class="num">{total_ops}</div><div class="label">Operations</div></div>'
    summary_html += f'<div class="stat"><div class="num">{len(size_labels)}</div><div class="label">Size Tiers</div></div>'
    for bn in backend_names:
        color = "#3fb950" if "rmath" in bn else "#58a6ff" if "NumPy" in bn else "#8b949e"
        summary_html += f'<div class="stat"><div class="num" style="color:{color}">{wins.get(bn, 0)}</div><div class="label">{html.escape(bn)} Fastest</div></div>'

    # Build scaling tables: one table per operation category
    # Group ops by category
    cats = {}
    for g in groups:
        cats.setdefault(g.spec.category, []).append(g)

    scaling_sections = ""
    for cat, cat_groups in sorted(cats.items()):
        scaling_sections += f'<h2>{html.escape(cat.upper())}</h2>\n'

        for g in cat_groups:
            spec = g.spec
            scaling_sections += f'<div class="op-block">\n'
            scaling_sections += f'<h3>{html.escape(spec.label)}</h3>\n'
            scaling_sections += '<table class="scaling">\n'

            # Header: Backend | 10K | 100K | 1M | 10M | speedup@10M
            header = '<tr><th>Backend</th>'
            for sl in size_labels:
                header += f'<th>{sl}</th>'
            header += '<th>vs NumPy (10M)</th></tr>'
            scaling_sections += header + '\n'

            # Find NumPy 10M time for speedup calc
            np_10m_time = 0
            last_sl = size_labels[-1] if size_labels else ""
            for r in g.results:
                if r.backend == "NumPy" and r.size_label == last_sl and r.time_us > 0:
                    np_10m_time = r.time_us
                    break

            for bn in backend_names:
                row = f'<tr><td class="op-label">{html.escape(bn)}</td>'
                for sl in size_labels:
                    r = next((x for x in g.results if x.backend == bn and x.size_label == sl), None)
                    if r is None or r.skipped:
                        row += '<td class="skip">-</td>'
                    elif r.error:
                        row += f'<td class="err" title="{html.escape(r.error)}">ERR</td>'
                    else:
                        # Format: microseconds or milliseconds
                        t = r.time_us
                        if t >= 1_000_000:
                            t_str = f"{t/1e6:.2f}s"
                        elif t >= 1_000:
                            t_str = f"{t/1e3:.1f}ms"
                        else:
                            t_str = f"{t:.0f}&mu;s"
                        badge = _badge(r.correct, False, None) if sl == size_labels[0] else ""
                        row += f'<td>{t_str}{badge}</td>'
                # Speedup at largest size
                r_last = next((x for x in g.results if x.backend == bn and x.size_label == last_sl), None)
                if r_last and r_last.time_us > 0 and np_10m_time > 0 and bn != "NumPy":
                    speedup = np_10m_time / r_last.time_us
                    color = _color_for_speedup(speedup)
                    row += f'<td style="color:{color};font-weight:700">{speedup:.1f}x</td>'
                else:
                    row += '<td>-</td>'
                row += '</tr>'
                scaling_sections += row + '\n'

            scaling_sections += '</table>\n</div>\n'

    # Correctness summary
    correctness_rows = ""
    for g in groups:
        for r in g.results:
            if r.skipped or r.error or r.n_elements > 100_000:
                continue
            if not r.correct:
                correctness_rows += f'''<tr class="fail-row">
                    <td>{html.escape(r.backend)}</td>
                    <td>{html.escape(r.op_label)}</td>
                    <td>{r.size_label}</td>
                    <td>{r.max_diff:.2e}</td>
                </tr>\n'''

    if not correctness_rows:
        correctness_rows = '<tr><td colspan="4" style="text-align:center;color:#2d8f4e;font-weight:600">All operations pass correctness check at 100K</td></tr>'

    html_content = f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>rmath Scaling Comparison</title>
<style>
:root {{
    --bg: #0d1117; --fg: #c9d1d9; --card: #161b22; --border: #30363d;
    --accent: #58a6ff; --ok: #3fb950; --warn: #d29922; --err: #f85149;
}}
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ font-family: -apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif;
       background: var(--bg); color: var(--fg); padding: 24px; max-width: 1400px; margin: 0 auto; }}
h1 {{ color: var(--accent); margin-bottom: 4px; }}
h2 {{ color: var(--accent); margin: 32px 0 12px; font-size: 1.15em; border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
h3 {{ color: var(--fg); margin: 16px 0 8px; font-size: 0.95em; }}
.meta {{ color: #8b949e; margin-bottom: 20px; font-size: 0.9em; }}
.summary {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin-bottom: 28px; }}
.stat {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 16px; text-align: center; }}
.stat .num {{ font-size: 2em; font-weight: 700; color: var(--accent); }}
.stat .label {{ font-size: 0.82em; color: #8b949e; margin-top: 2px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 0.85em; margin-bottom: 8px; }}
th, td {{ padding: 7px 10px; border-bottom: 1px solid var(--border); text-align: right; }}
th {{ background: var(--card); color: var(--accent); position: sticky; top: 0; }}
td:first-child, th:first-child {{ text-align: left; }}
.op-label {{ font-weight: 600; white-space: nowrap; }}
.op-block {{ margin-bottom: 20px; background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 12px 16px; }}
.op-block h3 {{ margin-top: 0; }}
table.scaling th {{ font-size: 0.82em; }}
table.scaling td {{ font-variant-numeric: tabular-nums; }}
.badge {{ display:inline-block; padding:1px 5px; border-radius:4px; font-size:0.72em; font-weight:600; margin-left:3px; }}
.badge.ok {{ background:#238636; color:#fff; }}
.badge.warn {{ background:#9e6a03; color:#fff; }}
.badge.err {{ background:#da3633; color:#fff; }}
.badge.skip {{ background:#30363d; color:#8b949e; }}
.skip {{ color: #484f58; }}
.err {{ color: var(--err); }}
.fail-row td {{ background: #2d1215; }}
.note {{ color: #8b949e; font-size: 0.82em; margin: 8px 0 24px; }}
</style>
</head>
<body>
<h1>rmath Scaling Comparison</h1>
<p class="meta">Generated {now} | Sizes: {", ".join(sl for sl, _ in SIZE_TIERS)} | Warmup={WARMUP} Repeats={REPEATS}</p>

<div class="summary">
{summary_html}
</div>

<h2>Scaling by Operation</h2>
<p class="note">Times shown at each size tier. Speedup column = NumPy time / rmath time at largest size.</p>
{scaling_sections}

<h2>Correctness (rmath vs NumPy at 100K)</h2>
<table>
<tr><th>Backend</th><th>Operation</th><th>Size</th><th>Max Diff</th></tr>
{correctness_rows}
</table>

<p class="note" style="margin-top:24px">Framework: comparisons/ &mdash; Backend ABC + OpSpec registry + multi-size fault-tolerant runner.</p>
</body>
</html>'''

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    return out_path
