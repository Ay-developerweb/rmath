RMath MATLAB-like Desktop

This small desktop app provides a MATLAB-like environment using RMath and PyQt6.

Features:
- Matrix editor (load/save CSV via RMath)
- Script editor with access to `matrix` (an `rmath.Array`), `Array`, `Vector`, and `rm_stats`
- Plot output using Matplotlib

Requirements:
- Python 3.8+
- PyQt6
- matplotlib
- rmath (local package)

Quick start (from the repository root):

```bash
python -m venv .venv
.venv\Scripts\activate     # Windows
pip install -r projects/rmath_matlab_desktop/requirements.txt
python projects/rmath_matlab_desktop/main.py
```

Notes:
- If `rmath` is provided by the workspace, you don't need to `pip install` it separately.
- The app tries to use `Array.load_csv_with_header()` for fast CSV ingestion; it falls back to pandas if needed.
