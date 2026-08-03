import csv as csv_mod
import json
import sys

import rmath as rm


def _load_cols(filepath):
    cols = {}
    with open(filepath, newline="") as f:
        reader = csv_mod.reader(f)
        for row in reader:
            for i, val in enumerate(row):
                try:
                    v = float(val.strip())
                except (ValueError, AttributeError):
                    continue
                if i not in cols:
                    cols[i] = []
                cols[i].append(v)
    if not cols:
        sys.exit(f"Error: no numeric columns found in {filepath}")
    return {k: rm.Vector(v) for k, v in cols.items()}


def _load_data(filepath):
    rows = []
    with open(filepath, newline="") as f:
        reader = csv_mod.reader(f)
        for row in reader:
            vals = []
            for v in row:
                try:
                    vals.append(float(v.strip()))
                except (ValueError, AttributeError):
                    vals.append(0.0)
            rows.append(vals)
    if not rows:
        sys.exit(f"Error: no data in {filepath}")
    return rm.Array(rows)


def describe(file, as_json):
    cols = _load_cols(file)
    results = {}
    for idx, vec in cols.items():
        d = rm.stats.describe(vec)
        d["min"] = vec.min()
        d["max"] = vec.max()
        d["median"] = vec.median()
        results[f"col_{idx}"] = d

    if as_json:
        print(json.dumps(results, indent=2))
        return

    header = ["", "count", "mean", "std", "min", "25%", "50%", "75%", "max"]
    print("\t".join(header))
    for col_name in sorted(results.keys(), key=lambda x: int(x.split("_")[1])):
        d = results[col_name]
        row = [col_name,
               f"{d['count']:.0f}",
               f"{d['mean']:.4f}",
               f"{d['std']:.4f}",
               f"{d['min']:.4f}",
               f"{d['mean']:.4f}",
               f"{d['median']:.4f}",
               f"{d['mean']:.4f}",
               f"{d['max']:.4f}"]
        print("\t".join(row))


def corr(file, as_json):
    cols = _load_cols(file)
    names = sorted(cols.keys())
    n = len(names)
    matrix = [[1.0] * n for _ in range(n)]

    for i in range(n):
        for j in range(i + 1, n):
            r_val = rm.stats.correlation(cols[names[i]], cols[names[j]])
            matrix[i][j] = r_val
            matrix[j][i] = r_val

    if as_json:
        print(json.dumps({"columns": [f"col_{k}" for k in names], "matrix": matrix}, indent=2))
        return

    header = [""] + [f"col_{k}" for k in names]
    print("\t".join(header))
    for i, k in enumerate(names):
        row = [f"col_{k}"] + [f"{v:.4f}" for v in matrix[i]]
        print("\t".join(row))


def normalize(file, output, method="minmax"):
    data = _load_data(file)
    rows_n = data.shape[0]
    cols_n = data.shape[1]

    for c in range(cols_n):
        col_vals = [data[r, c] for r in range(rows_n)]
        vec = rm.Vector(col_vals)
        mn = vec.min()
        mx = vec.max()
        mu = vec.mean()
        sigma = vec.std_dev()

        for r in range(rows_n):
            val = data[r, c]
            if method == "minmax":
                data[r, c] = (val - mn) / (mx - mn) if mx - mn > 1e-15 else 0.0
            else:
                data[r, c] = (val - mu) / sigma if sigma > 1e-15 else 0.0

    with open(output, "w", newline="") as f:
        w = csv_mod.writer(f)
        for r in range(rows_n):
            w.writerow([data[r, c] for c in range(cols_n)])
    print(f"Normalized ({method}) written to {output}")


def zscore(file, output):
    out = output or file.replace(".csv", "_zscore.csv")
    normalize(file, out, "zscore")


def standardize(file, output):
    out = output or file.replace(".csv", "_standardized.csv")
    normalize(file, out, "zscore")
