import csv as csv_mod
import json
import sys

import rmath as rm


def _load_column(filepath, column_idx=0):
    data = []
    with open(filepath, newline="") as f:
        reader = csv_mod.reader(f)
        for row in reader:
            try:
                data.append(float(row[column_idx].strip()))
            except (ValueError, IndexError):
                continue
    if not data:
        sys.exit(f"Error: no numeric data in column {column_idx} of {filepath}")
    return rm.Vector(data)


def _load_columns(filepath):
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


def _load_all_data(filepath):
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
    cols = _load_columns(file)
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

    for col_name, d in results.items():
        print(f"-- {col_name} --")
        print(f"  Count:     {d['count']:.0f}")
        print(f"  Mean:      {d['mean']:.6f}")
        print(f"  Std Dev:   {d['std']:.6f}")
        print(f"  Variance:  {d['variance']:.6f}")
        print(f"  Min:       {d['min']:.6f}")
        print(f"  Max:       {d['max']:.6f}")
        print(f"  Median:    {d['median']:.6f}")
        print(f"  Skewness:  {d['skewness']:.6f}")
        print(f"  Kurtosis:  {d['kurtosis']:.6f}")
        print()


def ttest(file_a, file_b, as_json):
    a = _load_column(file_a, 0)
    b = _load_column(file_b, 0)
    t_stat, p_value = rm.stats.t_test_independent(a, b)

    if as_json:
        print(json.dumps({"t_statistic": t_stat, "p_value": p_value}, indent=2))
        return

    print(f"Independent t-test")
    print(f"  t-statistic: {t_stat:.6f}")
    print(f"  p-value:     {p_value:.6f}")
    alpha = 0.05
    if p_value < alpha:
        print(f"  Result:     Significant (p < {alpha}) - reject H0")
    else:
        print(f"  Result:     Not significant (p >= {alpha}) - fail to reject H0")


def corr(file, as_json):
    cols = _load_columns(file)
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
    rows_data = [[f"col_{k}"] + [f"{v:.4f}" for v in matrix[i]] for i, k in enumerate(names)]
    print("\t".join(header))
    for r in rows_data:
        print("\t".join(r))


def covariance(file, as_json):
    cols = _load_columns(file)
    names = sorted(cols.keys())
    data = rm.Array([list(cols[k]) for k in names]).t()
    cov = data.covariance()

    if as_json:
        print(json.dumps({"columns": [f"col_{k}" for k in names], "matrix": cov.tolist()}, indent=2))
        return

    n = len(names)
    header = [""] + [f"col_{k}" for k in names]
    print("\t".join(header))
    for i, k in enumerate(names):
        row = [f"col_{k}"] + [f"{cov[i, j]:.6f}" for j in range(n)]
        print("\t".join(row))


def normalize(file, output, method="minmax"):
    data = _load_all_data(file)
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

    suffix = "_normalized.csv" if method == "minmax" else "_zscore.csv"
    out_path = output or file.replace(".csv", suffix)
    with open(out_path, "w", newline="") as f:
        w = csv_mod.writer(f)
        for r in range(rows_n):
            w.writerow([data[r, c] for c in range(cols_n)])
    print(f"Written to {out_path}")


def histogram(file, bins, column):
    cols = _load_columns(file)
    if column is not None:
        try:
            idx = int(column)
        except ValueError:
            idx = None
            for k in cols:
                if f"col_{k}" == column:
                    idx = k
                    break
            if idx is None:
                sys.exit(f"Column '{column}' not found. Available: {[f'col_{k}' for k in cols]}")
    else:
        idx = 0

    vec = cols[idx]
    mn = vec.min()
    mx = vec.max()
    if mx - mn < 1e-15:
        print(f"All values are {mn:.6f}")
        return

    width = (mx - mn) / bins
    counts = [0] * bins
    for v in vec:
        b = int((v - mn) / width)
        if b >= bins:
            b = bins - 1
        counts[b] += 1

    max_count = max(counts) if counts else 1
    bar_width = 40

    print(f"Histogram ({bins} bins):")
    print(f"  Range: [{mn:.4f}, {mx:.4f}]")
    for i in range(bins):
        lo = mn + i * width
        hi = lo + width
        bar_len = int(counts[i] / max_count * bar_width)
        bar = "#" * bar_len
        print(f"  [{lo:8.4f} - {hi:8.4f}] {bar} {counts[i]}")
