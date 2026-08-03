import csv as csv_mod
import pickle
import sys

import rmath as rm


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
                    continue
            if vals:
                rows.append(vals)
    if not rows:
        sys.exit(f"Error: no data in {filepath}")
    return rm.Array(rows)


def train_linear(train_file, output, target):
    data = _load_data(train_file)
    rows_n = data.shape[0]
    cols_n = data.shape[1]

    if target is not None:
        try:
            tgt_idx = int(target)
        except ValueError:
            sys.exit("Target must be a column index (0-based)")
    else:
        tgt_idx = cols_n - 1

    x_vals = [data[r, 0] for r in range(rows_n)]
    y_vals = [data[r, tgt_idx] for r in range(rows_n)]
    x_vec = rm.Vector(x_vals)
    y_vec = rm.Vector(y_vals)

    model = rm.stats.linear_regression(x_vec, y_vec)

    with open(output, "wb") as f:
        pickle.dump(model, f)
    print(f"Model trained and saved to {output}")
    print(f"  Slope:     {model['slope']:.6f}")
    print(f"  Intercept: {model['intercept']:.6f}")
    print(f"  R^2:       {model['r_squared']:.6f}")


def predict(model_file, test_file, output):
    with open(model_file, "rb") as f:
        model = pickle.load(f)
    data = _load_data(test_file)
    rows_n = data.shape[0]

    predictions = []
    for r in range(rows_n):
        x_val = data[r, 0]
        y_pred = model["slope"] * x_val + model["intercept"]
        predictions.append(y_pred)

    if output:
        with open(output, "w", newline="") as f:
            w = csv_mod.writer(f)
            for p in predictions:
                w.writerow([p])
        print(f"Predictions written to {output}")
    else:
        for i, p in enumerate(predictions[:20]):
            print(f"  {i}: {p:.6f}")
        if len(predictions) > 20:
            print(f"  ... ({len(predictions) - 20} more)")


def normalize(file, output):
    data = _load_data(file)
    rows_n = data.shape[0]
    cols_n = data.shape[1]

    for c in range(cols_n):
        col_vals = [data[r, c] for r in range(rows_n)]
        mn = min(col_vals)
        mx = max(col_vals)
        if mx - mn > 1e-15:
            for r in range(rows_n):
                data[r, c] = (data[r, c] - mn) / (mx - mn)
        else:
            for r in range(rows_n):
                data[r, c] = 0.0

    out_path = output or file.replace(".csv", "_mlnorm.csv")
    with open(out_path, "w", newline="") as f:
        w = csv_mod.writer(f)
        for r in range(rows_n):
            w.writerow([data[r, c] for c in range(cols_n)])
    print(f"ML-normalized data written to {out_path}")
