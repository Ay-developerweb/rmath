import csv as csv_mod

import rmath as rm


def normal(rows, cols, mean, std, output):
    data = rm.Array.randn(rows, cols)
    if abs(mean) > 1e-15 or abs(std - 1.0) > 1e-15:
        for c in range(cols):
            for r in range(rows):
                data[r, c] = data[r, c] * std + mean

    if output:
        with open(output, "w", newline="") as f:
            w = csv_mod.writer(f)
            for r in range(rows):
                w.writerow([data[r, c] for c in range(cols)])
        print(f"Normal data ({rows}x{cols}) written to {output}")
    else:
        for r in range(min(rows, 10)):
            row = [f"{data[r, c]:.6f}" for c in range(cols)]
            print("\t".join(row))
        if rows > 10:
            print(f"... ({rows - 10} more rows)")


def uniform(rows, cols, low, high, output):
    data = rm.Array.rand_uniform(rows, cols) if hasattr(rm.Array, 'rand_uniform') else rm.Array.randn(rows, cols)
    span = high - low
    for c in range(cols):
        for r in range(rows):
            data[r, c] = data[r, c] * span + low

    if output:
        with open(output, "w", newline="") as f:
            w = csv_mod.writer(f)
            for r in range(rows):
                w.writerow([data[r, c] for c in range(cols)])
        print(f"Uniform data ({rows}x{cols}) written to {output}")
    else:
        for r in range(min(rows, 10)):
            row = [f"{data[r, c]:.6f}" for c in range(cols)]
            print("\t".join(row))
        if rows > 10:
            print(f"... ({rows - 10} more rows)")
