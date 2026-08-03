import csv as csv_mod
import json
import sys

import rmath as rm
import rmath.linalg as rl


def _load_matrix(filepath):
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
        sys.exit(f"Error: no numeric data in {filepath}")
    return rm.Array(rows)


def _print_matrix(arr):
    rows_n = arr.shape[0]
    cols_n = arr.shape[1]
    for r in range(rows_n):
        row = [f"{arr[r, c]:.6f}" for c in range(cols_n)]
        print("\t".join(row))


def inverse(file, as_json):
    a = _load_matrix(file)
    n, m = a.shape
    if n != m:
        sys.exit("Error: matrix must be square for inverse")
    inv = rl.inv(a)

    if as_json:
        print(json.dumps(inv.tolist(), indent=2))
        return
    _print_matrix(inv)


def eig(file, as_json):
    a = _load_matrix(file)
    n, m = a.shape
    if n != m:
        sys.exit("Error: matrix must be square for eigendecomposition")
    eigvals, eigvecs = rl.eigh(a)

    if as_json:
        print(json.dumps({
            "eigenvalues": list(eigvals),
            "eigenvectors": eigvecs.tolist()
        }, indent=2))
        return

    print("Eigenvalues:")
    for i in range(n):
        print(f"  {i}: {eigvals[i]:.6f}")
    print("\nEigenvectors:")
    _print_matrix(eigvecs)


def solve(file_a, file_b, as_json):
    a = _load_matrix(file_a)
    b = _load_matrix(file_b)
    n = a.shape[0]
    b_vec = rm.Vector([b[i, 0] for i in range(n)])
    x = rl.solve(a, b_vec)

    if as_json:
        print(json.dumps({"solution": list(x)}, indent=2))
        return

    print("Solution x:")
    for i in range(n):
        print(f"  x[{i}] = {x[i]:.6f}")


def multiply(file_a, file_b, as_json):
    a = _load_matrix(file_a)
    b = _load_matrix(file_b)
    c = a.matmul(b)

    if as_json:
        print(json.dumps(c.tolist(), indent=2))
        return
    _print_matrix(c)
