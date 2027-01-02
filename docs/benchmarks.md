---
title: Running the benchmarks
---

# Running the benchmarks

Timings depend on the machine, the core count and the versions installed, so run the scripts on the hardware you care about. They are in [`benchmarks/`](https://github.com/Ay-developerweb/rmath/tree/main/benchmarks).

```bash
pip install rmath-py numpy scipy psutil colorama
```

| Suite | Command | Also needs |
|---|---|---|
| Heavy `Array` and `Vector` workloads | `python benchmarks/heavy/run_heavy.py` | |
| Element-wise and reductions by size | `python benchmarks/scaling/run_scaling.py` | |
| Matrix, N-D and Tensor, with peak memory | `python benchmarks/heavy/run_matrix.py` | JAX |
| 2D against NumPy and PyTorch | `python benchmarks/comparisons_2d/run_all.py` | PyTorch |
| 3D against NumPy and PyTorch | `python benchmarks/comparisons_3d/run_all.py` | PyTorch |

Anything within about 10% is usually noise. Check that a result is correct before counting it as faster.
