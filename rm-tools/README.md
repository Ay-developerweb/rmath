# rmt — rmath CLI Toolkit

**rmt** is a unified command-line toolkit powered by [`rmath`](https://github.com/Ay-developerweb/rmath) — the high-performance Rust numerical accelerator for Python.

Think **GNU coreutils meets SciPy** — all from your terminal.

```bash
rmt stats describe data.csv
rmt matrix inverse A.csv
rmt fft transform signal.csv
rmt calc "sin(pi/4)"
```

No Python scripting required. Zero-copy access to rmath's parallelized Rust engine (Rayon + faer) through the terminal.

## Install

```bash
# From the rm-tools directory:
pip install .

# Or install with PATH setup:
.\install.ps1
```

The `rmt` command is immediately available in your terminal — no reload needed.

## Commands

### `rmt stats` — Statistical Analysis

| Command | Description |
|---------|-------------|
| `rmt stats describe <file>` | Descriptive statistics (count, mean, std, min, max, median, skewness, kurtosis) |
| `rmt stats ttest <a> <b>` | Independent two-sample t-test |
| `rmt stats corr <file>` | Pearson correlation matrix |
| `rmt stats covariance <file>` | Covariance matrix |
| `rmt stats normalize <file>` | Normalize columns (minmax or zscore) |
| `rmt stats histogram <file>` | ASCII histogram of a column |

```bash
rmt stats describe data.csv
# -- col_0 --
#   Count:     1000000
#   Mean:      4.28
#   Std Dev:   0.94
#   Min:       -3.40
#   Max:       10.19
```

### `rmt csv` — CSV Analytics

| Command | Description |
|---------|-------------|
| `rmt csv describe <file>` | Column summary statistics |
| `rmt csv corr <file>` | Pairwise column correlation |
| `rmt csv normalize <file> <output>` | Normalize to [0,1] or z-scores |
| `rmt csv zscore <file>` | Convert columns to z-scores |
| `rmt csv standardize <file>` | Zero mean, unit variance |

### `rmt matrix` — Linear Algebra

| Command | Description |
|---------|-------------|
| `rmt matrix inverse <file>` | Matrix inverse |
| `rmt matrix eig <file>` | Eigenvalues + eigenvectors |
| `rmt matrix solve <A> <b>` | Solve linear system Ax = b |
| `rmt matrix multiply <A> <B>` | Matrix multiplication |

### `rmt fft` — Signal Processing

| Command | Description |
|---------|-------------|
| `rmt fft transform <file>` | FFT of a signal |
| `rmt fft ifft <file>` | Inverse FFT |
| `rmt fft spectrum <file>` | Power spectrum |

### `rmt random` — Data Generation

| Command | Description |
|---------|-------------|
| `rmt random normal --rows 1000 --cols 128 --mean 0 --std 1` | Normal distribution |
| `rmt random uniform --rows 1000 --cols 128 --low 0 --high 1` | Uniform distribution |

### `rmt calc` — Scientific Calculator

```bash
rmt calc "sin(pi/4)"
rmt calc "gamma(5)"
rmt calc "sqrt(2) ** 2"
```

### `rmt bench` — CPU Benchmark

```bash
rmt bench matrix
#       Size    Matmul (ms)
#    100x100           2.94
#    500x500          30.04
#  1000x1000         250.05
```

### `rmt ml` — Machine Learning

| Command | Description |
|---------|-------------|
| `rmt ml train-linear <file>` | Train linear regression |
| `rmt ml predict <model> <test>` | Make predictions |
| `rmt ml normalize <file>` | Normalize features |

## Pipeline Friendly

All commands support `--json` output for piping into `jq` or other tools:

```bash
rmt stats describe data.csv --json | jq '.col_0.mean'
```

## Project Structure

```
rm-tools/
├── pyproject.toml          # Package config + entry point
├── install.ps1             # One-click installer
├── README.md
└── src/
    └── rmt/
        ├── __init__.py
        ├── __main__.py
        ├── cli.py           # Click CLI definition
        ├── stats.py         # Statistics commands
        ├── csv_tool.py      # CSV analytics commands
        ├── matrix.py        # Linear algebra commands
        ├── fft_tool.py      # Signal processing commands
        ├── random_gen.py    # Random data generation
        ├── calc.py          # Scientific calculator
        ├── bench.py         # CPU benchmark
        └── ml.py            # Machine learning commands
```

## Roadmap

- **Phase 1** (current): `stats`, `csv` — descriptive and inferential statistics, CSV processing
- **Phase 2**: `matrix`, `fft` — linear algebra, signal processing
- **Phase 3**: `ml` — linear regression, feature normalization
- **Future**: Streaming support for datasets larger than RAM, `--benchmark` mode, `--memory` reporting, eager/lazy modes
