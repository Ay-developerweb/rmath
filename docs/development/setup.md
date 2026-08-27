# Development Setup

## Prerequisites

- Python 3.10+
- Rust (stable)
- Git

## Quick Start

```bash
git clone https://github.com/Ay-developerweb/rmath.git
cd rmath

# Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/macOS
.\venv\Scripts\Activate.ps1     # Windows

# Install build tools
pip install maturin pytest numpy

# Build extension
maturin develop --release

# Run tests
pytest py_test test -q
```

## Project Structure

```
rmath/
├── src/                    # Rust source code
│   ├── lib.rs              # Module registration
│   ├── scalar/             # Scalar math
│   ├── vector/             # 1D parallel engine
│   ├── array/              # N-dimensional arrays
│   ├── stats/              # Statistics
│   ├── linalg/             # Linear algebra
│   ├── calculus/           # Autodiff, integration
│   ├── geometry/           # Computational geometry
│   ├── signal/             # FFT, convolution
│   ├── nn/                 # Neural network primitives
│   ├── special/            # Special functions
│   └── constants/          # Mathematical constants
├── rmath/                  # Python package (stubs + built .pyd)
├── py_test/                # Primary test suite (~421 tests)
├── test/                   # Legacy test suite
├── benchmarks/             # Performance benchmarks
├── docs/                   # Documentation
└── Cargo.toml              # Rust manifest
```

## Building

```bash
# Development build (fast, no optimizations)
maturin develop

# Release build (optimized, slow)
maturin develop --release

# Check without building
cargo check

# Lint
cargo clippy --all-targets
```

## Testing

```bash
# Run all tests
pytest py_test test -q

# Run specific module
pytest py_test/test_rmath_vector.py -q

# Run with output
pytest py_test/test_rmath_stats.py -s
```

## Code Style

- **Rust:** No custom rustfmt config. Follow existing patterns.
- **Python:** Follow existing stub style in `rmath/**/*.pyi`.
- **PyO3:** Use Bound API only (no GIL-Refs). Return `PyResult` errors.
