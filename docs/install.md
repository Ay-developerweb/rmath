# Installation

## From PyPI

```bash
pip install rmath-py
```

A single `abi3` wheel covers Python 3.8 and newer on Linux, macOS, and Windows — one build, no per-version wheels needed.

## From Source

```bash
git clone https://github.com/Ay-developerweb/rmath.git
cd rmath
pip install maturin
maturin develop --release
```

Requires Rust toolchain (stable). First build takes 3-5 minutes.

## Verify

```python
import rmath as rm
print(rm.Array([1.0, 2.0, 3.0]).mean())  # 2.0
```

## Requirements

NumPy is optional. Without it the core types (`Array`, `Vector`, `Tensor`, and the rest) work; only the NumPy conversions (`from_numpy`, `to_numpy`, `to_numpy_zc`) need it.

- Python >= 3.8
- Rust stable toolchain (for building from source only)

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `maturin develop` hangs | Release builds take 3-5min on first build. Subsequent builds are faster. |
| Linker errors (LNK2019) | Run `cargo clean --release` then rebuild |
| Import fails outside venv | Activate the venv first: `.\venv\Scripts\Activate.ps1` |
