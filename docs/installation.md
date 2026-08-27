# Installation

## From PyPI (recommended)

```bash
pip install rmath-py
```

Pre-built wheels are available for:
- **Windows** — x86_64
- **Linux** — x86_64, aarch64, armv7
- **macOS** — x86_64, aarch64 (Apple Silicon)

No Rust toolchain required.

## From source

Requires Rust (stable) and Python 3.10+.

```bash
git clone https://github.com/Ay-developerweb/rmath.git
cd rmath
python -m venv venv
source venv/bin/activate  # or .\venv\Scripts\Activate.ps1 on Windows
pip install maturin
maturin develop --release
```

## Verify installation

```python
import rmath as rm
print(rm.__version__)
print(rm.Vector([1.0, 2.0, 3.0]).mean())  # 2.0
```

## Dependencies

**Runtime:** None. The Rust extension is self-contained.

**Optional (for interop):**
- NumPy — `from_numpy` / `to_numpy`
- PyTorch — `from_torch` / `to_torch`
- pandas — `from_dataframe` / `to_dataframe`

## Platform notes

- **Termux (ARM):** Use `pip install rmath-py --no-binary rmath-py` to compile from source if pre-built wheels fail.
- **Older CPUs:** The package uses runtime CPU detection (multiversion) for SIMD.
