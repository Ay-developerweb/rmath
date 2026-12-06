# Development Setup

## Prerequisites

- Rust stable toolchain: `rustup default stable`
- Python 3.13 (or 3.10-3.12)
- maturin: `pip install maturin`

## Quick Start

```bash
git clone https://github.com/Ay-developerweb/rmath.git
cd rmath
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install maturin pytest
maturin develop --release
pytest py_test test -x -q
```

## Build Commands

| Command | Description |
|---------|-------------|
| `cargo check` | Fast type-check (~90s cold) |
| `cargo clippy --all-targets` | Lint |
| `maturin develop --release` | Build + install into venv (~3-5min) |
| `pytest py_test test` | Run all tests (404 total) |
| `pytest py_test test --ignore=py_test/test_rmath_stats.py` | Skip slow stats tests |

## Iteration Workflow

1. Edit `src/*.rs`
2. `cargo check` (fast feedback)
3. `maturin develop --release` (rebuild)
4. `pytest py_test test -x -q` (verify)

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Stale `.pyd` after editing Rust | Run `maturin develop --release` |
| LNK2019 linker errors | `cargo clean --release` then rebuild |
| Tests don't see changes | The `.pyd` is the built artifact, not source |
| Import fails outside venv | Activate the venv first |
