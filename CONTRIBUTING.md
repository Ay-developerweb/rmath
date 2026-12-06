# Contributing to RMath

Thanks for your interest in contributing!

## Development Setup

1. Install Rust (stable)
2. Install Python 3.13+
3. Create a virtual environment: `python -m venv venv`
4. Activate: `.\venv\Scripts\Activate.ps1` (Windows) or `source venv/bin/activate` (Linux/Mac)
5. Install maturin: `pip install maturin`
6. Build: `maturin develop --release`
7. Install test deps: `pip install pytest numpy`

## Code Standards

### Rust
- Follow existing code style (no custom rustfmt config)
- Run `cargo fmt --check` before committing
- Run `cargo clippy --all-targets` and fix warnings
- Use Bound API only (no GIL-Refs)
- Return `PyResult` errors, never panic on user input

### Python
- Follow existing stub style in `rmath/**/*.pyi`
- Test with `pytest py_test test`

## Testing

```bash
# Rust unit tests
cargo test

# Python tests (requires maturin develop --release first)
pytest py_test test -x -q
```

Numerical tests should use tolerance comparisons, not exact equality:

```python
assert abs(actual - expected) < 1e-10
```

## Pull Request Requirements

- [ ] Code compiles (`cargo check`)
- [ ] Tests pass (`cargo test` + `pytest`)
- [ ] No new clippy warnings
- [ ] New public API has matching `.pyi` stub
- [ ] Numerical changes verified against reference implementation

## Commit Messages

Use clear, descriptive messages:

```
Add Vector.var() method

- Implements variance calculation with parallel reduction
- Mirrors Vector32 parity
- Closes #42
```
