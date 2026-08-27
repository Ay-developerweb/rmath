# RMath v0.2 Production Repository Structure

---

## 🔴 Essential

### GitHub Infrastructure
- [ ] `.github/workflows/ci.yml` — fmt, clippy, cargo test, pytest, build
- [ ] `.github/PULL_REQUEST_TEMPLATE.md` — with numerical correctness section

### Source & Tests
- [ ] `src/` — Rust implementation (already exists)
- [ ] `tests/` — split into `tests/rust/` and `tests/python/`
- [ ] `benches/` — Rust criterion benchmarks
- [ ] `examples/` — runnable Python examples
- [ ] `docs/` — long-form documentation

### Config & Metadata
- [ ] `Cargo.toml` — add `rust-version`, `keywords`, `categories`
- [ ] `Cargo.lock` — keep committed for reproducible builds
- [ ] `pyproject.toml` — central Python packaging config
- [ ] `rust-toolchain.toml` — pin Rust version for reproducibility
- [ ] `.gitignore` — already exists, review coverage

### Community Health
- [ ] `LICENSE` — choose deliberate license (MIT/Apache-2.0)
- [ ] `CHANGELOG.md` — structured around releases
- [ ] `CONTRIBUTING.md` — dev setup, coding standards, PR requirements
- [ ] `CODE_OF_CONDUCT.md` — adopt Contributor Covenant
- [ ] `SECURITY.md` — vulnerability reporting for native code

---

## 🟡 Strongly Recommended

### GitHub Automation
- [ ] `.github/ISSUE_TEMPLATE/bug_report.yml` — with dtype/shape fields
- [ ] `.github/ISSUE_TEMPLATE/feature_request.yml`
- [ ] `.github/ISSUE_TEMPLATE/config.yml`
- [ ] `.github/workflows/release.yml` — tag → build → publish
- [ ] `.github/workflows/benchmarks.yml` — regression detection

### Python Package
- [ ] `python/rmath/` — or adjust current `rmath/` layout
- [ ] `py.typed` — PEP 561 marker for type checkers

### Documentation
- [ ] `docs/index.md` — landing page
- [ ] `docs/installation.md`
- [ ] `docs/quickstart.md`
- [ ] `docs/architecture.md` — why Rust/PyO3, memory model, error flow
- [ ] `docs/api/` — per-module API docs
- [ ] `docs/development/setup.md`
- [ ] `docs/development/testing.md`
- [ ] `docs/development/benchmarking.md`
- [ ] `docs/development/releasing.md`

---

## 🟢 Add When Warranted

- [ ] `.github/dependabot.yml` — dependency monitoring
- [ ] `GOVERNANCE.md` — when multiple maintainers
- [ ] `SUPPORT.md` — if README/issues don't cover support
- [ ] `.gitattributes` — line endings, binary files
- [ ] `.github/workflows/build.yml` — multi-platform wheel verification
- [ ] `rustfmt.toml` — if non-default formatting needed

---

## Architecture Note

Don't split into Cargo workspace yet. Keep single crate, but design with eventual split in mind:

```
rmath-py/
├── crates/
│   ├── rmath-core/    ← pure Rust numerical core
│   └── rmath-py/      ← PyO3 bindings
├── python/rmath/
├── tests/
├── benches/
├── Cargo.toml         ← workspace manifest
└── pyproject.toml
```

v0.2 goal: **establish architectural contracts**, not implement every feature.
