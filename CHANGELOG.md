# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-08-27

### Added
- Transcendental fast paths (exp, sin, cos) for Array
- matrixmultiply threading for matmul performance
- Rust toolchain pinning via rust-toolchain.toml
- CI/CD workflows (publish.yml)
- Community health files (CONTRIBUTING, CODE_OF_CONDUCT, SECURITY)
- PR template with numerical correctness section

### Changed
- `map_elements` now calls `apply_kernel` directly (2.4x faster for transcendental ops)
- `matmul_array` dimension mismatch raises ValueError instead of panic

### Fixed
- Mixed f32/f64 broadcast_op crash
- `median` panic on NaN input
- `iqr` total_cmp ordering

### Performance
- Elementwise ops: 1.02x vs NumPy (was 0.60x)
- Array.sin: 1.41x vs NumPy
- matmul 100x100: 2.12x vs NumPy

## [0.1.0] - 2026-08-01

### Added
- Initial release
- Vector, Array, Tensor types
- Linear algebra operations
- Statistics functions
- ML activations
- Autograd support
