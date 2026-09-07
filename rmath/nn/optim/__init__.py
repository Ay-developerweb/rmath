"""rmath.nn.optim — Optimizers for Tensor parameters.

Provides SGD and Adam optimizers, re-exported from rmath.array for
PyTorch-style access: rmath.nn.optim.Adam(params, lr=1e-3).
"""
from rmath.array import SGD, Adam

__all__ = ["SGD", "Adam"]
