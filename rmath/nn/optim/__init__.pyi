"""
rmath.nn.optim — Optimizers (SGD, Adam).

Provides PyTorch-style optimizer access:
    from rmath.nn.optim import Adam, SGD
    opt = Adam([W1, W2], lr=1e-3)
"""
from typing import List
from rmath.array import Tensor

class SGD:
    """Stochastic Gradient Descent with optional momentum.

    Args:
        params: List of Tensors to optimize.
        lr: Learning rate.
        momentum: Momentum factor (default 0.0).

    Example:
        >>> import rmath as rm
        >>> W = rm.Tensor(rm.Array.randn(2, 16), requires_grad=True)
        >>> opt = rm.nn.optim.SGD([W], lr=0.01)
        >>> # ... forward + loss.backward() ...
        >>> opt.step()
        >>> opt.zero_grad()
    """
    def __init__(self, params: List[Tensor], lr: float, momentum: float = 0.0) -> None:
        ...
    def step(self) -> None:
        """Apply one optimization step (update parameters in-place)."""
        ...
    def zero_grad(self) -> None:
        """Reset all parameter gradients to None."""
        ...

class Adam:
    """Adam optimizer (Adaptive Moment Estimation).

    Args:
        params: List of Tensors to optimize.
        lr: Learning rate (default 0.001).
        beta1: Exponential decay rate for 1st moment (default 0.9).
        beta2: Exponential decay rate for 2nd moment (default 0.999).
        eps: Term for numerical stability (default 1e-8).

    Example:
        >>> import rmath as rm
        >>> W = rm.Tensor(rm.Array.randn(2, 16), requires_grad=True)
        >>> opt = rm.nn.optim.Adam([W], lr=1e-3)
        >>> # ... forward + loss.backward() ...
        >>> opt.step()
        >>> opt.zero_grad()
    """
    def __init__(self, params: List[Tensor], lr: float = 0.001, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        ...
    def step(self) -> None:
        """Apply one optimization step (update parameters in-place)."""
        ...
    def zero_grad(self) -> None:
        """Reset all parameter gradients to None."""
        ...
