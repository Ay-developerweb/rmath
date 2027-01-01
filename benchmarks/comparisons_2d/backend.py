"""2D benchmark backends: NumPy, PyTorch, rmath.Array, rmath.Tensor"""
from __future__ import annotations
import time
import abc
from typing import Any, List, Optional
import numpy as np

WARMUP = 5
REPEATS = 10
TIMEOUT = 30.0


def _noop(self):
    raise NotImplementedError


def _bench(fn, *args, warmup=WARMUP, repeats=REPEATS, **kwargs):
    for _ in range(warmup):
        fn(*args, **kwargs)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(*args, **kwargs)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    times.sort()
    return times[len(times) // 2]


class Backend2D(abc.ABC):
    name: str = "base"

    def __init__(self):
        pass

    @abc.abstractmethod
    def from_list(self, data: List[List[float]]) -> Any: ...

    @abc.abstractmethod
    def zeros(self, rows: int, cols: int) -> Any: ...

    @abc.abstractmethod
    def ones(self, rows: int, cols: int) -> Any: ...

    @abc.abstractmethod
    def eye(self, n: int) -> Any: ...

    @abc.abstractmethod
    def rand(self, rows: int, cols: int) -> Any: ...

    @abc.abstractmethod
    def matmul(self, a: Any, b: Any) -> Any: ...

    @abc.abstractmethod
    def transpose(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def reshape(self, a: Any, rows: int, cols: int) -> Any: ...

    @abc.abstractmethod
    def flatten(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def sin(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def cos(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def exp(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def log(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def tanh(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def sqrt(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def abs(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def add(self, a: Any, b: Any) -> Any: ...

    @abc.abstractmethod
    def mul(self, a: Any, b: Any) -> Any: ...

    @abc.abstractmethod
    def sum(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def mean(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def max(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def min(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def std(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def var(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def sum_axis0(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def sum_axis1(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def mean_axis0(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def mean_axis1(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def max_axis0(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def max_axis1(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def min_axis0(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def min_axis1(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def argmax_axis0(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def argmax_axis1(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def argmin_axis0(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def argmin_axis1(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def trace(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def norm_frobenius(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def inv(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def det(self, a: Any) -> Any: ...
    def slogdet(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def svd(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def eigh(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def qr(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def solve(self, a: Any, b: Any) -> Any: ...

    @abc.abstractmethod
    def cholesky(self, a: Any) -> Any: ...


class NumPyBackend2D(Backend2D):
    name = "NumPy"

    def from_list(self, data): return np.array(data, dtype=np.float64)
    def zeros(self, r, c): return np.zeros((r, c), dtype=np.float64)
    def ones(self, r, c): return np.ones((r, c), dtype=np.float64)
    def eye(self, n): return np.eye(n, dtype=np.float64)
    def rand(self, r, c): return np.random.randn(r, c).astype(np.float64)
    def matmul(self, a, b): return a @ b
    def transpose(self, a): return a.T
    def reshape(self, a, r, c): return a.reshape(r, c)
    def flatten(self, a): return a.ravel()
    def sin(self, a): return np.sin(a)
    def cos(self, a): return np.cos(a)
    def exp(self, a): return np.exp(a)
    def log(self, a): return np.log(a)
    def tanh(self, a): return np.tanh(a)
    def sqrt(self, a): return np.sqrt(a)
    def abs(self, a): return np.abs(a)
    def add(self, a, b): return a + b
    def mul(self, a, b): return a * b
    def sum(self, a): return np.sum(a)
    def mean(self, a): return np.mean(a)
    def max(self, a): return np.max(a)
    def min(self, a): return np.min(a)
    def std(self, a): return np.std(a)
    def var(self, a): return np.var(a)
    def sum_axis0(self, a): return np.sum(a, axis=0)
    def sum_axis1(self, a): return np.sum(a, axis=1)
    def mean_axis0(self, a): return np.mean(a, axis=0)
    def mean_axis1(self, a): return np.mean(a, axis=1)
    def max_axis0(self, a): return np.max(a, axis=0)
    def max_axis1(self, a): return np.max(a, axis=1)
    def min_axis0(self, a): return np.min(a, axis=0)
    def min_axis1(self, a): return np.min(a, axis=1)
    def argmax_axis0(self, a): return np.argmax(a, axis=0)
    def argmax_axis1(self, a): return np.argmax(a, axis=1)
    def argmin_axis0(self, a): return np.argmin(a, axis=0)
    def argmin_axis1(self, a): return np.argmin(a, axis=1)
    def trace(self, a): return np.trace(a)
    def norm_frobenius(self, a): return np.linalg.norm(a, 'fro')
    def inv(self, a): return np.linalg.inv(a)
    def det(self, a): return np.linalg.det(a)
    def slogdet(self, a): return np.linalg.slogdet(a)
    def svd(self, a): return np.linalg.svd(a, full_matrices=False)
    def eigh(self, a): return np.linalg.eigh(a)
    def qr(self, a): return np.linalg.qr(a)
    def solve(self, a, b): return np.linalg.solve(a, b)
    def cholesky(self, a): return np.linalg.cholesky(a)


class TorchBackend2D(Backend2D):
    name = "PyTorch"

    def __init__(self):
        import torch
        import os
        self.torch = torch
        # Match CPU count for fair comparison (default is often half)
        torch.set_num_threads(os.cpu_count() or 4)

    def from_list(self, data): return self.torch.tensor(data, dtype=self.torch.float64)
    def zeros(self, r, c): return self.torch.zeros((r, c), dtype=self.torch.float64)
    def ones(self, r, c): return self.torch.ones((r, c), dtype=self.torch.float64)
    def eye(self, n): return self.torch.eye(n, dtype=self.torch.float64)
    def rand(self, r, c): return self.torch.randn((r, c), dtype=self.torch.float64)
    def matmul(self, a, b): return self.torch.matmul(a, b)
    def transpose(self, a): return a.t()
    def reshape(self, a, r, c): return a.reshape(r, c)
    def flatten(self, a): return a.flatten()
    def sin(self, a): return self.torch.sin(a)
    def cos(self, a): return self.torch.cos(a)
    def exp(self, a): return self.torch.exp(a)
    def log(self, a): return self.torch.log(a)
    def tanh(self, a): return self.torch.tanh(a)
    def sqrt(self, a): return self.torch.sqrt(a)
    def abs(self, a): return self.torch.abs(a)
    def add(self, a, b): return a + b
    def mul(self, a, b): return a * b
    def sum(self, a): return a.sum()
    def mean(self, a): return a.mean()
    def max(self, a): return a.max()
    def min(self, a): return a.min()
    def std(self, a): return a.std(correction=0)
    def var(self, a): return a.var(correction=0)
    def sum_axis0(self, a): return a.sum(dim=0)
    def sum_axis1(self, a): return a.sum(dim=1)
    def mean_axis0(self, a): return a.mean(dim=0)
    def mean_axis1(self, a): return a.mean(dim=1)
    def max_axis0(self, a): return a.max(dim=0).values
    def max_axis1(self, a): return a.max(dim=1).values
    def min_axis0(self, a): return a.min(dim=0).values
    def min_axis1(self, a): return a.min(dim=1).values
    def argmax_axis0(self, a): return a.argmax(dim=0)
    def argmax_axis1(self, a): return a.argmax(dim=1)
    def argmin_axis0(self, a): return a.argmin(dim=0)
    def argmin_axis1(self, a): return a.argmin(dim=1)
    def trace(self, a): return self.torch.trace(a)
    def norm_frobenius(self, a): return self.torch.linalg.norm(a)
    def inv(self, a): return self.torch.linalg.inv(a)
    def det(self, a): return self.torch.linalg.det(a)
    def slogdet(self, a): return self.torch.linalg.slogdet(a)
    def svd(self, a): return self.torch.linalg.svd(a, full_matrices=False)
    def eigh(self, a): return self.torch.linalg.eigh(a)
    def qr(self, a): return self.torch.linalg.qr(a)
    def solve(self, a, b): return self.torch.linalg.solve(a, b)
    def cholesky(self, a): return self.torch.linalg.cholesky(a)


class RmathArrayBackend2D(Backend2D):
    name = "rmath.Array"

    def __init__(self):
        import rmath
        self.rmath = rmath

    def from_list(self, data): return self.rmath.Array(data)
    def zeros(self, r, c): return self.rmath.Array.zeros(r, c)
    def ones(self, r, c): return self.rmath.Array.ones(r, c)
    def eye(self, n): return self.rmath.Array.eye(n)
    def rand(self, r, c): return self.rmath.Array.randn(r, c)
    def matmul(self, a, b): return a.matmul(b)
    def transpose(self, a): return a.t()
    def reshape(self, a, r, c): return a.reshape([r, c])
    def flatten(self, a): return a.flatten()
    def sin(self, a): return a.sin()
    def cos(self, a): return a.cos()
    def exp(self, a): return a.exp()
    def log(self, a): return a.log()
    def tanh(self, a): return a.tanh()
    def sqrt(self, a): return a.sqrt()
    def abs(self, a): return a.abs()
    def add(self, a, b): return a + b
    def mul(self, a, b): return a * b
    def sum(self, a): return a.sum()
    def mean(self, a): return a.mean()
    def max(self, a): return a.max()
    def min(self, a): return a.min()
    def std(self, a): return a.pop_std_dev()
    def var(self, a): return a.pop_variance()
    def sum_axis0(self, a): return a.sum(axis=0)
    def sum_axis1(self, a): return a.sum(axis=1)
    def mean_axis0(self, a): return a.mean(axis=0)
    def mean_axis1(self, a): return a.mean(axis=1)
    def max_axis0(self, a): return a.max(axis=0)
    def max_axis1(self, a): return a.max(axis=1)
    def min_axis0(self, a): return a.min(axis=0)
    def min_axis1(self, a): return a.min(axis=1)
    def argmax_axis0(self, a): return a.argmax(axis=0)
    def argmax_axis1(self, a): return a.argmax(axis=1)
    def argmin_axis0(self, a): return a.argmin(axis=0)
    def argmin_axis1(self, a): return a.argmin(axis=1)
    def trace(self, a): return a.trace()
    def norm_frobenius(self, a): return a.norm_frobenius()
    def inv(self, a): return a.inv()
    def det(self, a): return a.det()
    def slogdet(self, a): return a.slogdet()
    def svd(self, a): return a.svd()
    def eigh(self, a): return a.eigh()
    def qr(self, a): return a.qr()
    def solve(self, a, b): return a.solve(b)
    def cholesky(self, a): return a.cholesky()


class RmathTensorBackend2D(Backend2D):
    name = "rmath.Tensor"

    def __init__(self):
        import rmath
        self.rmath = rmath

    def from_list(self, data): return self.rmath.Tensor(data)
    def zeros(self, r, c): return self.rmath.Tensor.zeros(r, c)
    def ones(self, r, c): return self.rmath.Tensor.ones(r, c)
    def eye(self, n):
        data = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        return self.rmath.Tensor(data)
    def rand(self, r, c): return self.rmath.Tensor.randn(r, c)
    def matmul(self, a, b): return a.matmul(b)
    def transpose(self, a): return a.t()
    def reshape(self, a, r, c): return a.reshape([r, c])
    def flatten(self, a): return a.reshape([-1])
    def sin(self, a): return a.sin()
    def cos(self, a): return a.cos()
    def exp(self, a): return a.exp()
    def log(self, a): return a.log()
    def tanh(self, a): return a.tanh()
    def sqrt(self, a): return a.sqrt()
    def abs(self, a): return a.abs()
    def add(self, a, b): return a + b
    def mul(self, a, b): return a * b
    def sum(self, a): return a.sum()
    def mean(self, a): return a.mean()
    def max(self, a): return a.max()
    def min(self, a): return a.min()
    def std(self, a): return a.pop_std_dev()
    def var(self, a): return a.pop_variance()
    def sum_axis0(self, a): return a.sum(dim=0)
    def sum_axis1(self, a): return a.sum(dim=1)
    def mean_axis0(self, a): return a.mean(dim=0)
    def mean_axis1(self, a): return a.mean(dim=1)
    def max_axis0(self, a): return a.max(dim=0)
    def max_axis1(self, a): return a.max(dim=1)
    def min_axis0(self, a): return a.min(dim=0)
    def min_axis1(self, a): return a.min(dim=1)
    def argmax_axis0(self, a): return a.argmax(dim=0)
    def argmax_axis1(self, a): return a.argmax(dim=1)
    def argmin_axis0(self, a): return a.argmin(dim=0)
    def argmin_axis1(self, a): return a.argmin(dim=1)
    def trace(self, a): return a.trace()
    def norm_frobenius(self, a): return a.norm_frobenius()
    def inv(self, a): return a.inv()
    def det(self, a): return a.det()
    def slogdet(self, a): return a.slogdet()
    def svd(self, a): return a.svd()
    def eigh(self, a): return a.eigh()
    def qr(self, a): return a.qr()
    def solve(self, a, b): return a.solve(b.data)
    def cholesky(self, a): return a.cholesky()


def get_all_backends_2d() -> List[Backend2D]:
    backends = [NumPyBackend2D(), TorchBackend2D(), RmathArrayBackend2D(), RmathTensorBackend2D()]
    return backends
