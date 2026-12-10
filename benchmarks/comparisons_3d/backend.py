"""3D benchmark backends: NumPy, PyTorch, rmath.Array, rmath.Tensor"""
from __future__ import annotations
import time
import abc
from typing import Any, List
import numpy as np

WARMUP = 3
REPEATS = 5


class Backend3D(abc.ABC):
    name: str = "base"

    @abc.abstractmethod
    def zeros(self, b, r, c) -> Any: ...

    @abc.abstractmethod
    def ones(self, b, r, c) -> Any: ...

    @abc.abstractmethod
    def rand(self, b, r, c) -> Any: ...

    @abc.abstractmethod
    def matmul(self, a: Any, b: Any) -> Any: ...

    @abc.abstractmethod
    def transpose(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def reshape(self, a: Any, dims: list) -> Any: ...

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
    def sum_axis2(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def mean_axis0(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def mean_axis1(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def mean_axis2(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def max_axis0(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def max_axis1(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def max_axis2(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def min_axis0(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def min_axis1(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def min_axis2(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def argmax_axis0(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def argmax_axis1(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def argmax_axis2(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def argmin_axis0(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def argmin_axis1(self, a: Any) -> Any: ...

    @abc.abstractmethod
    def argmin_axis2(self, a: Any) -> Any: ...


class NumPyBackend3D(Backend3D):
    name = "NumPy"

    def zeros(self, b, r, c): return np.zeros((b, r, c), dtype=np.float64)
    def ones(self, b, r, c): return np.ones((b, r, c), dtype=np.float64)
    def rand(self, b, r, c): return np.random.randn(b, r, c).astype(np.float64)
    def matmul(self, a, b): return np.matmul(a, b)
    def transpose(self, a): return np.transpose(a, (0, 2, 1))
    def reshape(self, a, dims): return a.reshape(dims)
    def flatten(self, a): return a.flatten()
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
    def sum_axis2(self, a): return np.sum(a, axis=2)
    def mean_axis0(self, a): return np.mean(a, axis=0)
    def mean_axis1(self, a): return np.mean(a, axis=1)
    def mean_axis2(self, a): return np.mean(a, axis=2)
    def max_axis0(self, a): return np.max(a, axis=0)
    def max_axis1(self, a): return np.max(a, axis=1)
    def max_axis2(self, a): return np.max(a, axis=2)
    def min_axis0(self, a): return np.min(a, axis=0)
    def min_axis1(self, a): return np.min(a, axis=1)
    def min_axis2(self, a): return np.min(a, axis=2)
    def argmax_axis0(self, a): return np.argmax(a, axis=0)
    def argmax_axis1(self, a): return np.argmax(a, axis=1)
    def argmax_axis2(self, a): return np.argmax(a, axis=2)
    def argmin_axis0(self, a): return np.argmin(a, axis=0)
    def argmin_axis1(self, a): return np.argmin(a, axis=1)
    def argmin_axis2(self, a): return np.argmin(a, axis=2)


class TorchBackend3D(Backend3D):
    name = "PyTorch"

    def __init__(self):
        import torch
        self.torch = torch

    def zeros(self, b, r, c): return self.torch.zeros((b, r, c), dtype=self.torch.float64)
    def ones(self, b, r, c): return self.torch.ones((b, r, c), dtype=self.torch.float64)
    def rand(self, b, r, c): return self.torch.randn((b, r, c), dtype=self.torch.float64)
    def matmul(self, a, b): return self.torch.matmul(a, b)
    def transpose(self, a): return a.permute(0, 2, 1)
    def reshape(self, a, dims): return a.reshape(dims)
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
    def std(self, a): return a.std()
    def var(self, a): return a.var()
    def sum_axis0(self, a): return a.sum(dim=0)
    def sum_axis1(self, a): return a.sum(dim=1)
    def sum_axis2(self, a): return a.sum(dim=2)
    def mean_axis0(self, a): return a.mean(dim=0)
    def mean_axis1(self, a): return a.mean(dim=1)
    def mean_axis2(self, a): return a.mean(dim=2)
    def max_axis0(self, a): return a.max(dim=0).values
    def max_axis1(self, a): return a.max(dim=1).values
    def max_axis2(self, a): return a.max(dim=2).values
    def min_axis0(self, a): return a.min(dim=0).values
    def min_axis1(self, a): return a.min(dim=1).values
    def min_axis2(self, a): return a.min(dim=2).values
    def argmax_axis0(self, a): return a.argmax(dim=0)
    def argmax_axis1(self, a): return a.argmax(dim=1)
    def argmax_axis2(self, a): return a.argmax(dim=2)
    def argmin_axis0(self, a): return a.argmin(dim=0)
    def argmin_axis1(self, a): return a.argmin(dim=1)
    def argmin_axis2(self, a): return a.argmin(dim=2)


class RmathArrayBackend3D(Backend3D):
    name = "rmath.Array"

    def __init__(self):
        import rmath
        self.rmath = rmath

    def zeros(self, b, r, c): return self.rmath.Array.zeros(b, r, c)
    def ones(self, b, r, c): return self.rmath.Array.ones(b, r, c)
    def rand(self, b, r, c): return self.rmath.Array.rand(b, r, c)
    def matmul(self, a, b): return a.matmul(b)
    def transpose(self, a): return a.swapaxes(-1, -2)   # batch transpose; Array.t() reverses all axes (NumPy .T rule)
    def reshape(self, a, dims): return a.reshape(dims)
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
    def std(self, a): return a.std()
    def var(self, a): return a.variance()
    def sum_axis0(self, a): return a.sum(axis=0)
    def sum_axis1(self, a): return a.sum(axis=1)
    def sum_axis2(self, a): raise NotImplementedError("Array sum axis=2 not supported")
    def mean_axis0(self, a): return a.mean(axis=0)
    def mean_axis1(self, a): return a.mean(axis=1)
    def mean_axis2(self, a): raise NotImplementedError("Array mean axis=2 not supported")
    def max_axis0(self, a): return a.max(axis=0)
    def max_axis1(self, a): return a.max(axis=1)
    def max_axis2(self, a): raise NotImplementedError("Array max axis=2 not supported")
    def min_axis0(self, a): return a.min(axis=0)
    def min_axis1(self, a): return a.min(axis=1)
    def min_axis2(self, a): raise NotImplementedError("Array min axis=2 not supported")
    def argmax_axis0(self, a): return a.argmax(axis=0)
    def argmax_axis1(self, a): return a.argmax(axis=1)
    def argmax_axis2(self, a): raise NotImplementedError("Array argmax axis=2 not supported")
    def argmin_axis0(self, a): return a.argmin(axis=0)
    def argmin_axis1(self, a): return a.argmin(axis=1)
    def argmin_axis2(self, a): raise NotImplementedError("Array argmin axis=2 not supported")


class RmathTensorBackend3D(Backend3D):
    name = "rmath.Tensor"

    def __init__(self):
        import rmath
        self.rmath = rmath

    def zeros(self, b, r, c): return self.rmath.Tensor.zeros(b, r, c)
    def ones(self, b, r, c): return self.rmath.Tensor.ones(b, r, c)
    def rand(self, b, r, c): return self.rmath.Tensor.randn(b, r, c)
    def matmul(self, a, b): return a.matmul(b)
    def transpose(self, a): return a.t()
    def reshape(self, a, dims): return a.reshape(dims)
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
    def std(self, a): return a.std_dev()
    def var(self, a): return a.variance()
    def sum_axis0(self, a): raise NotImplementedError("Tensor axis reduction not supported")
    def sum_axis1(self, a): raise NotImplementedError("Tensor axis reduction not supported")
    def sum_axis2(self, a): raise NotImplementedError("Tensor axis reduction not supported")
    def mean_axis0(self, a): raise NotImplementedError("Tensor axis reduction not supported")
    def mean_axis1(self, a): raise NotImplementedError("Tensor axis reduction not supported")
    def mean_axis2(self, a): raise NotImplementedError("Tensor axis reduction not supported")
    def max_axis0(self, a): raise NotImplementedError("Tensor axis reduction not supported")
    def max_axis1(self, a): raise NotImplementedError("Tensor axis reduction not supported")
    def max_axis2(self, a): raise NotImplementedError("Tensor axis reduction not supported")
    def min_axis0(self, a): raise NotImplementedError("Tensor axis reduction not supported")
    def min_axis1(self, a): raise NotImplementedError("Tensor axis reduction not supported")
    def min_axis2(self, a): raise NotImplementedError("Tensor axis reduction not supported")
    def argmax_axis0(self, a): raise NotImplementedError("Tensor axis reduction not supported")
    def argmax_axis1(self, a): raise NotImplementedError("Tensor axis reduction not supported")
    def argmax_axis2(self, a): raise NotImplementedError("Tensor axis reduction not supported")
    def argmin_axis0(self, a): raise NotImplementedError("Tensor axis reduction not supported")
    def argmin_axis1(self, a): raise NotImplementedError("Tensor axis reduction not supported")
    def argmin_axis2(self, a): raise NotImplementedError("Tensor axis reduction not supported")


def get_all_backends_3d() -> List[Backend3D]:
    return [NumPyBackend3D(), TorchBackend3D(), RmathArrayBackend3D(), RmathTensorBackend3D()]
