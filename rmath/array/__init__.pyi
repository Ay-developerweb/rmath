"""
rmath.array — High-performance N-dimensional array engine and autograd system.

This module provides the core `Array` and `Tensor` classes for parallel numerical 
computing and deep learning. All element-wise operations and matrix math are 
backed by highly optimized Rust kernels (Rayon, faer, matrixmultiply).

Key Features:
    1. Parallel Core: Every element-wise operation (sin, exp, arithmetic) 
       automatically uses the Rayon thread pool for data > 8,192 elements.
    2. Tiered Storage:
       - Inline: Small arrays (<32 elements) use zero-allocation stack storage.
       - Heap: Shared memory via Arc-wrapped contiguous buffers.
       - Mmap: Memory-mapped files for processing datasets larger than RAM.
    3. Autograd Engine: The `Tensor` class provides a dynamic computational 
       graph with automatic differentiation for building neural networks.
    4. Interoperability: Zero-copy conversion to and from NumPy ndarrays.
"""

from typing import List, Sequence, Union, Tuple, Optional, Any, Iterator, Dict
from rmath.vector import Vector, Vector32, VectorBool, VectorInt

class Array:
    """High-performance N-dimensional array engine for numerical computing.
    
    `Array` supports SIMD-accelerated math kernels, automatic broadcasting,
    and zero-copy interop with NumPy, PyTorch, and JAX.
    """

    def __init__(self, data: Union[Sequence, Vector, Vector32, float, Any], dtype: Optional[str] = None) -> None:
        """Create an Array from a nested list, Vector, Vector32, or scalar.

        Args:
            data: Input data — a nested list, Vector, Vector32, scalar, or
                anything exposing a ``__array__`` protocol (NumPy ndarray).
            dtype: Optional target dtype (``'float32'`` or ``'float64'``).
                Defaults to ``'float64'``.

        Example:
            >>> Array([1, 2, 3])
            Array([1.0000, 2.0000, 3.0000])
            >>> Array([[1, 2], [3, 4]])
            Array([
                   [ 1.0000,  2.0000],
                   [ 3.0000,  4.0000]])
        """
        ...

    def astype(self, dtype: str) -> "Array":
        """Cast Array to a different dtype.

        Args:
            dtype: Target dtype — ``'float32'`` or ``'float64'``.

        Returns:
            A new Array with the requested dtype.

        Example:
            >>> Array([1.5, 2.7]).astype('float32')
            Array([1.5000, 2.7000], dtype=float32)
        """
        ...
    def to_f32(self) -> "Array":
        """Convert Array to 32-bit single precision.

        Returns:
            A new Array with ``float32`` dtype.

        Example:
            >>> Array([1.0, 2.0]).to_f32()
            Array([1.0000, 2.0000], dtype=float32)
        """
        ...
    def to_f64(self) -> "Array":
        """Convert Array to 64-bit double precision.

        Returns:
            A new Array with ``float64`` dtype.

        Example:
            >>> Array([1.0, 2.0]).to_f32().to_f64()
            Array([1.0000, 2.0000])
        """
        ...

    # --- Constructors (Static Methods) ---
    @staticmethod
    def zeros(*shape: int, dtype: Optional[str] = None) -> "Array":
        """Create an Array filled with zeros.

        Args:
            *shape: Dimension sizes (e.g. ``zeros(3)`` or ``zeros(2, 3)``).
            dtype: Optional target dtype.

        Returns:
            A zero-filled Array of the given shape.

        Example:
            >>> Array.zeros(3)
            Array([0.0000, 0.0000, 0.0000])
            >>> Array.zeros(2, 3)
            Array([
                   [ 0.0000,  0.0000,  0.0000],
                   [ 0.0000,  0.0000,  0.0000]])
        """
        ...
    @staticmethod
    def ones(*shape: int, dtype: Optional[str] = None) -> "Array":
        """Create an Array filled with ones.

        Args:
            *shape: Dimension sizes.
            dtype: Optional target dtype.

        Returns:
            A ones-filled Array of the given shape.

        Example:
            >>> Array.ones(2, 3)
            Array([
                   [ 1.0000,  1.0000,  1.0000],
                   [ 1.0000,  1.0000,  1.0000]])
        """
        ...
    @staticmethod
    def zeros_nd(shape: List[int]) -> "Array":
        """Create a zero-filled Array from a shape list.

        Args:
            shape: A list of dimension sizes.

        Returns:
            A zero-filled Array of the given shape.

        Example:
            >>> Array.zeros_nd([2, 3])
            Array([
                   [ 0.0000,  0.0000,  0.0000],
                   [ 0.0000,  0.0000,  0.0000]])
        """
        ...
    @staticmethod
    def ones_nd(shape: List[int]) -> "Array":
        """Create a ones-filled Array from a shape list.

        Args:
            shape: A list of dimension sizes.

        Returns:
            A ones-filled Array of the given shape.

        Example:
            >>> Array.ones_nd([3])
            Array([1.0000, 1.0000, 1.0000])
        """
        ...
    @staticmethod
    def eye(n: int) -> "Array":
        """Create an ``n x n`` identity matrix.

        Args:
            n: Number of rows and columns.

        Returns:
            An n-by-n identity matrix (1 on diagonal, 0 elsewhere).

        Example:
            >>> Array.eye(3)
            Array([
                   [ 1.0000,  0.0000,  0.0000],
                   [ 0.0000,  1.0000,  0.0000],
                   [ 0.0000,  0.0000,  1.0000]])
        """
        ...
    @staticmethod
    def randn(*shape: int, seed: Optional[int] = None) -> "Array":
        """Create an Array with standard normal random values (Z ~ N(0,1)).

        Args:
            *shape: Dimension sizes.

        Returns:
            An Array of the given shape with normally distributed values.

        Example:
            >>> Array.randn(2, 3).shape
            [2, 3]
        """
        ...
    @staticmethod
    def rand_uniform(*shape: int, seed: Optional[int] = None) -> "Array":
        """Create an Array with uniform random values in [0, 1).

        Args:
            *shape: Dimension sizes.

        Returns:
            An Array of the given shape with uniform values.

        Example:
            >>> Array.rand_uniform(2, 2).shape
            [2, 2]
        """
        ...
    @staticmethod
    def rand(*shape: int, seed: Optional[int] = None) -> "Array":
        """Create an Array with uniform random values in [0, 1) (alias for rand_uniform)."""
        ...
    @staticmethod
    def rand_seeded(shape: Sequence[int], seed: int) -> "Array":
        """Create a reproducible uniform random Array from a fixed seed."""
        ...
    @staticmethod
    def randn_seeded(shape: Sequence[int], seed: int) -> "Array":
        """Create a reproducible standard normal random Array from a fixed seed."""
        ...
    @staticmethod
    def uniform(low: float, high: float, *shape: int, seed: Optional[int] = None) -> "Array":
        """Create an Array with uniform random values in [low, high)."""
        ...
    @staticmethod
    def normal(loc: float, scale: float, *shape: int, seed: Optional[int] = None) -> "Array":
        """Create an Array with normal random values from N(loc, scale^2)."""
        ...
    @staticmethod
    def arange(start: float, stop: float, step: float) -> "Array":
        """Create a 1D Array from ``start`` to ``stop`` by ``step`` (exclusive).

        Args:
            start: Start value (inclusive).
            stop: End value (exclusive).
            step: Step size between elements.

        Returns:
            A 1D Array with evenly spaced values.

        Example:
            >>> Array.arange(0, 5, 1)
            Array([
                   [ 0.0000,  1.0000,  2.0000,  3.0000,  4.0000]])
        """
        ...
    @staticmethod
    def range(start: float, stop: float, step: float) -> "Array":
        """Alias for ``arange``.

        Args:
            start: Start value (inclusive).
            stop: End value (exclusive).
            step: Step size between elements.

        Returns:
            A 1D Array with evenly spaced values.
        """
        ...
    @staticmethod
    def linspace(start: float, stop: float, n: int) -> "Array":
        """Create a 1D Array with ``num`` evenly spaced values over [start, stop].

        Args:
            start: Start of interval (inclusive).
            stop: End of interval (inclusive).
            num: Number of points to generate.

        Returns:
            A 1D Array of length num.

        Example:
            >>> Array.linspace(0, 1, 5)
            Array([
                   [ 0.0000,  0.2500,  0.5000,  0.7500,  1.0000]])
        """
        ...
    @staticmethod
    def full(*args: Union[int, float]) -> "Array":
        """Create an Array filled with a constant. Last arg is the fill value.

        Args:
            *args: All args except the last are dimension sizes; the last
                argument is the fill value.

        Returns:
            An Array of the given shape filled with the constant.

        Example:
            >>> Array.full(2, 3, 7.0)
            Array([
                   [ 7.0000,  7.0000,  7.0000],
                   [ 7.0000,  7.0000,  7.0000]])
        """
        ...
    @staticmethod
    def from_list(data: Sequence[float], shape: Sequence[int]) -> "Array":
        """Create an Array from a flat list and a shape.

        Args:
            data: A flat sequence of values.
            shape: Desired shape (length of data must equal product of shape).

        Returns:
            An Array of the given shape populated with data.

        Example:
            >>> Array.from_list([1, 2, 3, 4, 5, 6], [2, 3])
            Array([
                   [ 1.0000,  2.0000,  3.0000],
                   [ 4.0000,  5.0000,  6.0000]])
        """
        ...
    @staticmethod
    def from_numpy(arr: Any) -> "Array":
        """Create an Array from a NumPy ndarray (copies data).

        Args:
            arr: A NumPy ndarray of any numeric dtype.

        Returns:
            A new Array with the array data (copied).

        Example:
            >>> import numpy as np
            >>> Array.from_numpy(np.array([1.0, 2.0, 3.0]))
            Array([1.0000, 2.0000, 3.0000])
        """
        ...
    @staticmethod
    def from_torch(tensor: Any) -> "Array":
        """Create an Array from a PyTorch tensor.

        Args:
            tensor: A PyTorch tensor.

        Returns:
            A new Array with the tensor data (copied).
        """
        ...
    @staticmethod
    def from_jax(arr: Any) -> "Array":
        """Create an Array from a JAX array.

        Args:
            arr: A JAX array.

        Returns:
            A new Array with the JAX data (copied).
        """
        ...
    @staticmethod
    def from_dataframe(df: Any) -> "Array":
        """Create an Array from a pandas DataFrame.

        Args:
            df: A pandas DataFrame with numeric columns.

        Returns:
            A 2D Array with rows = records and columns = features.
        """
        ...

    # --- Persistence ---
    def save(self, path: str) -> None:
        """Save the Array to a binary file.

        Args:
            path: File path to write to.

        Example:
            >>> a = Array([1, 2, 3])
            >>> a.save('data.bin')
        """
        ...
    @staticmethod
    def load(path: str) -> "Array":
        """Load an Array from a binary file.

        Args:
            path: File path to read from.

        Returns:
            The loaded Array.

        Example:
            >>> a = Array.load('data.bin')
        """
        ...
    def save_bin(self, path: str) -> None:
        """Save raw binary data (no header).

        Args:
            path: File path to write to.
        """
        ...
    def save_csv(self, path: str, header: Optional[List[str]] = None) -> None:
        """Save as CSV with optional column headers.

        Args:
            path: File path to write to.
            header: Optional list of column names written as the first row.
        """
        ...
    @staticmethod
    def load_csv(path: str) -> "Array":
        """Load from a CSV file.

        Args:
            path: Path to a CSV file with numeric data.

        Returns:
            A 2D Array with rows = records and columns = fields.
        """
        ...
    @staticmethod
    def load_csv_with_header(path: str) -> Tuple["Array", List[str]]:
        """Load CSV returning ``(Array, column_names)``.

        Args:
            path: Path to a CSV file.

        Returns:
            A tuple of (Array, list of column header strings).
        """
        ...
    def save_safetensors(self, path: str, key: str) -> None:
        """Save in SafeTensors format.

        Args:
            path: File path to write to.
            key: Tensor key name inside the SafeTensors archive.
        """
        ...
    @staticmethod
    def load_safetensors(path: str, key: str) -> "Array":
        """Load from SafeTensors format.

        Args:
            path: Path to a SafeTensors file.
            key: Tensor key name to load.

        Returns:
            The loaded Array.
        """
        ...

    # --- Properties ---
    @property
    def shape(self) -> Tuple[int, ...]:
        """Shape of the array as a tuple.

        Example:
            >>> Array([[1, 2], [3, 4]]).shape
            [2, 2]
        """
        ...
    @property
    def ndim(self) -> int:
        """Number of dimensions.

        Example:
            >>> Array([1, 2, 3]).ndim
            1
            >>> Array([[1, 2], [3, 4]]).ndim
            2
        """
        ...
    @property
    def size(self) -> int:
        """Total number of elements.

        Example:
            >>> Array([[1, 2], [3, 4]]).size
            4
        """
        ...
    @property
    def dtype(self) -> str:
        """Data type string (e.g. ``'float64'`` or ``'float32'``).

        Example:
            >>> Array([1, 2]).dtype
            'float64'
        """
        ...
    def nrows(self) -> int:
        """Number of rows.

        Returns:
            The size of the first dimension.

        Example:
            >>> Array([[1, 2], [3, 4]]).nrows()
            2
        """
        ...
    def ncols(self) -> int:
        """Number of columns.

        Returns:
            The size of the second dimension.

        Example:
            >>> Array([[1, 2], [3, 4]]).ncols()
            2
        """
        ...

    # --- Protocols ---
    def __repr__(self) -> str:
        """Formal string representation.

        Example:
            >>> repr(Array([1, 2]))
            'Array([1.0000, 2.0000])'
        """
        ...
    def __len__(self) -> int:
        """Number of elements in the first dimension.

        Example:
            >>> len(Array([[1, 2], [3, 4]]))
            2
        """
        ...
    def __getitem__(self, key: Any) -> Any:
        """Element access by index, slice, or list of indices.

        Args:
            key: An int index, slice, or list of indices.

        Returns:
            A float for single index, an Array for slice/index list.

        Example:
            >>> Array([10, 20, 30])[1]
            20.0
            >>> Array([10, 20, 30])[0:2]
            Array([10.0000, 20.0000])
        """
        ...
    def __setitem__(self, key: Any, value: float) -> None:
        """Set element at index.

        Args:
            key: The position to modify.
            value: The new value.

        Example:
            >>> a = Array([1, 2, 3])
            >>> a[1] = 99.0
            >>> a
            Array([1.0000, 99.0000, 3.0000])
        """
        ...
    def __array__(self, dtype: Any = None, copy: Any = None) -> Any:
        """NumPy array interface (__array__ protocol).

        Args:
            dtype: Optional target dtype for the returned ndarray.
            copy: Optional bool; if True always copy, if False never copy.

        Returns:
            A NumPy ndarray with the Array data.
        """
        ...
    def __dlpack__(self, _stream: Any = None) -> Any:
        """DLPack protocol for zero-copy exchange with other frameworks."""
        ...
    def __dlpack_device__(self) -> Tuple[int, int]:
        """DLPack device type and ID."""
        ...

    # --- Arithmetic Operators ---
    def __add__(self, value: Any) -> "Array":
        """Element-wise addition.

        Args:
            other: A scalar, Array, or compatible object to add.

        Returns:
            A new Array with element-wise sum.

        Example:
            >>> Array([1, 2]) + Array([10, 20])
            Array([11.0000, 22.0000])
            >>> Array([1, 2]) + 5.0
            Array([6.0000, 7.0000])
        """
        ...
    def __radd__(self, value: Any) -> "Array":
        """Reflected element-wise addition (scalar + array).

        Example:
            >>> 5.0 + Array([1, 2])
            Array([6.0000, 7.0000])
        """
        ...
    def __iadd__(self, value: Any) -> None:
        """In-place element-wise addition."""
        ...
    def __sub__(self, value: Any) -> "Array":
        """Element-wise subtraction.

        Example:
            >>> Array([1, 2]) - Array([10, 20])
            Array([-9.0000, -18.0000])
        """
        ...
    def __rsub__(self, value: Any) -> "Array":
        """Reflected element-wise subtraction (scalar - array).

        Example:
            >>> 10.0 - Array([1, 2])
            Array([9.0000, 8.0000])
        """
        ...
    def __isub__(self, value: Any) -> None:
        """In-place element-wise subtraction."""
        ...
    def __mul__(self, value: Any) -> "Array":
        """Element-wise multiplication.

        Example:
            >>> Array([2, 3]) * Array([4, 5])
            Array([8.0000, 15.0000])
            >>> Array([2, 3]) * 10.0
            Array([20.0000, 30.0000])
        """
        ...
    def __rmul__(self, value: Any) -> "Array":
        """Reflected element-wise multiplication (scalar * array).

        Example:
            >>> 10.0 * Array([2, 3])
            Array([20.0000, 30.0000])
        """
        ...
    def __imul__(self, value: Any) -> None:
        """In-place element-wise multiplication."""
        ...
    def __truediv__(self, value: Any) -> "Array":
        """Element-wise division.

        Example:
            >>> Array([10, 20]) / Array([2, 4])
            Array([5.0000, 5.0000])
            >>> Array([10, 20]) / 5.0
            Array([2.0000, 4.0000])
        """
        ...
    def __mod__(self, value: Any) -> "Array": ...
    def __rmod__(self, value: Any) -> "Array": ...
    def __floordiv__(self, value: Any) -> "Array": ...
    def __rfloordiv__(self, value: Any) -> "Array": ...
    def __rtruediv__(self, value: Any) -> "Array":
        """Reflected element-wise division (scalar / array).

        Example:
            >>> 30.0 / Array([2, 3, 5])
            Array([15.0000, 10.0000, 6.0000])
        """
        ...
    def __itruediv__(self, value: Any) -> None:
        """In-place element-wise division."""
        ...
    def __pow__(self, value: Any, mod: Optional[int] = None) -> "Array":
        """Element-wise exponentiation.

        Example:
            >>> Array([2, 3]) ** 2.0
            Array([4.0000, 9.0000])
        """
        ...
    def __neg__(self) -> "Array":
        """Element-wise negation.

        Example:
            >>> -Array([1, -2, 3])
            Array([-1.0000, 2.0000, -3.0000])
        """
        ...
    def __abs__(self) -> "Array":
        """Element-wise absolute value.

        Example:
            >>> abs(Array([-3, 4]))
            Array([3.0000, 4.0000])
        """
        ...
    def __matmul__(self, value: Any) -> Any:
        """Matrix multiplication (``self @ other``).

        Supports 2D @ 2D (matrix multiply) and 2D @ 1D (matrix-vector).

        Example:
            >>> Array([[1, 2], [3, 4]]) @ Array([[5, 6], [7, 8]])
            Array([
                   [19.0000, 22.0000],
                   [43.0000, 50.0000]])
        """
        ...

    # --- Named Arithmetic ---
    def add(self, rhs: Any) -> "Array":
        """Element-wise addition.

        Args:
            other: A scalar, Array, or compatible object.

        Returns:
            A new Array with element-wise sum.

        Example:
            >>> Array([1, 2]).add(Array([10, 20]))
            Array([11.0000, 22.0000])
        """
        ...
    def sub(self, rhs: Any) -> "Array":
        """Element-wise subtraction.

        Example:
            >>> Array([10, 20]).sub(Array([1, 2]))
            Array([9.0000, 18.0000])
        """
        ...
    def mul(self, rhs: Any) -> "Array":
        """Element-wise multiplication.

        Example:
            >>> Array([2, 3]).mul(Array([4, 5]))
            Array([8.0000, 15.0000])
        """
        ...
    def div(self, rhs: Any) -> "Array":
        """Element-wise division.

        Example:
            >>> Array([10, 20]).div(Array([2, 4]))
            Array([5.0000, 5.0000])
        """
        ...
    def pow(self, rhs: Any) -> "Array":
        """Element-wise exponentiation.

        Example:
            >>> Array([2, 3]).pow(2.0)
            Array([4.0000, 9.0000])
        """
        ...
    def add_array(self, other: "Array") -> "Array":
        """Element-wise addition with another Array.

        Args:
            other: Another Array of the same shape (or broadcastable).

        Returns:
            A new Array with element-wise sum.

        Example:
            >>> Array([1, 2]).add_array(Array([10, 20]))
            Array([11.0000, 22.0000])
        """
        ...
    def sub_array(self, other: "Array") -> "Array":
        """Element-wise subtraction with another Array.

        Example:
            >>> Array([10, 20]).sub_array(Array([1, 2]))
            Array([9.0000, 18.0000])
        """
        ...
    def mul_array_elementwise(self, other: "Array") -> "Array":
        """Hadamard (element-wise) product with another Array.

        Example:
            >>> Array([2, 3]).mul_array_elementwise(Array([4, 5]))
            Array([8.0000, 15.0000])
        """
        ...
    def div_array_elementwise(self, other: "Array") -> "Array":
        """Element-wise division by another Array.

        Example:
            >>> Array([10, 20]).div_array_elementwise(Array([2, 4]))
            Array([5.0000, 5.0000])
        """
        ...
    def matmul(self, rhs: Any) -> Any:
        """Matrix multiplication.

        Supports 2D @ 2D (matrix multiply) and 2D @ 1D (matrix-vector).

        Example:
            >>> Array([[1, 2], [3, 4]]).matmul(Array([[5, 6], [7, 8]]))
            Array([
                   [19.0000, 22.0000],
                   [43.0000, 50.0000]])
        """
        ...
    def matmul_trans(self, v: Any) -> Vector:
        """Multiply this matrix by a Vector (treated as column vector).

        Args:
            other: A Vector of length matching the number of columns.

        Returns:
            A Vector result of the matrix-vector product.
        """
        ...

    # --- Comparison ---
    def gt(self, val: Any) -> "ArrayBool":
        """Element-wise greater-than check.

        Args:
            val: Scalar threshold.

        Returns:
            A list of booleans: True where element > val.

        Example:
            >>> Array([1, 5, 3]).gt(3)
            [False, True, False]
        """
        ...
    def lt(self, val: Any) -> "ArrayBool":
        """Element-wise less-than check.

        Example:
            >>> Array([1, 5, 3]).lt(3)
            [True, False, False]
        """
        ...
    def ge(self, val: Any) -> "ArrayBool":
        """Element-wise greater-or-equal check.

        Example:
            >>> Array([1, 5, 3]).ge(3)
            [False, True, True]
        """
        ...
    def le(self, val: Any) -> "ArrayBool":
        """Element-wise less-or-equal check.

        Example:
            >>> Array([1, 5, 3]).le(3)
            [True, False, True]
        """
        ...
    def eq_scalar(self, val: Any) -> "ArrayBool":
        """Element-wise equality check against a scalar.

        Example:
            >>> Array([1, 2, 3]).eq_scalar(2)
            [False, True, False]
        """
        ...
    def ne_scalar(self, val: Any) -> "ArrayBool":
        """Element-wise inequality check against a scalar.

        Example:
            >>> Array([1, 2, 3]).ne_scalar(2)
            [True, False, True]
        """
        ...
    def isnan(self) -> "ArrayBool":
        """Element-wise NaN check.

        Returns:
            A list of booleans: True where the element is NaN.

        Example:
            >>> Array([1, float('nan'), 3]).isnan()
            [False, True, False]
        """
        ...
    def isfinite(self) -> "ArrayBool":
        """Element-wise finiteness check (not NaN or inf).

        Example:
            >>> Array([1, float('inf'), 3]).isfinite()
            [True, False, True]
        """
        ...
    def isinf(self) -> "ArrayBool":
        """Element-wise infinity check.

        Example:
            >>> Array([1, float('inf'), 3]).isinf()
            [False, True, False]
        """
        ...
    def where_scalar(self, mask: List[bool], other: float) -> "Array":
        """Select from ``self`` where mask is True, ``other`` where False.

        Args:
            mask: A list of booleans (same length as flattened array).
            other: The scalar value to use where mask is False.

        Returns:
            A new Array with elements selected by the mask.

        Example:
            >>> Array([1, 2, 3, 4]).where_scalar([True, False, True, False], 99.0)
            Array([1.0000, 99.0000, 3.0000, 99.0000])
        """
        ...

    # --- Shape & Layout ---
    def reshape(self, new_shape_raw: Any) -> "Array":
        """Reshape without copying data (total size must match).

        Args:
            shape: Desired shape as a list of ints.

        Returns:
            A new Array view with the requested shape.

        Raises:
            ValueError: If total number of elements doesn't match.

        Example:
            >>> Array([[1, 2, 3], [4, 5, 6]]).reshape([3, 2])
            Array([
                   [ 1.0000,  2.0000],
                   [ 3.0000,  4.0000],
                   [ 5.0000,  6.0000]])
        """
        ...
    def flatten(self) -> "Array":
        """Flatten to a 1D Array (row-major order).

        Zero-copy view when the array is contiguous (shares storage with the
        original); copies when non-contiguous. Mutations do not propagate
        between the view and the original (copy-on-write).

        Returns:
            A 1D Array containing all elements.

        Example:
            >>> Array([[1, 2, 3], [4, 5, 6]]).flatten()
            Array([ 1.0000,  2.0000,  3.0000,  4.0000,  5.0000,  6.0000])
        """
        ...
    def item(self) -> float:
        """The only element as a float; raises unless there is exactly one."""
        ...
    def squeeze(self) -> "Array":
        """Remove dimensions of size 1.

        Returns:
            A new Array with all size-1 dimensions removed.

        Example:
            >>> Array([[1, 2, 3]]).squeeze()
            Array([1.0000, 2.0000, 3.0000])
        """
        ...
    def expand_dims(self, axis: int) -> "Array":
        """Insert a new dimension of size 1 at ``axis``.

        Args:
            axis: Position at which to insert the new axis.

        Returns:
            A new Array with an extra dimension.

        Example:
            >>> Array([1, 2, 3]).expand_dims(0)
            Array([
                   [ 1.0000,  2.0000,  3.0000]])
            >>> Array([1, 2, 3]).expand_dims(1)
            Array([
                   [ 1.0000],
                   [ 2.0000],
                   [ 3.0000]])
        """
        ...
    def transpose(self) -> "Array":
        """Reverse all axes (NumPy rule); a zero-copy view.

        For a batch of matrices use ``swapaxes(-1, -2)`` or ``.mT``.

        Returns:
            An Array view with the axes reversed.

        Example:
            >>> Array([[1, 2, 3], [4, 5, 6]]).transpose()
            Array([
                   [ 1.0000,  4.0000],
                   [ 2.0000,  5.0000],
                   [ 3.0000,  6.0000]])
        """
        ...
    def t(self) -> "Array":
        """Alias for ``transpose()`` (reverses all axes).

        Returns:
            A transposed Array view.

        Example:
            >>> Array([[1, 2], [3, 4]]).t()
            Array([
                   [ 1.0000,  3.0000],
                   [ 2.0000,  4.0000]])
        """
        ...
    def swapaxes(self, axis1: int, axis2: int) -> "Array":
        """Swap two axes (negative indices allowed); a zero-copy view."""
        ...
    @property
    def T(self) -> "Array":
        """Same as ``transpose()``: reverses all axes."""
        ...
    @property
    def mT(self) -> "Array":
        """Swap the last two axes (batched matrix transpose); a zero-copy view."""
        ...
    def slice_rows(self, start: int, end: int) -> "Array":
        """Return rows ``[start, end)``.

        Args:
            start: First row index (inclusive).
            end: Last row index (exclusive).

        Returns:
            A new Array containing the selected rows.

        Example:
            >>> Array([[1, 2], [3, 4], [5, 6]]).slice_rows(0, 2)
            Array([
                   [ 1.0000,  2.0000],
                   [ 3.0000,  4.0000]])
        """
        ...
    def get_row(self, i: int) -> List[float]:
        """Return row ``i`` as a Python list.

        Args:
            i: Row index.

        Returns:
            A list of floats for the given row.

        Example:
            >>> Array([[1, 2, 3], [4, 5, 6]]).get_row(0)
            [1.0, 2.0, 3.0]
        """
        ...
    def get_col(self, j: int) -> List[float]:
        """Return column ``j`` as a Python list.

        Args:
            j: Column index.

        Returns:
            A list of floats for the given column.

        Example:
            >>> Array([[1, 2, 3], [4, 5, 6]]).get_col(1)
            [2.0, 5.0]
        """
        ...
    def copy(self) -> "Array":
        """Return a deep copy (modifying the copy does not affect the original).

        Returns:
            A new Array with independent data.

        Example:
            >>> a = Array([[1, 2], [3, 4]])
            >>> b = a.copy()
            >>> b[0, 0] = 99
            >>> a[0, 0]
            1.0
        """
        ...
    def pad(self, top: int, bottom: int, left: int, right: int, val: float = 0.0) -> "Array":
        """Pad the array with ``val`` on each side (2D only).

        Args:
            top: Number of rows to add above.
            bottom: Number of rows to add below.
            left: Number of columns to add on the left.
            right: Number of columns to add on the right.
            val: Fill value (default 0.0).

        Returns:
            A new padded Array.

        Example:
            >>> Array([[1, 2], [3, 4]]).pad(1, 1, 1, 1, 0.0)
            Array([
                   [ 0.0000,  0.0000,  0.0000,  0.0000],
                   [ 0.0000,  1.0000,  2.0000,  0.0000],
                   [ 0.0000,  3.0000,  4.0000,  0.0000],
                   [ 0.0000,  0.0000,  0.0000,  0.0000]])
        """
        ...

    # --- Linear Algebra ---
    def is_symmetric(self) -> bool:
        """Check if a 2D array is symmetric (A = A^T).

        Returns:
            True if the matrix equals its transpose.

        Example:
            >>> Array([[2, 1], [1, 3]]).is_symmetric()
            True
        """
        ...
    def is_positive_definite(self) -> bool:
        """Check if a 2D array is positive definite (via Cholesky).

        Returns:
            True if Cholesky decomposition succeeds.

        Example:
            >>> Array([[2, 1], [1, 3]]).is_positive_definite()
            True
        """
        ...
    def inv(self) -> "Array":
        """Compute the matrix inverse.

        Returns:
            The inverse matrix A^{-1}.

        Raises:
            ValueError: If the matrix is singular.

        Example:
            >>> Array([[2, 1], [1, 3]]).inv()
            Array([
                   [ 0.6000, -0.2000],
                   [-0.2000,  0.4000]])
        """
        ...
    def det(self) -> float:
        """Compute the determinant.

        Returns:
            The scalar determinant of the matrix.

        Example:
            >>> Array([[2, 1], [1, 3]]).det()
            5.0
        """
        ...
    def slogdet(self) -> tuple[float, float]:
        """Compute the sign and natural log of |determinant|.

        Overflow-safe: the log-domain result stays finite even when
        the determinant itself would overflow float64.

        Returns:
            A tuple ``(sign, logabsdet)`` where ``sign`` is -1.0,
            0.0, or 1.0. An exact-zero determinant gives
            ``(0.0, -inf)``.

        Example:
            >>> Array([[2, 1], [1, 3]]).slogdet()
            (1.0, 1.6094379124341003)
        """
        ...
    def solve(self, b: "Array" | Vector) -> "Array" | Vector:
        """Solve ``Ax = b`` for ``x``.

        Args:
            b: The right-hand side: a 2D Array ``(n, k)`` or a 1D
                Vector of length ``n``.

        Returns:
            The solution ``x``: an Array ``(n, k)`` for Array input,
            or a Vector of length ``n`` for Vector input, such that
            ``A @ x == b``.

        Raises:
            ValueError: If the matrix is singular or dimensions don't match.

        Example:
            >>> Array([[2, 1], [1, 3]]).solve(Array([[5], [7]]))
            Array([[1.6], [1.8]])
            >>> Array([[2, 1], [1, 3]]).solve(Vector([5.0, 7.0]))
            Vector([1.6, 1.8])
        """
        ...
    def trace(self) -> float:
        """Sum of diagonal elements.

        Returns:
            The trace of the matrix.

        Example:
            >>> Array([[2, 1], [1, 3]]).trace()
            5.0
        """
        ...
    def rank(self, tol: Optional[float] = None) -> int:
        """Numerical rank of the matrix.

        Returns:
            The number of linearly independent rows/columns.

        Example:
            >>> Array([[1, 2], [3, 4]]).rank()
            2
        """
        ...
    def qr(self, mode: str = "reduced") -> Tuple["Array", "Array"]:
        """QR decomposition, returns ``(Q, R)``.

        The diagonal of R is nonnegative (deterministic sign convention).

        Args:
            mode: "reduced" (default) returns Q (m, k), R (k, n) with
                k = min(m, n); "complete" returns Q (m, m), R (m, n).

        Returns:
            A tuple (Q, R) where Q is orthogonal and R is upper-triangular.

        Example:
            >>> q, r = Array([[1, 2], [3, 4]]).qr()
            >>> q, r = Array([[1, 2], [3, 4]]).qr(mode="complete")
        """
        ...
    def svd(self, full_matrices: bool = False, compute_uv: bool = True) -> Tuple["Array", Vector, "Array"] | Vector:
        """Singular Value Decomposition, returns ``(U, S, Vt)``.

        Singular values are sorted in nonincreasing order.

        Args:
            full_matrices: If true, return full-size U (m x m) and Vt
                (n x n); otherwise thin factors with k = min(m, n)
                columns/rows.
            compute_uv: If false, return only the Vector of singular
                values.

        Returns:
            A tuple (U, S, Vt) where U and Vt are orthogonal and S is a
            Vector of singular values, or just S when compute_uv is
            false.

        Example:
            >>> u, s, vt = Array([[1, 2], [3, 4]]).svd()
        """
        ...
    def eigh(self) -> Tuple[Vector, "Array"]:
        """Eigenvalues and eigenvectors of a symmetric matrix.

        Returns:
            A tuple (eigenvalues, eigenvectors) where eigenvalues is a Vector
            and eigenvectors is an Array with eigenvectors as columns.

        Raises:
            ValueError: If the matrix is not symmetric.

        Example:
            >>> evals, evecs = Array([[2, 1], [1, 3]]).eigh()
        """
        ...
    def cholesky(self) -> "Array":
        """Cholesky decomposition of a positive-definite matrix.

        Returns:
            A lower-triangular Array L such that ``A = L @ L.T``.

        Raises:
            ValueError: If the matrix is not positive definite.

        Example:
            >>> Array([[4, 2], [2, 3]]).cholesky()
            Array([
                   [ 2.0000,  0.0000],
                   [ 1.0000,  1.4142]])
        """
        ...
    def pseudo_inv(self, rcond: Optional[float] = None) -> "Array":
        """Moore-Penrose pseudo-inverse.

        Returns:
            The pseudo-inverse A^+ of the matrix.

        Example:
            >>> Array([[1, 2], [3, 4]]).pseudo_inv()
            Array([...])
        """
        ...
    def gram_matrix(self) -> "Array":
        """Gram matrix: ``A^T @ A``.

        Returns:
            A square symmetric Array of shape (n_cols, n_cols).

        Example:
            >>> Array([[1, 2], [3, 4]]).gram_matrix()
            Array([
                   [10.0000, 14.0000],
                   [14.0000, 20.0000]])
        """
        ...
    def norm_frobenius(self) -> float:
        """Frobenius norm: ``sqrt(sum(x^2))``.

        Returns:
            The Frobenius norm of the matrix.

        Example:
            >>> Array([[1, 2], [3, 4]]).norm_frobenius()
            5.477225575051661
        """
        ...

    # --- Geometry & Stats ---
    def distance(self, query: Any) -> float:
        """Euclidean distance between two 2D arrays (row-wise).

        Args:
            other: Another 2D Array of the same shape.

        Returns:
            The Euclidean distance.

        Raises:
            ValueError: If inputs are not 2D or shapes differ.

        Example:
            >>> Array([[1, 2], [3, 4]]).distance(Array([[4, 5], [6, 7]]))
            4.242640687119285
        """
        ...
    def cdist(self, other: "Array") -> "Array":
        """Pairwise distance matrix between rows of two arrays.

        Args:
            other: Another 2D Array.

        Returns:
            A 2D Array of shape (n_rows_self, n_rows_other) with distances.

        Example:
            >>> Array([[1, 2, 3]]).cdist(Array([[4, 5, 6]]))
            Array([
                   [ 5.1962]])
        """
        ...
    def normalize(self, mean: Any, std: Any) -> "Array":
        """Z-score normalization: ``(self - mean) / std``.

        Args:
            mean: Mean value (scalar, Vector, or Array).
            std: Standard deviation value (scalar, Vector, or Array).

        Returns:
            A normalized Array.

        Example:
            >>> a = Array([[1, 2], [3, 4]])
            >>> a.normalize(a.mean(), a.std_dev())
            Array([...])
        """
        ...
    def correlation_matrix(self) -> "Array":
        """Pearson correlation matrix (rows = variables, columns = observations).

        Returns:
            A 2D Array where entry (i, j) is the Pearson correlation between
            variables i and j.

        Example:
            >>> Array([[1, 2], [3, 4]]).correlation_matrix()
            Array([
                   [ 1.0000,  1.0000],
                   [ 1.0000,  1.0000]])
        """
        ...
    def covariance(self) -> "Array":
        """Covariance matrix (rows = variables, columns = observations).

        Returns:
            A 2D Array where entry (i, j) is the covariance between
            variables i and j.

        Example:
            >>> Array([[1, 2], [3, 4]]).covariance()
            Array([
                   [ 2.0000,  2.0000],
                   [ 2.0000,  2.0000]])
        """
        ...

    # --- Reductions ---
    def sum(self, axis: Optional[int] = None, keepdims: bool = False) -> Any:
        """Sum elements.

        Args:
            axis: If None (default), sum all elements to a scalar.
                If 0, sum along rows (reduce to a Vector).
                If 1, sum along columns (reduce to a Vector).

        Returns:
            A float if axis is None, a Vector otherwise. Reductions
            accumulate in f64, so f32 input arrays return float64
            results too (same rule as the no-axis scalar returns,
            which are always Python floats).

        Example:
            >>> Array([[1, 2, 3], [4, 5, 6]]).sum()
            21.0
            >>> Array([[1, 2, 3], [4, 5, 6]]).sum(axis=0)
            Vector([5.0, 7.0, 9.0], dtype=float64)
            >>> Array([[1, 2, 3], [4, 5, 6]]).sum(axis=1)
            Vector([6.0, 15.0], dtype=float64)
        """
        ...
    def sum_all(self) -> float:
        """Sum all elements to a scalar.

        Example:
            >>> Array([[1, 2], [3, 4]]).sum_all()
            10.0
        """
        ...
    def mean(self, axis: Optional[int] = None, keepdims: bool = False) -> float:
        """Mean of all elements.

        Returns:
            The arithmetic mean as a scalar float.

        Raises:
            ValueError: If the array is empty.

        Example:
            >>> Array([[1, 2, 3], [4, 5, 6]]).mean()
            3.5
        """
        ...
    def mean_axis0(self) -> Vector:
        """Column-wise mean (reduce rows).

        Returns:
            A Vector of column means.

        Example:
            >>> Array([[1, 2, 3], [4, 5, 6]]).mean_axis0()
            Vector([2.5, 3.5, 4.5], dtype=float64)
        """
        ...
    def mean_axis1(self) -> Vector:
        """Row-wise mean (reduce columns).

        Returns:
            A Vector of row means.

        Example:
            >>> Array([[1, 2, 3], [4, 5, 6]]).mean_axis1()
            Vector([2.0, 5.0], dtype=float64)
        """
        ...
    def variance(self, axis: Optional[int] = None, keepdims: bool = False) -> float:
        """Sample variance (Bessel's correction, n-1 divisor).

        Returns:
            The sample variance as a scalar float.

        Example:
            >>> Array([[1, 2, 3], [4, 5, 6]]).variance()
            3.5
        """
        ...
    def var_axis0(self) -> Vector:
        """Column-wise sample variance.

        Returns:
            A Vector of column variances.

        Example:
            >>> Array([[1, 2, 3], [4, 5, 6]]).var_axis0()
            Vector([4.5, 4.5, 4.5], dtype=float64)
        """
        ...
    def std_dev(self, axis: Optional[int] = None, keepdims: bool = False) -> float:
        """Sample standard deviation.

        Returns:
            The sample standard deviation as a scalar float.

        Example:
            >>> Array([[1, 2, 3], [4, 5, 6]]).std_dev()
            1.8708286933869707
        """
        ...
    def std_axis0(self) -> Vector:
        """Column-wise standard deviation.

        Returns:
            A Vector of column standard deviations.

        Example:
            >>> Array([[1, 2, 3], [4, 5, 6]]).std_axis0()
            Vector([2.1213, 2.1213, 2.1213], dtype=float64)
        """
        ...
    def min(self, axis: Optional[int] = None, keepdims: bool = False) -> float:
        """Global minimum element.

        Example:
            >>> Array([[1, 2], [3, 4]]).min()
            1.0
        """
        ...
    def max(self, axis: Optional[int] = None, keepdims: bool = False) -> float:
        """Global maximum element.

        Example:
            >>> Array([[1, 2], [3, 4]]).max()
            4.0
        """
        ...
    def argmin(self, axis: Optional[int] = None, keepdims: bool = False) -> int:
        """Flat index of the minimum element.

        Example:
            >>> Array([[1, 2], [3, 4]]).argmin()
            0
        """
        ...
    def argmax(self, axis: Optional[int] = None, keepdims: bool = False) -> int:
        """Flat index of the maximum element.

        Example:
            >>> Array([[1, 2], [3, 4]]).argmax()
            3
        """
        ...
    def prod(self) -> float:
        """Product of all elements.

        Example:
            >>> Array([[1, 2], [3, 4]]).prod()
            24.0
        """
        ...

    # --- Math ---
    def abs(self) -> "Array":
        """Element-wise absolute value.

        Example:
            >>> Array([-3, 4, -5]).abs()
            Array([3.0000, 4.0000, 5.0000])
        """
        ...
    def sqrt(self) -> "Array":
        """Element-wise square root.

        Example:
            >>> Array([4, 9, 16]).sqrt()
            Array([2.0000, 3.0000, 4.0000])
        """
        ...
    def cbrt(self) -> "Array":
        """Element-wise cube root.

        Example:
            >>> Array([8, 27]).cbrt()
            Array([2.0000, 3.0000])
        """
        ...
    def exp(self) -> "Array":
        """Element-wise ``e^x`` (tracked by autograd).

        Returns:
            A new Tensor.
        """
        ...
    def exp2(self) -> "Array":
        """Element-wise base-2 exponential: ``2^x``.

        Example:
            >>> Array([0, 1, 2]).exp2()
            Array([1.0000, 2.0000, 4.0000])
        """
        ...
    def expm1(self) -> "Array":
        """Element-wise ``e^x - 1``, accurate for small x.

        Example:
            >>> Array([0, 0.001]).expm1()
            Array([0.0000, 0.0010])
        """
        ...
    def log(self) -> "Array":
        """Element-wise natural logarithm (tracked by autograd).

        Returns:
            A new Tensor.
        """
        ...
    def log2(self) -> "Array":
        """Element-wise base-2 logarithm.

        Example:
            >>> Array([1, 2, 4]).log2()
            Array([0.0000, 1.0000, 2.0000])
        """
        ...
    def log10(self) -> "Array":
        """Element-wise base-10 logarithm.

        Example:
            >>> Array([1, 10, 100]).log10()
            Array([0.0000, 1.0000, 2.0000])
        """
        ...
    def log1p(self) -> "Array":
        """Element-wise ``ln(1+x)``, accurate for small x.

        Example:
            >>> Array([0, 0.001]).log1p()
            Array([0.0000, 0.0010])
        """
        ...
    def sin(self) -> "Array":
        """Element-wise sine.

        Example:
            >>> Array([0, 1]).sin()
            Array([0.0000, 0.8415])
        """
        ...
    def cos(self) -> "Array":
        """Element-wise cosine.

        Example:
            >>> Array([0, 1]).cos()
            Array([1.0000, 0.5403])
        """
        ...
    def tan(self) -> "Array":
        """Element-wise tangent.

        Example:
            >>> Array([0, 1]).tan()
            Array([0.0000, 1.5574])
        """
        ...
    def asin(self) -> "Array":
        """Element-wise arcsine.

        Example:
            >>> Array([0, 0.5]).asin()
            Array([0.0000, 0.5236])
        """
        ...
    def acos(self) -> "Array":
        """Element-wise arccosine.

        Example:
            >>> Array([1, 0.5]).acos()
            Array([0.0000, 1.0472])
        """
        ...
    def atan(self) -> "Array":
        """Element-wise arctangent.

        Example:
            >>> Array([0, 1]).atan()
            Array([0.0000, 0.7854])
        """
        ...
    def sinh(self) -> "Array":
        """Element-wise hyperbolic sine.

        Example:
            >>> Array([0, 1]).sinh()
            Array([0.0000, 1.1752])
        """
        ...
    def cosh(self) -> "Array":
        """Element-wise hyperbolic cosine.

        Example:
            >>> Array([0, 1]).cosh()
            Array([1.0000, 1.5431])
        """
        ...
    def tanh(self) -> "Array":
        """Element-wise hyperbolic tangent (tracked by autograd).

        Returns:
            A new Tensor.
        """
        ...
    def ceil(self) -> "Array":
        """Round each element toward +infinity.

        Example:
            >>> Array([1.5, 2.7, -1.3]).ceil()
            Array([2.0000, 3.0000, -1.0000])
        """
        ...
    def floor(self) -> "Array":
        """Round each element toward -infinity.

        Example:
            >>> Array([1.5, 2.7, -1.3]).floor()
            Array([1.0000, 2.0000, -2.0000])
        """
        ...
    def round(self) -> "Array":
        """Round each element to the nearest integer.

        Example:
            >>> Array([1.5, 2.7, -1.3]).round()
            Array([2.0000, 3.0000, -1.0000])
        """
        ...
    def trunc(self) -> "Array":
        """Truncate each element toward zero.

        Example:
            >>> Array([1.5, 2.7, -1.3]).trunc()
            Array([1.0000, 2.0000, -1.0000])
        """
        ...
    def fract(self) -> "Array":
        """Fractional part: ``x - floor(x)``.

        Example:
            >>> Array([1.5, 2.7, -1.3]).fract()
            Array([0.5000, 0.7000, -0.3000])
        """
        ...
    def signum(self) -> "Array":
        """Element-wise sign: ``-1.0``, ``0.0``, or ``1.0``.

        Example:
            >>> Array([1.5, 0.0, -1.3]).signum()
            Array([1.0000, 0.0000, -1.0000])
        """
        ...
    def recip(self) -> "Array":
        """Element-wise reciprocal: ``1/x``.

        Example:
            >>> Array([1, 2]).recip()
            Array([1.0000, 0.5000])
        """
        ...
    def pow_scalar(self, p: float) -> "Array":
        """Raise every element to the power ``p``.

        Args:
            p: The exponent.

        Example:
            >>> Array([1, 2, 3]).pow_scalar(2.0)
            Array([1.0000, 4.0000, 9.0000])
        """
        ...
    def clamp(self, lo: float, hi: float) -> "Array":
        """Clamp values in range [min, max].

        Args:
            min: Lower bound.
            max: Upper bound.

        Returns:
            A new Tensor.
        """
        ...
    def atan2_scalar(self, other: float) -> "Array":
        """Element-wise ``atan2(self, other)``.

        Example:
            >>> Array([1, 0]).atan2_scalar(0.0)
            Array([1.5708, 0.0000])
        """
        ...
    def lerp_scalar(self, other: float, t: float) -> "Array":
        """Element-wise linear interpolation toward ``other``.

        Example:
            >>> Array([0, 1, 2]).lerp_scalar(10.0, 0.5)
            Array([5.0000, 5.5000, 6.0000])
        """
        ...
    def fma(self, mul: float, add: float) -> "Array":
        """Fused multiply-add: ``self * mul + add``.

        Example:
            >>> Array([1, 2, 3]).fma(2.0, 1.0)
            Array([3.0000, 5.0000, 7.0000])
        """
        ...

    # --- Machine Learning / NN ---
    def sigmoid(self) -> "Array":
        """Element-wise sigmoid (tracked by autograd).

        Returns:
            A new Tensor.
        """
        ...
    def sigmoid_deriv(self) -> "Array":
        """Sigmoid derivative: ``sigmoid(x) * (1 - sigmoid(x))``.

        Example:
            >>> Array([0, 1]).sigmoid_deriv()
            Array([0.2500, 0.1966])
        """
        ...
    def relu(self) -> "Array":
        """Element-wise Rectified Linear Unit.

        Returns:
            A new Tensor.
        """
        ...
    def relu_deriv(self) -> "Array":
        """ReLU derivative: ``1`` if ``x > 0`` else ``0``.

        Example:
            >>> Array([-1, 0, 1]).relu_deriv()
            Array([0.0000, 0.0000, 1.0000])
        """
        ...
    def leaky_relu(self, alpha: float) -> "Array":
        """Leaky ReLU activation.

        Args:
            alpha: Slope for negative values (default 0.01).

        Returns:
            A new Tensor.
        """
        ...
    def leaky_relu_deriv(self, alpha: float) -> "Array":
        """Leaky ReLU derivative.

        Args:
            alpha: Slope for negative values.

        Example:
            >>> Array([-1, 0, 1]).leaky_relu_deriv(0.01)
            Array([0.0100, 0.0100, 1.0000])
        """
        ...
    def elu(self, alpha: float) -> "Array":
        """Exponential Linear Unit: ``x`` if ``x > 0`` else ``alpha * (e^x - 1)``.

        Args:
            alpha: Scale for negative values.

        Example:
            >>> Array([-1, 0, 1]).elu(1.0)
            Array([-0.6321, 0.0000, 1.0000])
        """
        ...
    def selu(self) -> "Array":
        """Scaled Exponential Linear Unit.

        Example:
            >>> Array([-1, 0, 1]).selu()
            Array([-1.0507, 0.0000, 1.0507])
        """
        ...
    def gelu(self) -> "Array":
        """GELU activation.

        Returns:
            A new Tensor.
        """
        ...
    def swish(self) -> "Array":
        """Swish activation.

        Returns:
            A new Tensor.
        """
        ...
    def mish(self) -> "Array":
        """Mish activation: ``x * tanh(softplus(x))``.

        Example:
            >>> Array([-1, 0, 1]).mish()
            Array([-0.3034, 0.0000, 0.8651])
        """
        ...
    def softplus(self) -> "Array":
        """Softplus: ``ln(1 + exp(x))``.

        Example:
            >>> Array([-1, 0, 1]).softplus()
            Array([0.3133, 0.6931, 1.3133])
        """
        ...
    def softmax(self) -> "Array":
        """Softmax activation.

        Returns:
            A new Tensor.
        """
        ...
    def log_softmax(self) -> "Array":
        """Log Softmax activation.

        Returns:
            A new Tensor.
        """
        ...
    def hardswish(self) -> "Array":
        """Hard Swish activation.

        Example:
            >>> Array([-1, 0, 1]).hardswish()
            Array([0.0000, 0.0000, 0.7500])
        """
        ...
    def mse_loss(self, target: "Array", reduction: str = "mean") -> float:
        """Mean Squared Error loss: ``mean((pred - target)^2)``.

        Args:
            target: The target Array (same shape).

        Returns:
            The scalar MSE loss.

        Example:
            >>> Array([1, 2, 3]).mse_loss(Array([1, 2, 4]))
            0.3333333333333333
        """
        ...
    def mae_loss(self, target: "Array", reduction: str = "mean") -> float:
        """Mean Absolute Error loss: ``mean(|pred - target|)``.

        Args:
            target: The target Array (same shape).

        Returns:
            The scalar MAE loss.

        Example:
            >>> Array([1, 2, 3]).mae_loss(Array([1, 2, 4]))
            0.3333333333333333
        """
        ...
    def binary_cross_entropy(self, target: "Array", reduction: str = "mean") -> float:
        """Binary cross-entropy loss.

        Args:
            target: Binary target Array (0.0 or 1.0).

        Returns:
            The scalar binary cross-entropy loss.

        Example:
            >>> Array([0.9, 0.1]).binary_cross_entropy(Array([1, 0]))
            0.10536051565782628
        """
        ...
    def cross_entropy_loss(self, target: Any, reduction: str = "mean", ignore_index: int = ..., weight: Optional[Any] = None) -> float:
        """Categorical cross-entropy loss.

        Args:
            labels: List of integer class indices.

        Returns:
            The scalar cross-entropy loss.

        Example:
            >>> Array([[0.1, 0.9]]).cross_entropy_loss([1])
            0.10536051565782628
        """
        ...
    def batch_norm(self, mu: Vector, sigma: Vector, gamma: Vector, beta: Vector) -> "Array":
        """Batch normalization.

        Args:
            mu: Running mean Vector.
            sigma: Running std Vector.
            gamma: Scale Vector.
            beta: Shift Vector.
        """
        ...
    def layer_norm(self, eps: float) -> "Array":
        """Layer normalization.

        Args:
            eps: Small constant for numerical stability.

        Example:
            >>> Array([[1, 2, 3]]).layer_norm(1e-5)
            Array([[-1.2247, 0.0000, 1.2247]])
        """
        ...
    def dropout(self, p: float) -> "Array":
        """Randomly zero elements with probability ``p`` during training.

        Args:
            p: Probability of zeroing each element.
        """
        ...
    def max_pool2d(self, kernel_size: int) -> "Array":
        """2D max pooling over the last two axes (NCHW supported).

        Args:
            kernel_size: Size of the pooling window.
        """
        ...
    def avg_pool2d(self, kernel_size: int) -> "Array":
        """2D average pooling over the last two axes (NCHW supported).

        Args:
            kernel_size: Size of the pooling window.
        """
        ...
    def mse_grad(self, target: "Array") -> "Array":
        """Gradient of MSE loss w.r.t. predictions: ``2 * (pred - target) / n``.

        Args:
            target: The target Array (same shape).

        Returns:
            A new Array with the gradient.

        Example:
            >>> Array([1, 2, 3]).mse_grad(Array([1, 2, 4]))
            Array([0.0000, 0.0000, -0.6667])
        """
        ...
    def softmax_ce_grad(self, labels: List[int]) -> "Array":
        """Gradient of softmax + cross-entropy loss (numerically stable).

        Args:
            labels: List of integer class indices.

        Returns:
            A new Array with the gradient.

        Example:
            >>> Array([[0.1, 0.9]]).softmax_ce_grad([1])
            Array([[0.1000, -0.1000]])
        """
        ...

    # --- Interop ---
    def to_list(self) -> List[Any]:
        """Convert to Python lists, matching NumPy's `ndarray.tolist()`.

        A 1-D array yields a **flat** list; 2-D and above yield nested lists.
        `tolist()` is an alias of this method.

        Returns:
            A list of floats (1D) or a list of lists (2D and above).

        Example:
            >>> Array([1, 2, 3]).to_list()
            [1.0, 2.0, 3.0]
            >>> Array([[1, 2], [3, 4]]).to_list()
            [[1.0, 2.0], [3.0, 4.0]]
        """
        ...
    def to_numpy(self, copy: bool = True) -> Any:
        """Convert to a NumPy ndarray.

        Args:
            copy: ``True`` (default) returns a writable ndarray that owns its
                own memory. ``False`` returns a read-only view that shares the
                Array's memory without copying, when the Array is contiguous;
                otherwise it falls back to a normal copy.

        Returns:
            A NumPy ndarray with the same data.

        Example:
            >>> import numpy as np; type(Array([1, 2]).to_numpy())
            <class 'numpy.ndarray'>
        """
        ...
    def to_numpy_zc(self) -> Any:
        """Move the Array's buffer into a NumPy ndarray (consumes the Array).

        The source Array becomes empty after this call. The buffer is moved
        without copying only when this Array is its sole owner; if the buffer
        is shared with another Array or view, the data is copied instead.

        Returns:
            A writable NumPy ndarray.

        Example:
            >>> import numpy as np
            >>> a = Array([1.0, 2.0, 3.0])
            >>> np_arr = a.to_numpy_zc()
            >>> a.len()
            0
        """
        ...
    def to_torch(self) -> Any:
        """Convert to a PyTorch tensor.

        Returns:
            A PyTorch tensor with the same data.
        """
        ...
    def to_jax(self) -> Any:
        """Convert to a JAX array.

        Returns:
            A JAX array with the same data.
        """
        ...
    def to_dataframe(self, columns: Optional[List[str]] = None) -> Any:
        """Convert to a pandas DataFrame.

        Args:
            columns: Optional column names.

        Returns:
            A pandas DataFrame.
        """
        ...
    def to_series(self, name: Optional[str] = None) -> Any:
        """Convert to a pandas Series (1D only).

        Args:
            name: Optional series name.

        Returns:
            A pandas Series.
        """
        ...
    def into_vector(self) -> Vector:
        """Zero-copy conversion to 64-bit Vector.

        Returns:
            A Vector wrapping the same data.

        Example:
            >>> Array([1, 2, 3]).into_vector()
            Vector([1.0, 2.0, 3.0], dtype=float64)
        """
        ...
    def into_vector32(self) -> Vector32:
        """Zero-copy conversion to 32-bit Vector32.

        Returns:
            A Vector32 wrapping the same data.

        Example:
            >>> Array([1, 2, 3]).into_vector32()
            Vector32([1.0, 2.0, 3.0], dtype=float32)
        """
        ...
    def to_flat_py(self) -> List[float]:
        """Flatten to a Python list of floats.

        Returns:
            A flat list.

        Example:
            >>> Array([[1, 2], [3, 4]]).to_flat_py()
            [1.0, 2.0, 3.0, 4.0]
        """
        ...
    def to_flat_list(self) -> List[float]:
        """Alias for ``to_flat_py``.

        Returns:
            A flat list.

        Example:
            >>> Array([[1, 2], [3, 4]]).to_flat_list()
            [1.0, 2.0, 3.0, 4.0]
        """
        ...
    def tolist(self) -> List[Any]:
        """Alias for ``to_list``.

        A 1-D array yields a **flat** list; 2-D and above yield nested lists.

        Returns:
            A list of floats (1D) or a list of lists (2D and above).

        Example:
            >>> Array([1, 2, 3]).tolist()
            [1.0, 2.0, 3.0]
            >>> Array([[1, 2], [3, 4]]).tolist()
            [[1.0, 2.0], [3.0, 4.0]]
        """
        ...
    def lazy(self) -> "LazyArray":
        """Bridge into a deferred execution pipeline.

        Returns:
            A LazyArray wrapping this Array.
        """
        ...
    def sklearn_shape(self) -> Tuple[int, int]:
        """Return ``(n_samples, n_features)`` for scikit-learn.

        Returns:
            A tuple (rows, cols).

        Example:
            >>> Array([[1, 2], [3, 4], [5, 6]]).sklearn_shape()
            (3, 2)
        """
        ...
    def validate_sklearn(self) -> None:
        """Raise if array is not 2D (scikit-learn requirement).

        Raises:
            ValueError: If ndim != 2.

        Example:
            >>> Array([[1, 2], [3, 4]]).validate_sklearn()
        """
        ...
    def memory_bytes(self) -> int:
        """Actual memory usage in bytes.

        Returns:
            The number of bytes allocated.
        """
        ...
    def estimated_bytes(self) -> int:
        """Estimated memory usage in bytes.

        Returns:
            The estimated number of bytes.
        """
        ...

    T: "Array"
    def absolute(self) -> "Array":
        """
        Alias of `abs`.
        """
        ...
    def argmax_axis0(self) -> "VectorInt": ...
    def argmax_axis1(self) -> "VectorInt": ...
    def argmax_no_axis(self) -> int: ...
    def argmin_axis0(self) -> "VectorInt": ...
    def argmin_axis1(self) -> "VectorInt": ...
    def argmin_no_axis(self) -> int: ...
    def argsort(self) -> list:
        """
        Return sorted indices (argsort) for the flattened array.
        """
        ...
    def argsort_desc(self) -> list:
        """
        Return sorted indices in descending order.
        """
        ...
    def bce_with_logits_loss(self, target: Any, reduction: str = "mean") -> float:
        """
        Torch-style alias of `binary_cross_entropy_with_logits`.
        """
        ...
    def binary_cross_entropy_with_logits(self, target: Any, reduction: str = "mean") -> float:
        """
        Binary cross-entropy with logits (fused sigmoid — stable for any logits)
        """
        ...
    def broadcast_to(self, shape: Tuple[int, ...]) -> "Array":
        """
        Materialize this array broadcast to `shape` (numpy right-aligned rules).
        """
        ...
    def clamp_deriv(self, min: float, max: float) -> Any:
        """
        Derivative of clamp: 1 inside bounds, 0 outside
        """
        ...
    def cumprod(self, axis: Optional[int] = None) -> "Array":
        """
        Cumulative product along flattened array.
        """
        ...
    def cumsum(self, axis: Optional[int] = None) -> "Array":
        """
        Cumulative sum (prefix sum) along flattened array.
        Uses parallel Blelloch scan for large arrays â€” O(n/p + p) work.
        """
        ...
    def diff(self, n: int = 1, axis: Optional[int] = None) -> "Array":
        """
        Finite differences: diff[i] = data[i+1] - data[i].
        Returns array of length n-1 (or empty if n < 2).
        """
        ...
    def dot(self, other: Any) -> float:
        """
        Inner product (dot product) of flattened arrays.
        Returns a scalar f64. Uses 8x unrolled branchless kernel + parallel reduction.
        """
        ...
    def dot_vec(self, other: Any) -> Any:
        """
        Dot product of all elements, in row-major order, with a Vector of the
        same total length. For a matrix-vector product, use `a @ v`.
        """
        ...
    def gelu_deriv(self) -> "Array":
        """
        Derivative of GELU (approximation)
        """
        ...
    def head(self, n: int) -> "Array":
        """
        First N elements.
        """
        ...
    def huber_loss(self, target: Any, delta: float = 1.0, reduction: str = "mean") -> float:
        """
        Huber loss (smooth L1)
        """
        ...
    def hypot_scalar(self, other: Any) -> 'Vector': ...
    def is_prime(self) -> ArrayBool: ...
    def kl_div(self, target: Any, reduction: str = "batchmean") -> float:
        """
        Kullback–Leibler divergence. `self` holds log-probs of q; `target`
        holds probs of p. element = p * (log p - log q).
        """
        ...
    def l1_loss(self, target: Any, reduction: str = "mean") -> float:
        """
        Torch-style alias of `mae_loss`.
        """
        ...
    @staticmethod
    def load_bin(path: str, rows: Any, cols: Any, dtype: str = "float64") -> Any:
        """
        `Array.load_bin(path, rows, cols, dtype="float64")` — raw little-endian
        binary blob into an array.
        """
        ...
    @staticmethod
    def load_npy(path: str) -> Any:
        """
        `Array.load_npy(path)` — read a `.npy` file (static method).
        
        Accepts versions 1.0/2.0/3.0, C and (by value-order conversion) rejects
        Fortran order with a clear message.  Returns a float64 `Array`.
        """
        ...
    @staticmethod
    def load_npz(path: str) -> Any:
        """
        `Array.load_npz(path)` — read a `.npz` archive into a dict.
        
        Keys are member names with any `.npy` suffix stripped, matching
        NumPy's `allow_pickle=False` naming.
        """
        ...
    def log_softmax_deriv(self, grad: Any) -> Any:
        """
        Derivative of log_softmax: grad - exp(log_softmax) * sum(grad, dim=-1)
        """
        ...
    def loss_target_arr(self, target: Any) -> "Array":
        """
        Broadcast a loss target to this array's shape (cheap Arc clone if
        shapes already match).
        """
        ...
    def max_axis0(self) -> "Vector": ...
    def max_axis1(self) -> "Vector": ...
    def max_no_axis(self) -> float:
        """
        Find the maximum element in the array.
        """
        ...
    def mean_no_axis(self) -> float:
        """
        Calculate the arithmetic mean of all elements in the array.
        """
        ...
    def median(self) -> float:
        """
        Median of flattened array (uses quickselect).
        """
        ...
    def min_axis0(self) -> "Vector": ...
    def min_axis1(self) -> "Vector": ...
    def min_no_axis(self) -> float:
        """
        Find the minimum element in the array.
        """
        ...
    def nanargmax(self) -> int:
        """
        Index of max ignoring NaN values.
        """
        ...
    def nanargmin(self) -> int:
        """
        Index of min ignoring NaN values.
        """
        ...
    def nanmax(self) -> float:
        """
        Max ignoring NaN values.
        """
        ...
    def nanmean(self) -> float:
        """
        Mean ignoring NaN values.
        """
        ...
    def nanmin(self) -> float:
        """
        Min ignoring NaN values.
        """
        ...
    def nanprod(self) -> float:
        """
        Product ignoring NaN values.
        """
        ...
    def nanstd(self) -> float:
        """
        Sample standard deviation ignoring NaN values (ddof=1).
        """
        ...
    def nansum(self) -> float:
        """
        Sum ignoring NaN values.
        """
        ...
    def nanvar(self) -> float:
        """
        Sample variance ignoring NaN values (ddof=1).
        """
        ...
    def nll_loss(self, labels: Any, ignore_index: int = ..., weight: Optional[Any] = None, reduction: str = "mean") -> Any:
        """
        Negative log-likelihood on log-probabilities; `labels` are class
        indices, one per row.
        """
        ...
    def nonzero(self) -> "VectorInt":
        """
        Flat indices of the non-zero elements, as a `VectorInt`.
        """
        ...
    def norm(self) -> float:
        """
        Euclidean norm (L2): sqrt(sum(xÂ²)).
        Hybrid: parallel chunked sum-of-squares for large, serial 8x unrolled for small.
        """
        ...
    def nunique(self) -> int:
        """
        Number of unique elements.
        """
        ...
    def percentile(self, q: int) -> float:
        """
        Percentile at given q (0-100).
        """
        ...
    def pop_std_dev(self) -> float:
        """
        Population standard deviation (ddof=0).
        """
        ...
    def pop_variance(self) -> float:
        """
        Population variance (ddof=0).
        """
        ...
    def ptp(self) -> float:
        """
        Peak-to-peak (max - min).
        """
        ...
    def reciprocal(self) -> "Array":
        """
        Alias of `recip`.
        """
        ...
    def reverse(self) -> "Array":
        """
        Reverse element order.
        """
        ...
    def save_npy(self, path: str) -> Any:
        """
        `a.save_npy(path)` — write a `.npy` file NumPy can read.
        
        Dtype round-trips: a float32-backed `Array` writes `'<f4'`, so
        `np.load(path)` sees `float32`.
        """
        ...
    def save_npz(self, path: str, arrays: Any) -> Any:
        """
        `a.save_npz(path, {"x": arr, ...})` — write a `.npz` archive.
        
        Members are stored uncompressed and CRC-checked; NumPy's
        `np.load(path)` reads them directly.
        """
        ...
    def searchsorted(self, values: Any) -> Any:
        """
        Binary search in sorted array. Adaptive: per-query binary search for small q,
        sort+merge for large q (cache-friendly sequential scan).
        """
        ...
    def set_element_flat(self, fi: Any, val: Any) -> Any: ...
    def shape_ref(self) -> list: ...
    def sign(self) -> "Array":
        """
        Alias of `signum`.
        """
        ...
    def smooth_l1_loss(self, target: Any, beta: float = 1.0, reduction: str = "mean") -> float:
        """
        Torch-style alias of `huber_loss` (beta plays delta's role).
        """
        ...
    def softmax_jvp(self, grad: Any) -> Any:
        """
        Softmax Jacobian-vector product: grad - sum(grad * softmax, dim=-1) * softmax
        """
        ...
    def sort(self) -> "Array":
        """
        Sort all elements in flattened order, returning a new 1Ã—n Array.
        Uses branchless f64â†’u64 bit transform for IEEE-754 total ordering.
        Parallel via rayon above PAR_THRESHOLD.
        """
        ...
    def sort_axis(self, axis: Optional[int] = None) -> "Array":
        """
        Sort along the given axis, returning a new Array of the same shape.
        axis=0 sorts each column; axis=1 sorts each row (default for 2D).
        """
        ...
    def sort_desc(self) -> "Array":
        """
        Sort in descending order, returning a new 1Ã—n Array.
        """
        ...
    def sort_inplace(self) -> Any:
        """
        In-place sort (mutates self, returns sorted 1Ã—n Array).
        """
        ...
    def sqrt_deriv(self) -> "Array":
        """
        Derivative of sqrt: 0.5 / sqrt(x)
        """
        ...
    def standardize(self) -> "Array":
        """
        Z-score normalization: (x - mean) / std.
        """
        ...
    def std(self, axis: Optional[int] = None, keepdims: bool = False) -> float: ...
    def std_axis1(self) -> "Vector": ...
    def std_no_axis(self) -> float:
        """
        Calculate the sample standard deviation of all elements in the array.
        """
        ...
    def sum_axis0(self) -> "Vector":
        """
        Sum of each column (axis=0 reduction). Returns a Vector of
        length ncols. Used by `sum` and by Tensor dim reductions.
        """
        ...
    def sum_axis1(self) -> "Vector":
        """
        Sum of each row (axis=1 reduction). Returns a Vector of length
        nrows. Used by `sum` and by Tensor dim reductions.
        """
        ...
    def sum_range(self, start: int, end: Any) -> float:
        """
        Partial sum over index range [start, end).
        """
        ...
    def swish_deriv(self) -> "Array":
        """
        Derivative of swish: swish(x) + sigmoid(x) * (1 - swish(x))
        """
        ...
    def tail(self, n: int) -> "Array":
        """
        Last N elements.
        """
        ...
    def take(self, key: Any, axis: Optional[int] = None) -> "Array":
        """
        Public take() method — mirrors np.take / ndarray.take
        """
        ...
    def topk(self, k: int, largest: bool = True) -> tuple:
        """
        Top-k largest or smallest elements. Returns (values, indices).
        """
        ...
    def unique(self) -> "Array":
        """
        Unique elements (sorted, deduplicated). Returns sorted unique values.
        """
        ...
    def value_counts(self) -> tuple:
        """
        Count occurrences of each unique value. Returns (values, counts) sorted by value.
        """
        ...
    def var(self, axis: Optional[int] = None, keepdims: bool = False) -> float:
        """
        Alias of `variance` (numpy-style name).
        """
        ...
    def var_axis1(self) -> "Vector": ...
    def var_no_axis(self) -> float:
        """
        Calculate the sample variance of all elements in the array.
        
        Two-pass: pairwise-summation mean, then a pairwise sum of squared
        deviations (ddof=1).
        """
        ...
    def var_two_pass(self, ddof: Any) -> Any:
        """
        Two-pass variance with pairwise (tree) summation in both passes.
        
        Pass 1 computes the mean through `sum_all()` (pairwise, parallel,
        deterministic). Pass 2 sums `(x - mean)^2` with the same pairwise
        scheme, so the error grows like O(log8(n)) additions instead of the
        O(n) dependency chain of a naive scalar sum. Pass 2 runs in
        parallel above 524_288 elements (matching `sum_all`), collecting
        chunk sums in input order so the result is deterministic. No
        temporary buffer is allocated: each chunk's deviations are folded
        into one accumulator as they are read.
        """
        ...
    def where_bool(self, mask: Any, other: Any) -> Any:
        """
        Bit-packed where: keep elements where `mask` (ArrayBool) is set, else `other`.
        Borrows the contiguous source (cheap Arc clone if already contiguous) and
        delegates to a scalar-broadcast AVX2 blend — the false-side is a
        broadcast scalar, never a materialized n-element buffer. The blend reads
        the packed words directly (branch-free): no `trailing_zeros` scatter, no
        `Vec<bool>`, no per-element branch mispredicts at ~50% density.
        """
        ...
class Tensor:
    """Array wrapper with Autograd support for deep learning."""

    def __init__(self, data: Any, requires_grad: bool = False, dtype: Optional[str] = None) -> None:
        """Create a Tensor from an Array, list, or scalar."""
        ...
    
    def astype(self, dtype: str) -> "Tensor":
        """Cast Tensor to a different dtype.

        Args:
            dtype: Target dtype (``'float32'`` or ``'float64'``).

        Returns:
            A new Tensor with the requested dtype.
        """
        ...
    def to_f32(self) -> "Tensor":
        """Convert Tensor to 32-bit single precision.

        Returns:
            A new Tensor with ``float32`` dtype.
        """
        ...
    def to_f64(self) -> "Tensor":
        """Convert Tensor to 64-bit double precision.

        Returns:
            A new Tensor with ``float64`` dtype.
        """
        ...

    @property
    def dtype(self) -> str:
        """Data type string (``'float32'`` or ``'float64'``)."""
        ...

    @property
    def data(self) -> Array:
        """The underlying Array data."""
        ...
    @property
    def grad(self) -> Optional[Array]:
        """Accumulated gradient (None if not computed)."""
        ...
    @grad.setter
    @property
    def grad(self, value: Optional[Array]) -> None: ...
    @property
    def shape(self) -> Tuple[int, ...]:
        """Shape of the Tensor as a list of ints."""
        ...
    @property
    def ndim(self) -> int:
        """Number of dimensions."""
        ...
    @property
    def requires_grad(self) -> bool:
        """Whether this Tensor is tracking gradients."""
        ...
    @requires_grad.setter
    @property
    def requires_grad(self, value: bool) -> None: ...
    
    def backward(self, retain_graph: bool = False) -> None:
        """Compute gradients via reverse-mode autodiff.

        Propagates gradients through the computation graph. Calling backward() a
        second time on the same result raises RuntimeError, because the gradients
        would be added again; run the forward pass again, or pass
        ``retain_graph=True`` to accumulate on purpose.
        """
        ...
    def zero_grad(self) -> None:
        """Reset all parameter gradients to None."""
        ...
    def build_topo(self) -> List["Tensor"]:
        """Return topological ordering of the computation graph.

        Returns:
            A list of Tensors in topological order.
        """
        ...
    def requires_grad_(self, requires_grad: bool) -> "Tensor":
        """Set requires_grad in-place, returns self.

        Args:
            requires_grad: Whether to track gradients.

        Returns:
            self (for chaining).
        """
        ...
    def update_data(self, new_data: Array) -> None:
        """Replace underlying data (for optimizer weight updates).

        Args:
            new_data: The new Array to use as data.
        """
        ...

    def item(self) -> float:
        """Return the scalar value of a single-element Tensor.

        Returns:
            The scalar float value.

        Raises:
            ValueError: If the Tensor has more than one element.

        Example:
            >>> Tensor([42.0]).item()
            42.0
        """
        ...

    def __float__(self) -> float:
        """Convert a single-element Tensor to a Python float.

        Returns:
            The scalar value as a float.

        Example:
            >>> float(Tensor([3.14]))
            3.14
        """
        ...

    def truediv(self, other: Any) -> "Tensor":
        """Element-wise division (tracked by autograd).

        Args:
            other: A scalar, list, Array, or Tensor.

        Returns:
            A new Tensor.

        Example:
            >>> Tensor([2.0, 4.0]).truediv(2)
            Tensor(data=Array([1.0, 2.0]), ...)
        """
        ...

    def __getattr__(self, name: str) -> Any:
        """Attribute fallback: delegates to the underlying Array.

        Args:
            name: Attribute name to look up on the data Array.

        Returns:
            The attribute from the underlying Array.

        Raises:
            AttributeError: If the data Array doesn't have the attribute.
        """
        ...

    def __repr__(self) -> str:
        """String representation for debugging."""
    def __getitem__(self, key: Any) -> "Tensor":
        """Index access: ``t[i]``.

        Args:
            key: Integer index or slice.

        Returns:
            A Tensor for integer index, or an Array for slice.
        """
    def __add__(self, value: Any) -> "Tensor":
        """Element-wise addition (tracked by autograd)."""
        ...
    def __radd__(self, value: Any) -> "Tensor":
        """Reflected element-wise addition (tracked by autograd)."""
        ...
    def __sub__(self, value: Any) -> "Tensor":
        """Element-wise subtraction (tracked by autograd)."""
        ...
    def __rsub__(self, value: Any) -> "Tensor":
        """Reflected element-wise subtraction (tracked by autograd)."""
        ...
    def __mul__(self, value: Any) -> "Tensor":
        """Element-wise multiplication (tracked by autograd)."""
        ...
    def __rmul__(self, value: Any) -> "Tensor":
        """Reflected element-wise multiplication (tracked by autograd)."""
        ...
    def __truediv__(self, value: Any) -> "Tensor":
        """Element-wise division (tracked by autograd)."""
        ...
    def __rtruediv__(self, value: Any) -> "Tensor":
        """Reflected element-wise division (tracked by autograd)."""
        ...
    def __matmul__(self, value: Any) -> "Tensor":
        """Matrix multiplication (tracked by autograd)."""
        ...
    def __rmatmul__(self, value: Any) -> "Tensor":
        """Reflected matrix multiplication (tracked by autograd)."""
        ...
    def matmul(self, other: Any) -> "Tensor":
        """Matrix multiplication (tracked by autograd).

        Args:
            other: Another Tensor or Array.

        Returns:
            A new Tensor with the result.
        """
    def add(self, other: Any) -> "Tensor":
        """Element-wise addition (tracked by autograd).

        Args:
            other: A scalar, list, Array, or Tensor.

        Returns:
            A new Tensor.
        """
    def sub(self, other: Any) -> "Tensor":
        """Element-wise subtraction (tracked by autograd).

        Args:
            other: A scalar, list, Array, or Tensor.

        Returns:
            A new Tensor.
        """
    def mul(self, other: Any) -> "Tensor":
        """Element-wise multiplication (tracked by autograd).

        Args:
            other: A scalar, list, Array, or Tensor.

        Returns:
            A new Tensor.
        """
    def div(self, other: Any) -> "Tensor":
        """Element-wise division (tracked by autograd).

        Args:
            other: A scalar, list, Array, or Tensor.

        Returns:
            A new Tensor.
        """
    def add_(self, other: Any) -> "Tensor":
        """In-place element-wise addition.

        Args:
            other: A scalar, list, Array, or Tensor.

        Returns:
            self (for chaining).
        """
    def sub_(self, other: Any) -> "Tensor":
        """In-place element-wise subtraction.

        Args:
            other: A scalar, list, Array, or Tensor.

        Returns:
            self (for chaining).
        """
    def mul_(self, other: Any) -> "Tensor":
        """In-place element-wise multiplication.

        Args:
            other: A scalar, list, Array, or Tensor.

        Returns:
            self (for chaining).
        """
    def div_(self, other: Any) -> "Tensor":
        """In-place element-wise division.

        Args:
            other: A scalar, list, Array, or Tensor.

        Returns:
            self (for chaining).
        """
    def __neg__(self) -> "Tensor":
        """Element-wise negation (tracked by autograd)."""
        ...

    def abs(self) -> "Tensor":
        """Element-wise absolute value (tracked by autograd).

        Returns:
            A new Tensor.
        """
        ...
    def sqrt(self) -> "Tensor":
        """Element-wise square root (tracked by autograd).

        Returns:
            A new Tensor.
        """
        ...
    def clamp(self, min: float, max: float) -> "Tensor":
        """Clamp values in range [min, max].

        Args:
            min: Lower bound.
            max: Upper bound.

        Returns:
            A new Tensor.
        """
        ...
    def leaky_relu(self, alpha: float = 0.01) -> "Tensor":
        """Leaky ReLU activation.

        Args:
            alpha: Slope for negative values (default 0.01).

        Returns:
            A new Tensor.
        """
        ...
    def gelu(self) -> "Tensor":
        """GELU activation.

        Returns:
            A new Tensor.
        """
        ...
    def swish(self) -> "Tensor":
        """Swish activation.

        Returns:
            A new Tensor.
        """
        ...
    def softmax(self, axis: Optional[int] = None) -> "Tensor":
        """Softmax activation.

        Returns:
            A new Tensor.
        """
        ...
    def log_softmax(self, axis: Optional[int] = None) -> "Tensor":
        """Log Softmax activation.

        Returns:
            A new Tensor.
        """
        ...
    def exp(self) -> "Tensor":
        """Element-wise ``e^x`` (tracked by autograd).

        Returns:
            A new Tensor.
        """
        ...
    def log(self) -> "Tensor":
        """Element-wise natural logarithm (tracked by autograd).

        Returns:
            A new Tensor.
        """
        ...
    def tanh(self) -> "Tensor":
        """Element-wise hyperbolic tangent (tracked by autograd).

        Returns:
            A new Tensor.
        """
        ...
    def sigmoid(self) -> "Tensor":
        """Element-wise sigmoid (tracked by autograd).

        Returns:
            A new Tensor.
        """
        ...
    def relu(self) -> "Tensor":
        """Element-wise Rectified Linear Unit.

        Returns:
            A new Tensor.
        """
        ...
    def min(self, axis: Optional[int] = None, dim: Optional[int] = None, keepdims: bool = False) -> "Tensor":
        """Minimum value across all elements.

        Returns:
            A scalar Tensor.
        """
        ...
    def max(self, axis: Optional[int] = None, dim: Optional[int] = None, keepdims: bool = False) -> "Tensor":
        """Maximum value across all elements.

        Returns:
            A scalar Tensor.
        """
        ...
    def std_dev(self, axis: Optional[int] = None, dim: Optional[int] = None, keepdims: bool = False) -> "Tensor":
        """Standard deviation of all elements.

        Returns:
            A scalar Tensor.
        """
        ...
    def variance(self, axis: Optional[int] = None, dim: Optional[int] = None, keepdims: bool = False) -> "Tensor":
        """Variance of all elements.

        Returns:
            A scalar Tensor.
        """
        ...

    def sum(self, axis: Optional[int] = None, dim: Optional[int] = None, keepdims: bool = False) -> "Tensor":
        """Sum all elements into a scalar Tensor (tracked by autograd).

        Returns:
            A scalar Tensor.
        """
        ...
    def mean(self, axis: Optional[int] = None, dim: Optional[int] = None, keepdims: bool = False) -> "Tensor":
        """Mean of all elements as a scalar Tensor (tracked by autograd).

        Returns:
            A scalar Tensor.
        """
        ...
    # ── Differentiable Loss Functions ─────────────────────────────
    def mse_loss(self, target: Any, reduction: str = "mean") -> "Tensor":
        """Mean Squared Error loss (tracked by autograd).

        Args:
            target: Ground truth (Tensor, Array, Vector, Vector32, or scalar).

        Returns:
            A scalar Tensor with the loss value.
        """
        ...
    def mae_loss(self, target: Any, reduction: str = "mean") -> "Tensor":
        """Mean Absolute Error loss (tracked by autograd).

        Args:
            target: Ground truth (Tensor, Array, Vector, Vector32, or scalar).

        Returns:
            A scalar Tensor with the loss value.
        """
        ...
    def huber_loss(self, target: Any, delta: float = 1.0, reduction: str = "mean") -> "Tensor":
        """Huber (Smooth L1) loss (tracked by autograd).

        Args:
            target: Ground truth (Tensor, Array, Vector, Vector32, or scalar).
            delta: Threshold at which the loss transitions from quadratic to linear.

        Returns:
            A scalar Tensor with the loss value.
        """
        ...
    def binary_cross_entropy(self, target: Any, reduction: str = "mean") -> "Tensor":
        """Binary Cross-Entropy loss (tracked by autograd).
        Predictions must be probabilities in (0, 1).

        Args:
            target: Ground truth (Tensor, Array, Vector, Vector32, or scalar, values in [0, 1]).

        Returns:
            A scalar Tensor with the loss value.
        """
        ...
    def cross_entropy_loss(self, target: Any, reduction: str = "mean", ignore_index: int = ..., weight: Optional[Any] = None) -> "Tensor":
        """Cross-Entropy loss on raw logits (tracked by autograd).
        Expects raw logits (not log-probs). Applies log-softmax internally.

        Args:
            labels: Integer class indices, one per row.

        Returns:
            A scalar Tensor with the loss value.
        """
        ...
    def reshape(self, new_shape: Tuple[int, ...]) -> "Tensor":
        """Reshape the Tensor (tracked by autograd).

        Args:
            shape: Desired shape as a list of ints.

        Returns:
            A new Tensor with the requested shape.
        """
        ...
    def transpose(self) -> "Tensor":
        """Transpose the Tensor (tracked by autograd).

        Returns:
            A new Tensor with axes swapped.
        """
        ...
    def t(self) -> "Tensor":
        """Shorthand for ``transpose()``.

        Returns:
            A new transposed Tensor.
        """
        ...

    @staticmethod
    def zeros(*shape: int, requires_grad: bool = False, **kwargs: Any) -> "Tensor":
        """Create a zero-filled Tensor.

        Args:
            *shape: Dimension sizes.
            requires_grad: Whether to track gradients.

        Returns:
            A new Tensor.
        """
        ...
    @staticmethod
    def ones(*shape: int, requires_grad: bool = False, **kwargs: Any) -> "Tensor":
        """Create a ones-filled Tensor.

        Args:
            *shape: Dimension sizes.
            requires_grad: Whether to track gradients.

        Returns:
            A new Tensor.
        """
        ...
    @staticmethod
    def randn(*shape: int, requires_grad: bool = False, **kwargs: Any) -> "Tensor":
        """Create a Tensor with standard normal random values.

        Args:
            *shape: Dimension sizes.
            requires_grad: Whether to track gradients.

        Returns:
            A new Tensor.
        """
    T: "Tensor"
    def absolute(self) -> "Tensor":
        """
        Alias of `abs` (the name used by Array/Vector).
        """
        ...
    def all(self) -> bool:
        """
        All elements nonzero.
        """
        ...
    def any(self) -> bool:
        """
        Any element nonzero.
        """
        ...
    def argmax(self, axis: Optional[int] = None, dim: Optional[int] = None, keepdims: bool = False) -> int:
        """
        Index of maximum value along axis.
        `axis=` (numpy) and `dim=` (torch) are accepted aliases.
        """
        ...
    def argmin(self, axis: Optional[int] = None, dim: Optional[int] = None, keepdims: bool = False) -> int:
        """
        Index of minimum value along axis.
        `axis=` (numpy) and `dim=` (torch) are accepted aliases.
        """
        ...
    def bce_with_logits_loss(self, target: Any, reduction: str = "mean") -> "Tensor":
        """
        Torch-style alias of `binary_cross_entropy_with_logits`.
        """
        ...
    def binary_cross_entropy_with_logits(self, target: Any, reduction: str = "mean") -> "Tensor":
        """
        Binary Cross-Entropy with logits (differentiable, fused sigmoid — fully
        numerically stable even for saturating logits).
        """
        ...
    def cholesky(self) -> 'Array':
        """
        Cholesky decomposition of a positive-definite symmetric matrix.
        """
        ...
    def clamp_max(self, max: float) -> Any:
        """
        Clamp values to maximum.
        """
        ...
    def clamp_min(self, min: float) -> Any:
        """
        Clamp values to minimum.
        """
        ...
    def clone_tensor(self) -> "Tensor":
        """
        Deep clone of tensor data and graph
        """
        ...
    def cos(self) -> "Tensor":
        """
        Element-wise cosine with autograd support.
        """
        ...
    def cholesky(self) -> "Array" | "Tensor":
        """
        Cholesky factor of a positive-definite matrix (differentiable).
        """
        ...
    def det(self) -> float | "Tensor":
        """
        Determinant of a square matrix (differentiable).
        """
        ...
    def detach(self) -> "Tensor":
        """
        Detach from computation graph (no gradient tracking)
        """
        ...
    def eigh(self) -> tuple:
        """
        Eigenvalues/eigenvectors of a symmetric matrix.
        """
        ...
    def flatten(self) -> "Tensor":
        """
        Flatten to 1D (zero-copy view for contiguous input). Returns a Tensor.
        """
        ...
    def fmod(self, divisor: Any) -> Any:
        """
        Elementwise remainder (fmod).
        """
        ...
    @staticmethod
    def from_array(arr: Any, requires_grad: bool) -> Any:
        """
        Internal wrapper to instantiate Tensor with an existing array safely
        """
        ...
    def inv(self) -> "Array" | "Tensor":
        """
        Matrix inverse (releases the GIL while computing).
        """
        ...
    def kl_div(self, target: Any, reduction: str = "batchmean") -> "Tensor":
        """
        Kullback–Leibler divergence (differentiable). `self` holds log-probs
        of q; `target` holds probs of p. loss element = p * (log p - log q).
        """
        ...
    def l1_loss(self, target: Any, reduction: str = "mean") -> "Tensor":
        """
        Torch-style alias of `mae_loss`.
        """
        ...
    def log2(self) -> "Tensor":
        """
        Element-wise base-2 logarithm.
        """
        ...
    def logical_and(self, other: Any) -> "Tensor":
        """
        Logical AND (elementwise, treats nonzero as true).
        """
        ...
    def logical_not(self) -> "Tensor":
        """
        Logical NOT (elementwise).
        """
        ...
    def logical_or(self, other: Any) -> "Tensor":
        """
        Logical OR (elementwise).
        """
        ...
    def neg(self) -> "Tensor":
        """
        Negate all elements.
        """
        ...
    def nll_loss(self, labels: Any, ignore_index: int = ..., weight: Optional[Any] = None, reduction: str = "mean") -> Any:
        """
        Negative log-likelihood on log-probabilities (differentiable).
        `labels` are integer class indices, one per row.
        """
        ...
    def nonzero(self) -> "VectorInt":
        """
        Flat indices of the non-zero elements, as a `VectorInt`.
        """
        ...
    def norm(self) -> float | "Tensor":
        """
        L2 norm of the flattened elements.
        """
        ...
    def norm_frobenius(self) -> float | "Tensor":
        """
        Frobenius norm: sqrt of the sum of squares of all elements.
        """
        ...
    def pop_std_dev(self) -> float:
        """
        Population standard deviation of all elements.
        """
        ...
    def pop_variance(self) -> float:
        """
        Population variance of all elements.
        """
        ...
    def pow(self, exp: int) -> "Tensor":
        """
        Elementwise power with a scalar exponent (same as `**`).
        """
        ...
    def qr(self, mode: str = "reduced") -> Tuple['Array', 'Array']:
        """
        QR decomposition; `mode` is "reduced" (default) or "complete".
        """
        ...
    def recip(self) -> "Tensor":
        """
        Alias of `reciprocal`.
        """
        ...
    def reciprocal(self) -> "Tensor":
        """
        Alias of `recip` (the name used by Array/Vector).
        """
        ...
    def remainder(self, divisor: Any) -> Any:
        """
        Elementwise remainder (alias for fmod).
        """
        ...
    def rsqrt(self) -> "Tensor":
        """
        Reciprocal square root (1/sqrt(x)).
        """
        ...
    def sign(self) -> "Tensor":
        """
        Sign of each element (-1, 0, 1).
        """
        ...
    def signum(self) -> "Tensor":
        """
        Alias of `sign`.
        """
        ...
    def sin(self) -> "Tensor":
        """
        Element-wise sine with autograd support.
        """
        ...
    def slogdet(self) -> Tuple[float, float | "Tensor"]:
        """
        Sign and natural log of the absolute value of the determinant.
        """
        ...
    def smooth_l1_loss(self, target: Any, beta: float = 1.0, reduction: str = "mean") -> "Tensor":
        """
        Torch-style alias of `huber_loss` (beta plays delta's role).
        """
        ...
    def solve(self, b: Any) -> "Array" | Vector | "Tensor":
        """
        Solve the linear system Ax = b for x.
        """
        ...
    def std(self, axis: Optional[int] = None, dim: Optional[int] = None, keepdims: bool = False) -> float:
        """
        Alias of `std_dev` (numpy-style name).
        """
        ...
    def svd(self, full_matrices: bool = False, compute_uv: bool = True) -> Tuple['Array', Vector, 'Array'] | Vector:
        """
        Singular value decomposition.
        """
        ...
    def topk(self, k: int, largest: bool = True) -> tuple:
        """
        Top-k elements. Returns (values_vector, indices). Torch default: largest=True.
        """
        ...
    def trace(self) -> float | "Tensor":
        """
        Trace of a square matrix (sum of diagonal elements).
        """
        ...
    def unique(self) -> "Tensor":
        """
        Unique elements (sorted).
        """
        ...
    def var(self, axis: Optional[int] = None, dim: Optional[int] = None, keepdims: bool = False) -> float:
        """
        Alias of `variance` (numpy-style name).
        """
        ...
        ...

class SGD:
    """Stochastic Gradient Descent optimizer (momentum, Nesterov, L2 weight decay)."""
    lr: float
    momentum: float
    weight_decay: float
    nesterov: bool
    def __init__(self, params: List[Tensor], lr: float, momentum: float = 0.0, weight_decay: float = 0.0, nesterov: bool = False) -> None:
        """Create an SGD optimizer for the given parameters."""
        ...
    def step(self) -> None:
        """Apply one optimization step (update parameters in-place)."""
        ...
    def zero_grad(self) -> None:
        """Reset all parameter gradients to None."""
        ...

class Adam:
    """Adam optimizer (optional L2 weight decay)."""
    lr: float
    weight_decay: float
    def __init__(self, params: List[Tensor], lr: float = 0.001, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8, weight_decay: float = 0.0, betas: Optional[Tuple[float, float]] = None) -> None:
        """Create an Adam optimizer for the given parameters."""
        ...
    def step(self) -> None:
        """Apply one optimization step (update parameters in-place)."""
        ...
    def zero_grad(self) -> None:
        """Reset all parameter gradients to None."""
        ...

class AdamW:
    """Adam with decoupled weight decay."""
    lr: float
    weight_decay: float
    def __init__(self, params: List[Tensor], lr: float = 0.001, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8, weight_decay: float = 0.01, betas: Optional[Tuple[float, float]] = None) -> None: ...
    def step(self) -> None: ...
    def zero_grad(self) -> None: ...

class StepLR:
    """Multiply the learning rate by gamma every step_size epochs."""
    last_epoch: int
    def __init__(self, optimizer: Any, step_size: int, gamma: float = 0.1) -> None: ...
    def step(self) -> None: ...
    def get_last_lr(self) -> List[float]: ...

class ExponentialLR:
    """Multiply the learning rate by gamma every epoch."""
    last_epoch: int
    def __init__(self, optimizer: Any, gamma: float) -> None: ...
    def step(self) -> None: ...
    def get_last_lr(self) -> List[float]: ...

class CosineAnnealingLR:
    """Cosine annealing from the starting learning rate to eta_min over t_max epochs."""
    last_epoch: int
    def __init__(self, optimizer: Any, t_max: int, eta_min: float = 0.0) -> None: ...
    def step(self) -> None: ...
    def get_last_lr(self) -> List[float]: ...

def clip_grad_norm_(params: List[Tensor], max_norm: float, norm_type: float = 2.0) -> float:
    """Scale gradients in place so their combined norm is at most max_norm; returns the norm before clipping."""
    ...

def clip_grad_value_(params: List[Tensor], clip_value: float) -> None:
    """Clamp every gradient element to [-clip_value, clip_value] in place."""
    ...

class LazyArray:
    """Deferred execution pipeline for fused array operations."""
    @staticmethod
    def open(path: str) -> "LazyArray":
        """Open a CSV file for lazy processing.

        Args:
            path: Path to a CSV file.

        Returns:
            A LazyArray for deferred computation.
        """
        ...
    @staticmethod
    def open_bin(path: str, rows: int, cols: int) -> "LazyArray":
        """Open a binary file for lazy processing.

        Args:
            path: Path to a binary file.
            rows: Number of rows.
            cols: Number of columns.

        Returns:
            A LazyArray for deferred computation.
        """
        ...
    def peek(self) -> List[int]:
        """Return the shape without loading data.

        Returns:
            A list of [rows, cols].
        """
        ...
    def sin(self) -> "LazyArray": ...
    def cos(self) -> "LazyArray": ...
    def exp(self) -> "LazyArray": ...
    def sigmoid(self) -> "LazyArray": ...
    def add(self, val: float) -> "LazyArray": ...
    def mul(self, val: float) -> "LazyArray": ...
    def abs(self) -> "LazyArray": ...
    def pow(self, val: float) -> "LazyArray": ...
    def execute(self) -> Array:
        """Execute the pipeline and return the result as an Array.

        Returns:
            The computed Array.
        """
        ...
    def load(self) -> Array:
        """Load all data into memory as an Array.

        Returns:
            The loaded Array.
        """
        ...
    def load_rows(self, start: int, end: int) -> Array:
        """Load rows ``[start, end)`` into memory.

        Args:
            start: First row index (inclusive).
            end: Last row index (exclusive).

        Returns:
            An Array with the selected rows.
        """
        ...
    def chunks(self, chunk_size: int) -> Iterator[Array]:
        """Iterate over the data in chunks of ``chunk_size`` rows.

        Args:
            chunk_size: Number of rows per chunk.

        Returns:
            An iterator yielding Array chunks.
        """
        ...
    def sum(self) -> float:
        """Sum all elements into a scalar Tensor (tracked by autograd).

        Returns:
            A scalar Tensor.
        """
        ...

class ChunkIterator:
    """Iterator yielding Array chunks."""
    def __iter__(self) -> "ChunkIterator": ...
    def __next__(self) -> Optional[Array]: ...

class MmapArray:
    """Memory-mapped array for processing datasets larger than RAM."""
    @staticmethod
    def mmap(path: str, rows: int, cols: int) -> "MmapArray":
        """Memory-map a binary file.

        Args:
            path: Path to a binary file.
            rows: Number of rows.
            cols: Number of columns.

        Returns:
            A MmapArray.
        """
        ...
    @property
    def shape(self) -> Tuple[int, int]:
        """Shape of the memory-mapped array."""
        ...
    def load_all(self) -> Array:
        """Load the entire file into an in-memory Array.

        Returns:
            The loaded Array.
        """
        ...
    def get_element(self, r: int, c: int) -> float:
        """Read a single element at row ``r``, column ``c``.

        Args:
            r: Row index.
            c: Column index.

        Returns:
            The float value at (r, c).
        """
        ...
    def chunks(self, chunk_size: int) -> Iterator[Array]:
        """Iterate over the data in chunks of ``chunk_size`` rows.

        Args:
            chunk_size: Number of rows per chunk.

        Returns:
            An iterator yielding Array chunks.
        """
    def get_row(self, i: Any) -> List[float]: ...
    is_f32: Any
    def load_rows(self, start: int, end: Any) -> Array: ...
    @staticmethod
    def open(path: str) -> 'LazyArray':
        """
        Open a `.rmath` or `.npy` file with memory mapping — shape and dtype
        come from the file header (no rows/cols needed). Raw `.bin` files
        still need `MmapArray.mmap(path, rows, cols)`.
        """
        ...
        ...

class MmapChunkIterator:
    """Iterator yielding Array chunks from a memory-mapped file."""
    def __iter__(self) -> "MmapChunkIterator": ...
    def __next__(self) -> Optional[Array]: ...

# Functional API
def arange(start: float, stop: float, step: float) -> Array:
    """Create a 1D Array from ``start`` to ``stop`` by ``step``."""
    ...
def zeros(*shape: int) -> Array:
    """Create a zero-filled Array."""
    ...
def ones(*shape: int) -> Array:
    """Create a ones-filled Array."""
    ...
def column_stack(arrays: Sequence[Union[Array, Vector]]) -> Array:
    """Put 1-D and 2-D arrays side by side; a 1-D input becomes one column."""
    ...
def randn(*shape: int, seed: Optional[int] = None) -> Array:
    """Create an Array with standard normal random values."""
    ...
def rand_uniform(*shape: int, seed: Optional[int] = None) -> Array:
    """Create an Array with uniform random values in [0, 1)."""
    ...
def rand(*shape: int, seed: Optional[int] = None) -> Array:
    """Create an Array with uniform random values in [0, 1) (alias for rand_uniform)."""
    ...
def rand_seeded(shape: Sequence[int], seed: int) -> Array:
    """Create a reproducible uniform random Array from a fixed seed."""
    ...
def randn_seeded(shape: Sequence[int], seed: int) -> Array:
    """Create a reproducible standard normal random Array from a fixed seed."""
    ...
def uniform(low: float, high: float, *shape: int, seed: Optional[int] = None) -> Array:
    """Create an Array with uniform random values in [low, high)."""
    ...
def normal(loc: float, scale: float, *shape: int, seed: Optional[int] = None) -> Array:
    """Create an Array with normal random values from N(loc, scale^2)."""
    ...

# Submodules
linalg: Any
class ArrayBool:
    """ArrayBool (see the live module)."""
    def __init__(self, *args: Any, **kwargs: Any) -> None: ...
    def all(self, axis: Optional[int] = None) -> Any:
        """True if every entry is True; per row with `axis=1` on a 2-D mask."""
        ...
    def any(self, axis: Optional[int] = None) -> Any:
        """True if any entry is True; per row with `axis=1` on a 2-D mask."""
        ...
    def astype(self, dtype: str) -> "Array": ...
    def count(self, value: Any = None) -> Any: ...
    dtype: str
    ndim: int
    def nonzero(self, *args: Any, **kwargs: Any) -> "VectorInt": ...
    shape: tuple
    size: int
    def sum(self, *args: Any, **kwargs: Any) -> int: ...
    def to_numpy(self, *args: Any, **kwargs: Any) -> Any: ...
    def tolist(self, *args: Any, **kwargs: Any) -> list: ...
class Generator:
    """Generator (see the live module)."""
    def __init__(self, *args: Any, **kwargs: Any) -> None: ...
    def choice(self, n: int, size: Optional[int] = None, replace: bool = True) -> "VectorInt": ...
    def integers(self, low: int, high: int, n: int) -> Any: ...
    def normal(self, loc: float, scale: float, *shape: int) -> "Array": ...
    def permutation(self, n: int) -> "VectorInt": ...
    position: int
    def rand(self, *shape: int) -> "Array": ...
    def randint(self, low: int, high: int, n: int) -> Any: ...
    def randn(self, *shape: int) -> "Array": ...
    def uniform(self, low: float, high: float, *shape: int) -> "Array": ...
    def bernoulli(self, p: float, n: int) -> "VectorBool":
        """True/False values, True with probability `p`."""
        ...
    def beta(self, a: float, b: float, *shape: int) -> "Array":
        """Beta samples in [0, 1]."""
        ...
    def binomial(self, trials: int, p: float, n: int) -> "VectorInt":
        """Successes in `trials` attempts."""
        ...
    def categorical(self, weights: Union["Vector", List[float]], n: int) -> "VectorInt":
        """Indices picked in proportion to their weights."""
        ...
    def exponential(self, rate: float, *shape: int) -> "Array":
        """Waiting times between events."""
        ...
    def gamma(self, shape_k: float, scale: float, *shape: int) -> "Array":
        """Gamma samples."""
        ...
    def lognormal(self, mu: float, sigma: float, *shape: int) -> "Array":
        """Values whose logarithm is normal."""
        ...
    def multivariate_normal(self, mean: Any, cov: Any, n: int) -> "Array":
        """`n` rows of correlated normal variables."""
        ...
    def poisson(self, lam: float, n: int) -> "VectorInt":
        """Event counts with an average of `lam`."""
        ...
    def event_times(self, rate: float, until: float) -> "Vector":
        """Arrival times of events up to `until`."""
        ...
    def markov_chain(self, transition: Any, steps: int, start: int = 0) -> "VectorInt":
        """States of a Markov chain."""
        ...
    def mean_reverting(self, start: float, mean: float, speed: float, sigma: float, steps: int, paths: int = 1, dt: float = 1.0) -> "Array":
        """Series pulled back towards `mean`."""
        ...
    def price_paths(self, start: float, mu: float, sigma: float, steps: int, paths: int = 1, dt: float = 1.0 / 252.0) -> "Array":
        """Geometric Brownian motion prices."""
        ...
    def random_walk(self, steps: int, paths: int = 1, start: float = 0.0, drift: float = 0.0, volatility: float = 1.0) -> "Array":
        """Random walks, one row per path."""
        ...
    def spawn(self, n: int) -> List["Generator"]:
        """`n` new generators with their own streams, for parallel work."""
        ...
def choice(n: int, size: Optional[int] = None, replace: bool = True, seed: Optional[int] = None) -> "VectorInt":
    """
    Choice indices from 0..n (numpy semantics: replace=True default).
    """
    ...
def integers(low: int, high: int, n: int, seed: Optional[int] = None) -> Any:
    """
    Uniform integers in [low, high) → VectorInt.
    """
    ...
def is_grad_enabled() -> bool: ...
def manual_seed(seed: Optional[int]) -> Any:
    """
    torch.manual_seed / np.random.seed pattern: fixes the seed for all
    subsequent unseeded generation (parallel + reproducible).
    """
    ...
def permutation(n: int, seed: Optional[int] = None) -> "VectorInt":
    """
    Random permutation of 0..n as an index VectorInt.
    """
    ...
def randint(low: int, high: int, n: int, seed: Optional[int] = None) -> Any:
    """
    torch-style alias of `integers`.
    """
    ...
def range(start: int, stop: int, step: Any) -> Union[VectorInt, Vector]: ...
def seed(seed: Optional[int]) -> Any:
    """
    numpy-style alias of `manual_seed`.
    """
    ...
def set_grad_enabled(enabled: Any) -> None: ...
nn: Any
