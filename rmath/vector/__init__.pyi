"""
rmath.vector — high-performance parallelized element-wise math.

This module provides the `Vector` class and functional wrappers for performing 
massively parallel mathematical operations on 1D numeric data. 

Key Features:
    1. Parallel Execution: Operations on large vectors (>8,192 elements) 
       automatically use the Rayon thread pool, bypassing the Python GIL.
    2. Tiered Storage: Small vectors (<32 elements) are stored on the Rust 
       stack (Inline) for zero-allocation, L1-cache speed. Large vectors 
       use Arc-wrapped heap storage for efficient sharing.
    3. Loop Fusion: Use the `.lazy()` method to bridge into the `LazyPipeline`
       for even higher performance via loop fusion.

Example:
    >>> import rmath.vector as rv
    >>> v = rv.Vector.range(1_000_000)
    >>> result = (v.sin() * 2.0).sum()
"""

from typing import Callable, List, Sequence, Union, Tuple, Optional, Any

# ── Vector class ──────────────────────────────────────────────────────────────

class Vector:
    def atan2(self, x: "Vector") -> "Vector":
        """Element-wise atan2(self[i], x[i])."""
        ...
    def hypot(self, y: "Vector") -> "Vector":
        """Element-wise sqrt(self[i]**2 + y[i]**2)."""
        ...
    def degrees(self) -> "Vector":
        """Radians to degrees."""
        ...
    def radians(self) -> "Vector":
        """Degrees to radians."""
        ...
    def asinh(self) -> "Vector": ...
    def acosh(self) -> "Vector": ...
    def atanh(self) -> "Vector": ...
    @property
    def nbytes(self) -> int: ...
    def nonzero(self) -> "VectorInt": ...
    """A high-performance, parallelized 1D numeric container.
    
    The Vector class is optimized for linear scans and high-speed element-wise math.
    It supports standard Python operators and provides a vast library of 
    mathematical kernels.
    
    Vector objects are immutable (conceptually) in terms of their length, but
    support element-wise modification via `__setitem__` (which triggers 
    Copy-on-Write for shared heap storage).
    """

    def __init__(self, data: Union[Sequence[float], Any]) -> None:
        """Create a new Vector from a Python sequence or an RMath Array.
        
        Example:
            >>> v = rv.Vector([1.0, 2.0, 3.0])
        """
        ...

    # --- Constructors ---
    @staticmethod
    def range(start: float, stop: Optional[float] = None, step: float = 1.0) -> "Vector":
        """Create a range Vector.

        Equivalent to Python ``range()`` but returns floats.

        Args:
            start: End value (exclusive) if ``stop`` is None, else start value.
            stop: End value (exclusive). If None, ``start`` is treated as ``stop``.
            step: Step size between elements. Defaults to ``1.0``.

        Returns:
            A new Vector with evenly spaced values.

        Example:
            >>> Vector.range(5)
            Vector([0.0, 1.0, 2.0, 3.0, 4.0], dtype=float64)
            >>> Vector.range(0, 10, 2)
            Vector([0.0, 2.0, 4.0, 6.0, 8.0], dtype=float64)
        """
        ...

    @staticmethod
    def arange(start: float, stop: Optional[float] = None, step: float = 1.0) -> "Vector":
        """Alias for ``Vector.range()``.

        Args:
            start: End value (exclusive) if ``stop`` is None, else start value.
            stop: End value (exclusive). If None, ``start`` is treated as ``stop``.
            step: Step size between elements. Defaults to ``1.0``.

        Returns:
            A new Vector with evenly spaced values.
        """
        ...

    @staticmethod
    def linspace(start: float, stop: float, num: int) -> "Vector":
        """Create a Vector with evenly spaced values over a closed interval.

        Args:
            start: Start of the interval (inclusive).
            stop: End of the interval (inclusive).
            num: Number of points to generate.

        Returns:
            A new Vector of length ``num`` with values from ``start`` to ``stop``.

        Raises:
            ValueError: If ``num`` is less than 2.

        Example:
            >>> Vector.linspace(0, 1, 5)
            Vector([0.0, 0.25, 0.5, 0.75, 1.0], dtype=float64)
        """
        ...

    @staticmethod
    def zeros(n: int) -> "Vector":
        """Create a zero-filled Vector.

        Args:
            n: Length of the new vector.

        Returns:
            A new Vector of length ``n`` filled with ``0.0``.

        Example:
            >>> Vector.zeros(3)
            Vector([0.0, 0.0, 0.0], dtype=float64)
        """
        ...

    @staticmethod
    def ones(n: int) -> "Vector":
        """Create a ones-filled Vector.

        Args:
            n: Length of the new vector.

        Returns:
            A new Vector of length ``n`` filled with ``1.0``.

        Example:
            >>> Vector.ones(3)
            Vector([1.0, 1.0, 1.0], dtype=float64)
        """
        ...

    @staticmethod
    def full(n: int, val: float) -> "Vector":
        """Create a Vector filled with a constant value.

        Args:
            n: Length of the new vector.
            val: Value to fill every element with.

        Returns:
            A new Vector of length ``n`` filled with ``val``.

        Example:
            >>> Vector.full(3, 42.0)
            Vector([42.0, 42.0, 42.0], dtype=float64)
        """
        ...

    @staticmethod
    def random(n: int, seed: Optional[int] = None) -> "Vector":
        """Create a Vector of uniform random values in [0, 1).

        Args:
            n: Length of the new vector.

        Returns:
            A new Vector of length ``n`` with random values.

        Example:
            >>> len(Vector.random(5))
            5
        """
        ...

    @staticmethod
    def randn(n: int, seed: Optional[int] = None) -> "Vector":
        """Create a Vector of standard normal random values (Z ~ N(0,1)).

        Args:
            n: Length of the new vector.

        Returns:
            A new Vector of length ``n`` with normally distributed values.

        Example:
            >>> len(Vector.randn(5))
            5
        """
        ...

    @staticmethod
    def rand_seeded(n: int, seed: int) -> "Vector":
        """Create a reproducible uniform-random Vector using a fixed seed.

        Args:
            n: Length of the new vector.
            seed: Random seed for reproducibility.

        Returns:
            A new Vector of length ``n`` with deterministic random values.

        Example:
            >>> Vector.rand_seeded(3, 42)
            Vector([0.52655741, 0.54272521, 0.6364651], dtype=float64)
        """
        ...

    @staticmethod
    def sum_range(start_or_stop: Any, stop: Optional[float] = None, step: float = 1.0) -> float:
        """Closed-form arithmetic sum of a range in O(1) time without allocation.

        Args:
            start: Start value (inclusive). If ``stop`` is None, treated as end.
            stop: End value (exclusive). If None, ``start`` is treated as end.
            step: Step size between elements. Defaults to ``1.0``.

        Returns:
            The arithmetic sum of ``range(start, stop, step)``.

        Example:
            >>> Vector.sum_range(1, 101)  # sum of 1..100
            5050.0
        """
        ...

    # --- Properties ---
    @property
    def dtype(self) -> str:
        """The data type of vector elements.

        Returns:
            Always ``"float64"`` for Vector.

        Example:
            >>> v = Vector([1.0, 2.0, 3.0])
            >>> v.dtype
            'float64'
        """
        ...

    @property
    def shape(self) -> List[int]:
        """The dimensions of the vector as a list.

        Returns:
            A list with one element: ``[n]`` where ``n`` is the length.

        Example:
            >>> v = Vector([1.0, 2.0, 3.0])
            >>> v.shape
            [3]
        """
        ...

    @property
    def ndim(self) -> int:
        """The number of dimensions.

        Returns:
            Always ``1`` for Vector.

        Example:
            >>> Vector([1, 2, 3]).ndim
            1
        """
        ...

    @property
    def size(self) -> int:
        """Total number of elements in the vector.

        Returns:
            The length of the vector.

        Example:
            >>> Vector([1, 2, 3]).size
            3
        """
        ...

    # --- Protocol ---
    def __repr__(self) -> str:
        """Formal string representation.

        Returns:
            A string like ``Vector([1.0, 2.0], dtype=float64)``.

        Example:
            >>> repr(Vector([1, 2]))
            'Vector([1.0, 2.0], dtype=float64)'
        """
        ...
    def __str__(self) -> str:
        """Human-readable string (same as repr).

        Returns:
            A string like ``Vector([1.0, 2.0], dtype=float64)``.

        Example:
            >>> str(Vector([1, 2]))
            'Vector([1.0, 2.0], dtype=float64)'
        """
        ...
    def __len__(self) -> int:
        """Number of elements.

        Returns:
            The length of the vector.

        Example:
            >>> len(Vector([1, 2, 3]))
            3
        """
        ...
    def __iter__(self) -> "VectorIter":
        """Iterate over elements.

        Returns:
            A VectorIter yielding each float in order.

        Example:
            >>> [x for x in Vector([1, 2, 3])]
            [1.0, 2.0, 3.0]
        """
        ...
    def __contains__(self, key: str) -> bool:
        """Check if a value exists in the vector.

        Args:
            val: The value to search for.

        Returns:
            True if val is found, False otherwise.

        Example:
            >>> 2.0 in Vector([1, 2, 3])
            True
        """
        ...
    def __getitem__(self, key: str) -> Union[float, "Vector"]:
        """Element access by index, slice, or index list.

        Args:
            index: An int index, a slice, or a list of int indices.

        Returns:
            A float for single index, a new Vector for slice or index list.

        Raises:
            IndexError: If index is out of bounds.

        Example:
            >>> Vector([10, 20, 30])[1]
            20.0
            >>> Vector([10, 20, 30])[0:2]
            Vector([10.0, 20.0], dtype=float64)
        """
        ...
    def __setitem__(self, key: str, value: float) -> None:
        """Set element at index.

        Args:
            index: The position to modify.
            value: The new value.

        Example:
            >>> v = Vector([1, 2, 3])
            >>> v[1] = 99.0
            >>> v
            Vector([1.0, 99.0, 3.0], dtype=float64)
        """
        ...

    # --- Arithmetic Operators ---
    def __add__(self, value: Any) -> "Vector":
        """Element-wise addition.

        Args:
            other: A scalar or Vector to add element-wise.

        Returns:
            A new Vector with each element increased by other.

        Example:
            >>> Vector([1, 2]) + Vector([10, 20])
            Vector([11.0, 22.0], dtype=float64)
            >>> Vector([1, 2]) + 5.0
            Vector([6.0, 7.0], dtype=float64)
        """
        ...
    def __radd__(self, value: Any) -> "Vector":
        """Reflected element-wise addition (scalar + vector).

        Args:
            other: A scalar to add to each element.

        Returns:
            A new Vector with other added to each element.

        Example:
            >>> 5.0 + Vector([1, 2])
            Vector([6.0, 7.0], dtype=float64)
        """
        ...
    def __sub__(self, value: Any) -> "Vector":
        """Element-wise subtraction.

        Args:
            other: A scalar or Vector to subtract element-wise.

        Returns:
            A new Vector with each element decreased by other.

        Example:
            >>> Vector([10, 20]) - Vector([1, 2])
            Vector([9.0, 18.0], dtype=float64)
        """
        ...
    def __rsub__(self, value: Any) -> "Vector":
        """Reflected element-wise subtraction (scalar - vector).

        Args:
            other: The scalar to subtract each element from.

        Returns:
            A new Vector where each element is other - self[i].

        Example:
            >>> 10.0 - Vector([1, 2])
            Vector([9.0, 8.0], dtype=float64)
        """
        ...
    def __mul__(self, value: Any) -> "Vector":
        """Element-wise multiplication.

        Args:
            other: A scalar or Vector to multiply element-wise.

        Returns:
            A new Vector with each element multiplied by other.

        Example:
            >>> Vector([2, 3]) * Vector([4, 5])
            Vector([8.0, 15.0], dtype=float64)
            >>> Vector([2, 3]) * 10.0
            Vector([20.0, 30.0], dtype=float64)
        """
        ...
    def __rmul__(self, value: Any) -> "Vector":
        """Reflected element-wise multiplication (scalar * vector).

        Args:
            other: A scalar multiplier.

        Returns:
            A new Vector with other multiplied into each element.

        Example:
            >>> 10.0 * Vector([2, 3])
            Vector([20.0, 30.0], dtype=float64)
        """
        ...
    def __truediv__(self, value: Any) -> "Vector":
        """Element-wise division.

        Args:
            other: A scalar or Vector divisor.

        Returns:
            A new Vector with each element divided by other.

        Raises:
            ZeroDivisionError: If dividing by zero scalar.

        Example:
            >>> Vector([10, 20]) / Vector([2, 4])
            Vector([5.0, 5.0], dtype=float64)
            >>> Vector([10, 20]) / 5.0
            Vector([2.0, 4.0], dtype=float64)
        """
        ...
    def __rtruediv__(self, value: Any) -> "Vector":
        """Reflected element-wise division (scalar / vector).

        Args:
            other: The scalar dividend.

        Returns:
            A new Vector where each element is other / self[i].

        Example:
            >>> 30.0 / Vector([2, 3, 5])
            Vector([15.0, 10.0, 6.0], dtype=float64)
        """
        ...
    def __floordiv__(self, value: Any) -> "Vector":
        """Element-wise floor division.

        Args:
            other: A scalar or Vector divisor.

        Returns:
            A new Vector with each element floor-divided by other.

        Example:
            >>> Vector([7, 10]) // Vector([2, 3])
            Vector([3.0, 3.0], dtype=float64)
        """
        ...
    def __mod__(self, value: Any) -> "Vector":
        """Element-wise modulo.

        Args:
            other: A scalar or Vector modulus.

        Returns:
            A new Vector with each element modulo other.

        Example:
            >>> Vector([10, 11]) % Vector([3, 4])
            Vector([1.0, 3.0], dtype=float64)
        """
        ...
    def __pow__(self, value: Any, mod: Optional[int] = None) -> "Vector":
        """Element-wise exponentiation.

        Args:
            other: A scalar or Vector exponent.

        Returns:
            A new Vector with each element raised to the power of other.

        Example:
            >>> Vector([2, 3]) ** Vector([3, 2])
            Vector([8.0, 9.0], dtype=float64)
            >>> Vector([2, 3]) ** 2.0
            Vector([4.0, 9.0], dtype=float64)
        """
        ...
    def __neg__(self) -> "Vector":
        """Element-wise negation.

        Returns:
            A new Vector with each element negated.

        Example:
            >>> -Vector([1, -2, 3])
            Vector([-1.0, 2.0, -3.0], dtype=float64)
        """
        ...
    def __pos__(self) -> "Vector":
        """Element-wise unary plus (identity).

        Returns:
            A copy of the vector.

        Example:
            >>> +Vector([1, -2])
            Vector([1.0, -2.0], dtype=float64)
        """
        ...
    def __abs__(self) -> "Vector":
        """Element-wise absolute value.

        Returns:
            A new Vector with each element replaced by its absolute value.

        Example:
            >>> abs(Vector([-3, 4, -5]))
            Vector([3.0, 4.0, 5.0], dtype=float64)
        """
        ...

    # --- Comparison Operators (Returns list of bool) ---
    def __eq__(self, value: Any) -> List[bool]:
        """Element-wise equality check (Vector == Vector).

        Args:
            other: A Vector to compare element-wise.

        Returns:
            A list of booleans: True where elements are equal.

        Example:
            >>> Vector([1, 2, 3]) == Vector([1, 5, 3])
            [True, False, True]
        """
        ...

    # --- Functional ops (Python callbacks) ---
    def map(self, f: Callable[[float], float]) -> "Vector":
        """Apply a Python callable elementwise.

        Args:
            f: A function that takes a float and returns a float.

        Returns:
            A new Vector where each element is ``f(self[i])``.

        Note:
            Slower than native methods. Use ``sin()``, ``exp()`` etc. when available.

        Example:
            >>> Vector([1, 2, 3]).map(lambda x: x ** 2)
            Vector([1.0, 4.0, 9.0], dtype=float64)
        """
        ...

    def zip_map(self, other: Union["Vector", Sequence[float]], f: Callable[[float, float], float]) -> "Vector":
        """Pairwise binary map: ``f(a[i], b[i])``.

        Args:
            other: Another Vector or sequence of the same length.
            f: A function that takes two floats and returns a float.

        Returns:
            A new Vector where each element is ``f(self[i], other[i])``.

        Raises:
            ValueError: If lengths differ.

        Example:
            >>> Vector([1, 2, 3]).zip_map(Vector([4, 5, 6]), lambda a, b: a + b)
            Vector([5.0, 7.0, 9.0], dtype=float64)
        """
        ...

    # --- Conversion ---
    def to_list(self) -> List[float]:
        """Convert the Vector to a native Python list.

        Returns:
            A Python ``list`` of floats, copied from the Vector's internal buffer.

        Example:
            >>> Vector([1, 2, 3]).to_list()
            [1.0, 2.0, 3.0]
        """
        ...

    def tolist(self) -> List[float]:
        """Alias for ``to_list()``.

        Returns:
            A Python ``list`` of floats.
        """
        ...

    def to_numpy(self) -> Any:
        """Export to a 1D NumPy ndarray via native memcpy.

        Returns:
            A ``numpy.ndarray`` with the same data (``float64``).

        Example:
            >>> import numpy as np
            >>> np.asarray(Vector([1, 2, 3]))
            array([1., 2., 3.])
        """
        ...

    def into_array(self) -> Any:
        """Consume this Vector into an rmath Array (zero-copy for Heap storage).

        Returns:
            An ``rmath.Array`` containing the same data. The Vector is consumed.

        Example:
            >>> arr = Vector([1, 2, 3]).into_array()
            >>> arr.shape
            [3]
        """
        ...

    def __array__(self, dtype: Optional[Any] = None, copy: Optional[bool] = None) -> Any:
        """NumPy ``__array__`` protocol — lets ``np.array(vec)`` work directly.

        Args:
            dtype: Optional NumPy dtype.
            copy: If True, always copy. If False, try zero-copy.

        Returns:
            A ``numpy.ndarray``.
        """
        ...

    def lazy(self) -> Any:
        """Bridge this Vector into a zero-copy LazyPipeline for loop fusion.

        Returns:
            A ``LazyPipeline`` wrapping this Vector's data.

        Example:
            >>> v = Vector.range(100)
            >>> v.lazy().sin().cos().sum()
        """
        ...

    # --- Named Arithmetic Methods ---
    def add(self, other: Union[float, "Vector"]) -> "Vector":
        """Element-wise addition. Accepts a scalar, Vector, or Vector32.

        Args:
            other: A scalar value or another Vector to add element-wise.

        Returns:
            A new Vector where each element is ``self[i] + other[i]`` (or ``self[i] + other``).

        Raises:
            TypeError: If ``other`` is not a float, int, Vector, or Vector32.
            ValueError: If lengths differ (for Vector operands).

        Example:
            >>> Vector([1, 2]).add(Vector([3, 4]))
            Vector([4.0, 6.0], dtype=float64)
            >>> Vector([1, 2]).add(10)
            Vector([11.0, 12.0], dtype=float64)
        """
        ...
    def sub(self, other: Union[float, "Vector"]) -> "Vector":
        """Element-wise subtraction.

        Args:
            other: A scalar value or another Vector to subtract element-wise.

        Returns:
            A new Vector where each element is ``self[i] - other[i]`` (or ``self[i] - other``).

        Raises:
            TypeError: If ``other`` is not a float, int, Vector, or Vector32.
            ValueError: If lengths differ (for Vector operands).

        Example:
            >>> Vector([5, 7]).sub(Vector([1, 2]))
            Vector([4.0, 5.0], dtype=float64)
        """
        ...
    def mul(self, other: Union[float, "Vector"]) -> "Vector":
        """Element-wise multiplication.

        Args:
            other: A scalar value or another Vector to multiply element-wise.

        Returns:
            A new Vector where each element is ``self[i] * other[i]`` (or ``self[i] * other``).

        Raises:
            TypeError: If ``other`` is not a float, int, Vector, or Vector32.
            ValueError: If lengths differ (for Vector operands).

        Example:
            >>> Vector([2, 3]).mul(Vector([4, 5]))
            Vector([8.0, 15.0], dtype=float64)
        """
        ...
    def div(self, other: Union[float, "Vector"]) -> "Vector":
        """Element-wise division.

        Args:
            other: A scalar value or another Vector to divide by.

        Returns:
            A new Vector where each element is ``self[i] / other[i]`` (or ``self[i] / other``).

        Raises:
            TypeError: If ``other`` is not a float, int, Vector, or Vector32.
            ValueError: If lengths differ (for Vector operands).
            ZeroDivisionError: If a scalar divisor is zero.

        Example:
            >>> Vector([4, 6]).div(Vector([2, 3]))
            Vector([2.0, 2.0], dtype=float64)
        """
        ...
    def pow(self, exp: int) -> "Vector":
        """Element-wise exponentiation.

        Args:
            other: A scalar exponent or a Vector of per-element exponents.

        Returns:
            A new Vector where each element is ``self[i] ** other``.

        Raises:
            TypeError: If ``other`` is not a float or Vector.

        Example:
            >>> Vector([2, 3]).pow(2)
            Vector([4.0, 9.0], dtype=float64)
        """
        ...

    # --- Scalar Arithmetic Methods ---
    def add_scalar(self, s: float) -> "Vector":
        """Add a scalar to every element (releases GIL for large vectors).

        Args:
            s: The scalar value to add.

        Returns:
            A new Vector where each element is ``self[i] + s``.

        Example:
            >>> Vector([1, 2]).add_scalar(10)
            Vector([11.0, 12.0], dtype=float64)
        """
        ...
    def sub_scalar(self, s: float) -> "Vector":
        """Subtract a scalar from every element.

        Args:
            s: The scalar value to subtract.

        Returns:
            A new Vector where each element is ``self[i] - s``.

        Example:
            >>> Vector([10, 20]).sub_scalar(5)
            Vector([5.0, 15.0], dtype=float64)
        """
        ...
    def mul_scalar(self, s: float) -> "Vector":
        """Multiply every element by a scalar.

        Args:
            s: The scalar multiplier.

        Returns:
            A new Vector where each element is ``self[i] * s``.

        Example:
            >>> Vector([1, 2]).mul_scalar(3)
            Vector([3.0, 6.0], dtype=float64)
        """
        ...
    def div_scalar(self, s: float) -> "Vector":
        """Divide every element by a scalar.

        Args:
            s: The scalar divisor.

        Returns:
            A new Vector where each element is ``self[i] / s``.

        Raises:
            ZeroDivisionError: If ``s`` is zero.

        Example:
            >>> Vector([10, 20]).div_scalar(2)
            Vector([5.0, 10.0], dtype=float64)
        """
        ...
    def pow_scalar(self, exp: float) -> "Vector":
        """Raise every element to a scalar power.

        Args:
            exp: The exponent.

        Returns:
            A new Vector where each element is ``self[i] ** exp``.

        Example:
            >>> Vector([2, 3]).pow_scalar(2)
            Vector([4.0, 9.0], dtype=float64)
        """
        ...
    def clamp(self, lo: float, hi: float) -> "Vector":
        """Clamp every element to the range [lo, hi].

        Args:
            lo: Lower bound.
            hi: Upper bound.

        Returns:
            A new Vector with elements clamped to [lo, hi].

        Example:
            >>> Vector([-3, 0, 4]).clamp(-1, 2)
            Vector([-1.0, 0.0, 2.0], dtype=float64)
        """
        ...

    # --- Vector-Vector Methods ---
    def add_vec(self, other: "Vector") -> "Vector":
        """Element-wise addition with another Vector (typed, fast path).

        Args:
            other: Another Vector of the same length.

        Returns:
            A new Vector where each element is ``self[i] + other[i]``.

        Raises:
            ValueError: If lengths differ.

        Example:
            >>> Vector([1, 2]).add_vec(Vector([3, 4]))
            Vector([4.0, 6.0], dtype=float64)
        """
        ...
    def sub_vec(self, other: "Vector") -> "Vector":
        """Element-wise subtraction with another Vector (typed, fast path).

        Args:
            other: Another Vector of the same length.

        Returns:
            A new Vector where each element is ``self[i] - other[i]``.

        Raises:
            ValueError: If lengths differ.

        Example:
            >>> Vector([5, 7]).sub_vec(Vector([1, 2]))
            Vector([4.0, 5.0], dtype=float64)
        """
        ...
    def mul_vec(self, other: "Vector") -> "Vector":
        """Element-wise multiplication with another Vector (typed, fast path).

        Args:
            other: Another Vector of the same length.

        Returns:
            A new Vector where each element is ``self[i] * other[i]``.

        Raises:
            ValueError: If lengths differ.

        Example:
            >>> Vector([2, 3]).mul_vec(Vector([4, 5]))
            Vector([8.0, 15.0], dtype=float64)
        """
        ...
    def div_vec(self, other: "Vector") -> "Vector":
        """Element-wise division with another Vector (typed, fast path).

        Uses IEEE-754 semantics: 0-divisors yield inf/nan, not an error.

        Args:
            other: Another Vector of the same length.

        Returns:
            A new Vector where each element is ``self[i] / other[i]``.

        Raises:
            ValueError: If lengths differ.

        Example:
            >>> Vector([4, 6]).div_vec(Vector([2, 3]))
            Vector([2.0, 2.0], dtype=float64)
        """
        ...
    def __matmul__(self, other: "Vector") -> float: ...
    def dot(self, other: "Vector") -> float:
        """Dot product of two vectors.

        Args:
            other: Another Vector of the same length.

        Returns:
            The scalar dot product ``sum(self[i] * other[i])``.

        Raises:
            ValueError: If lengths differ.

        Example:
            >>> Vector([1, 2, 3]).dot(Vector([4, 5, 6]))
            32.0
        """
        ...

    # --- Element-wise Math ---
    def ceil(self) -> "Vector":
        """Round each element toward +infinity.

        Returns:
            A new Vector with each element rounded up.

        Example:
            >>> Vector([1.2, 2.5]).ceil()
            Vector([2.0, 3.0], dtype=float64)
        """
        ...
    def floor(self) -> "Vector":
        """Round each element toward -infinity.

        Returns:
            A new Vector with each element rounded down.

        Example:
            >>> Vector([1.7, 2.3]).floor()
            Vector([1.0, 2.0], dtype=float64)
        """
        ...
    def round(self) -> "Vector":
        """Round each element to the nearest integer.

        Returns:
            A new Vector with each element rounded.

        Example:
            >>> Vector([1.3, 2.5, 3.7]).round()
            Vector([1.0, 3.0, 4.0], dtype=float64)
        """
        ...
    def trunc(self) -> "Vector":
        """Truncate each element toward zero.

        Returns:
            A new Vector with fractional parts removed.

        Example:
            >>> Vector([-1.7, 2.3]).trunc()
            Vector([-1.0, 2.0], dtype=float64)
        """
        ...
    def fract(self) -> "Vector":
        """Return the fractional part of each element.

        Computes ``x - floor(x)``.

        Returns:
            A new Vector with only fractional parts.

        Example:
            >>> Vector([1.5, 2.7]).fract()
            Vector([0.5, 0.7], dtype=float64)
        """
        ...
    def abs(self) -> "Vector":
        """Element-wise absolute value.

        Returns:
            A new Vector with ``|self[i]|``.

        Example:
            >>> Vector([-3, 0, 4]).abs()
            Vector([3.0, 0.0, 4.0], dtype=float64)
        """
        ...
    def sqrt(self) -> "Vector":
        """Element-wise square root.

        Returns:
            A new Vector with ``sqrt(self[i])``.

        Example:
            >>> Vector([1, 4, 9]).sqrt()
            Vector([1.0, 2.0, 3.0], dtype=float64)
        """
        ...
    def cbrt(self) -> "Vector":
        """Element-wise cube root.

        Returns:
            A new Vector with ``cbrt(self[i])``.

        Example:
            >>> Vector([1, 8, 27]).cbrt()
            Vector([1.0, 2.0, 3.0], dtype=float64)
        """
        ...
    def signum(self) -> "Vector":
        """Element-wise sign: -1.0, 0.0, or 1.0.

        Returns:
            A new Vector with the sign of each element.

        Example:
            >>> Vector([-2, 0, 5]).signum()
            Vector([-1.0, 0.0, 1.0], dtype=float64)
        """
        ...
    def recip(self) -> "Vector":
        """Element-wise reciprocal: 1/x.

        Returns:
            A new Vector with ``1.0 / self[i]``.

        Example:
            >>> Vector([1, 2, 4]).recip()
            Vector([1.0, 0.5, 0.25], dtype=float64)
        """
        ...
    def sigmoid(self) -> "Vector":
        """Element-wise sigmoid: ``1 / (1 + exp(-x))``.

        Returns:
            A new Vector with sigmoid-applied values.

        Example:
            >>> Vector([0, 1, 2]).sigmoid()
            Vector([0.5, 0.73105858, 0.88079708], dtype=float64)
        """
        ...
    def clip(self, lo: float, hi: float) -> "Vector":
        """Alias for ``clamp``.

        Args:
            lo: Lower bound.
            hi: Upper bound.

        Returns:
            A new Vector with elements clamped to [lo, hi].

        Example:
            >>> Vector([-3, 0, 4]).clip(-1, 2)
            Vector([-1.0, 0.0, 2.0], dtype=float64)
        """
        ...

    # --- Trigonometric ---
    def sin(self) -> "Vector":
        """Element-wise sine.

        Returns:
            A new Vector with ``sin(self[i])`` in radians.

        Example:
            >>> Vector([0, 1, 2]).sin()
            Vector([0.0, 0.84147098, 0.90929743], dtype=float64)
        """
        ...
    def cos(self) -> "Vector":
        """Element-wise cosine.

        Returns:
            A new Vector with ``cos(self[i])`` in radians.

        Example:
            >>> Vector([0, 1, 2]).cos()
            Vector([1.0, 0.54030231, -0.41614684], dtype=float64)
        """
        ...
    def tan(self) -> "Vector":
        """Element-wise tangent.

        Returns:
            A new Vector with ``tan(self[i])`` in radians.

        Example:
            >>> Vector([0, 1]).tan()
            Vector([0.0, 1.55740772], dtype=float64)
        """
        ...
    def asin(self) -> "Vector":
        """Element-wise inverse sine (arcsin).

        Returns:
            A new Vector with ``asin(self[i])`` in radians.

        Example:
            >>> Vector([0, 0.5, 1]).asin()
            Vector([0.0, 0.52359878, 1.57079633], dtype=float64)
        """
        ...
    def acos(self) -> "Vector":
        """Element-wise inverse cosine (arccos).

        Returns:
            A new Vector with ``acos(self[i])`` in radians.

        Example:
            >>> Vector([1, 0.5, 0]).acos()
            Vector([0.0, 1.04719755, 1.57079633], dtype=float64)
        """
        ...
    def atan(self) -> "Vector":
        """Element-wise inverse tangent (arctan).

        Returns:
            A new Vector with ``atan(self[i])`` in radians.

        Example:
            >>> Vector([0, 1]).atan()
            Vector([0.0, 0.78539816], dtype=float64)
        """
        ...
    def sinh(self) -> "Vector":
        """Element-wise hyperbolic sine.

        Returns:
            A new Vector with ``sinh(self[i])``.

        Example:
            >>> Vector([0, 1]).sinh()
            Vector([0.0, 1.17520119], dtype=float64)
        """
        ...
    def cosh(self) -> "Vector":
        """Element-wise hyperbolic cosine.

        Returns:
            A new Vector with ``cosh(self[i])``.

        Example:
            >>> Vector([0, 1]).cosh()
            Vector([1.0, 1.54308063], dtype=float64)
        """
        ...
    def tanh(self) -> "Vector":
        """Element-wise hyperbolic tangent.

        Returns:
            A new Vector with ``tanh(self[i])``.

        Example:
            >>> Vector([0, 1]).tanh()
            Vector([0.0, 0.76159416], dtype=float64)
        """
        ...
    def atan2_scalar(self, x: float) -> "Vector":
        """Element-wise two-argument arctangent: ``atan2(self[i], x)``.

        Args:
            x: The x-coordinate (second argument to atan2).

        Returns:
            A new Vector with the angle in radians from the x-axis.

        Example:
            >>> Vector([0, 1]).atan2_scalar(1)
            Vector([0.0, 0.78539816], dtype=float64)
        """
        ...
    def hypot_scalar(self, y: float) -> "Vector":
        """Element-wise hypotenuse: ``sqrt(self[i]^2 + y^2)``.

        Args:
            y: The second leg of the triangle.

        Returns:
            A new Vector with hypotenuse lengths.

        Example:
            >>> Vector([0, 1]).hypot_scalar(1)
            Vector([1.0, 1.41421356], dtype=float64)
        """
        ...

    # --- Exp/Log ---
    def exp(self) -> "Vector":
        """Element-wise natural exponential: ``e^x``.

        Returns:
            A new Vector with ``exp(self[i])``.

        Example:
            >>> Vector([0, 1, 2]).exp()
            Vector([1.0, 2.71828183, 7.3890561], dtype=float64)
        """
        ...
    def exp2(self) -> "Vector":
        """Element-wise base-2 exponential: ``2^x``.

        Returns:
            A new Vector with ``2 ** self[i]``.

        Example:
            >>> Vector([0, 1, 2]).exp2()
            Vector([1.0, 2.0, 4.0], dtype=float64)
        """
        ...
    def expm1(self) -> "Vector":
        """Element-wise ``e^x - 1``, accurate for small x.

        Returns:
            A new Vector with ``exp(self[i]) - 1``.

        Example:
            >>> Vector([0, 1]).expm1()
            Vector([0.0, 1.71828183], dtype=float64)
        """
        ...
    def log(self) -> "Vector":
        """Element-wise natural logarithm (base e).

        Returns:
            A new Vector with ``ln(self[i])``.

        Example:
            >>> Vector([1, 2, 4]).log()
            Vector([0.0, 0.69314718, 1.38629436], dtype=float64)
        """
        ...
    def log2(self) -> "Vector":
        """Element-wise base-2 logarithm.

        Returns:
            A new Vector with ``log2(self[i])``.

        Example:
            >>> Vector([1, 2, 4]).log2()
            Vector([0.0, 1.0, 2.0], dtype=float64)
        """
        ...
    def log10(self) -> "Vector":
        """Element-wise base-10 logarithm.

        Returns:
            A new Vector with ``log10(self[i])``.

        Example:
            >>> Vector([1, 10, 100]).log10()
            Vector([0.0, 1.0, 2.0], dtype=float64)
        """
        ...
    def log1p(self) -> "Vector":
        """Element-wise ``ln(1 + x)``, accurate for small x.

        Returns:
            A new Vector with ``ln(1 + self[i])``.

        Example:
            >>> Vector([0, 1]).log1p()
            Vector([0.0, 0.69314718], dtype=float64)
        """
        ...

    # --- Statistics & Reductions ---
    def sum(self) -> float:
        """Sum all elements using Kahan compensated summation.

        Returns:
            The sum of all elements. Returns ``0.0`` for an empty vector.

        Example:
            >>> Vector([1, 2, 3]).sum()
            6.0
        """
        ...
    def prod(self) -> float:
        """Product of all elements.

        Returns:
            The product of all elements. Returns ``1.0`` for an empty vector.

        Example:
            >>> Vector([2, 3, 4]).prod()
            24.0
        """
        ...
    def mean(self) -> float:
        """Arithmetic mean.

        Returns:
            The average of all elements. Returns ``NaN`` for an empty vector.

        Example:
            >>> Vector([1, 2, 3, 4, 5]).mean()
            3.0
        """
        ...
    def variance(self) -> float:
        """Sample variance (Bessel's correction, n-1 divisor).

        Returns:
            The sample variance. Returns ``NaN`` for n < 2.

        Example:
            >>> Vector([1, 2, 3, 4, 5]).variance()
            2.5
        """
        ...
    def pop_variance(self) -> float:
        """Population variance (n divisor).

        Returns:
            The population variance. Returns ``NaN`` for an empty vector.

        Example:
            >>> Vector([1, 2, 3, 4, 5]).pop_variance()
            2.0
        """
        ...
    def std_dev(self) -> float:
        """Sample standard deviation (Bessel's correction).

        Returns:
            The sample standard deviation.

        Example:
            >>> round(Vector([1, 2, 3, 4, 5]).std_dev(), 2)
            1.58
        """
        ...
    def pop_std_dev(self) -> float:
        """Population standard deviation.

        Returns:
            The population standard deviation.

        Example:
            >>> round(Vector([1, 2, 3, 4, 5]).pop_std_dev(), 2)
            1.41
        """
        ...
    def median(self) -> float:
        """Median value (linear interpolation for even-length vectors).

        Returns:
            The median. Returns ``NaN`` for an empty vector.

        Example:
            >>> Vector([1, 2, 3, 4, 5]).median()
            3.0
        """
        ...
    def min(self) -> float:
        """Minimum element.

        Returns:
            The smallest value. Returns ``NaN`` for an empty vector.

        Example:
            >>> Vector([3, 1, 4, 1, 5]).min()
            1.0
        """
        ...
    def max(self) -> float:
        """Maximum element.

        Returns:
            The largest value. Returns ``NaN`` for an empty vector.

        Example:
            >>> Vector([3, 1, 4, 1, 5]).max()
            5.0
        """
        ...
    def argmin(self) -> int:
        """Index of the minimum element.

        Returns:
            The index of the smallest value. Returns -1 for an empty vector.

        Example:
            >>> Vector([3, 1, 4, 1, 5]).argmin()
            1
        """
        ...
    def argmax(self) -> int:
        """Index of the maximum element.

        Returns:
            The index of the largest value. Returns -1 for an empty vector.

        Example:
            >>> Vector([3, 1, 4, 1, 5]).argmax()
            4
        """
        ...
    def percentile(self, q: float) -> float:
        """Value at the q-th percentile (0-100, linear interpolation).

        Args:
            q: Percentile value between 0 and 100.

        Returns:
            The interpolated value at the given percentile.

        Example:
            >>> Vector([1, 2, 3, 4, 5]).percentile(50)
            3.0
        """
        ...

    def norm(self) -> float:
        """Euclidean (L2) norm: ``sqrt(sum(x^2))``.

        Returns:
            The L2 norm of the vector.

        Example:
            >>> round(Vector([1, 2, 3]).norm(), 4)
            3.7417
        """
        ...
    def norm_l1(self) -> float:
        """Manhattan (L1) norm: ``sum(|x|)``.

        Returns:
            The L1 norm of the vector.

        Example:
            >>> Vector([1, -2, 3]).norm_l1()
            6.0
        """
        ...
    def norm_inf(self) -> float:
        """Infinity (max) norm: ``max(|x|)``.

        Returns:
            The L-infinity norm of the vector.

        Example:
            >>> Vector([1, -5, 3]).norm_inf()
            5.0
        """
        ...
    def norm_lp(self, p: float) -> float:
        """General Lp norm: ``(sum(|x|^p))^(1/p)``.

        Args:
            p: The norm order (must be > 0).

        Returns:
            The Lp norm of the vector.

        Raises:
            ValueError: If ``p`` is not positive.

        Example:
            >>> round(Vector([1, 2, 3]).norm_lp(3), 4)
            3.3019
        """
        ...

    def standardize(self) -> "Vector":
        """Standardize to zero-mean, unit-variance (z-score normalization).

        Returns:
            A new Vector with ``(x - mean) / std_dev``.

        Example:
            >>> Vector([1, 2, 3]).standardize()
            Vector([-1.22474487, 0.0, 1.22474487], dtype=float64)
        """
        ...
    def softmax(self) -> "Vector":
        """Softmax transformation: ``exp(x_i - max) / sum(exp(x - max))``.

        Returns:
            A new Vector of probabilities summing to 1.0.

        Example:
            >>> Vector([1, 2, 3]).softmax()
            Vector([0.09003057, 0.24472847, 0.66524096], dtype=float64)
        """
        ...

    # --- Predicates (returns List[bool] or bool) ---
    def any(self) -> bool:
        """Return True if any element is non-zero.

        Returns:
            True if at least one element is non-zero, False otherwise.

        Example:
            >>> Vector([0, 0, 3]).any()
            True
            >>> Vector([0, 0, 0]).any()
            False
        """
        ...
    def all(self) -> bool:
        """Return True if all elements are non-zero.

        Returns:
            True if every element is non-zero, False otherwise.

        Example:
            >>> Vector([1, 2, 3]).all()
            True
            >>> Vector([1, 0, 3]).all()
            False
        """
        ...
    def isnan(self) -> List[bool]:
        """Element-wise NaN check.

        Returns:
            A list of booleans: True where the element is NaN.

        Example:
            >>> Vector([1, float('nan'), 3]).isnan()
            [False, True, False]
        """
        ...
    def isfinite(self) -> List[bool]:
        """Element-wise finiteness check (not NaN or inf).

        Returns:
            A list of booleans: True where the element is finite.

        Example:
            >>> Vector([1, float('inf'), 3]).isfinite()
            [True, False, True]
        """
        ...
    def isinf(self) -> List[bool]:
        """Element-wise infinity check.

        Returns:
            A list of booleans: True where the element is inf or -inf.

        Example:
            >>> Vector([1, float('inf'), 3]).isinf()
            [False, True, False]
        """
        ...
    def is_integer(self) -> List[bool]:
        """Element-wise check for integer values.

        Returns:
            A list of booleans: True where the element is an integer (e.g. 3.0).

        Example:
            >>> Vector([1, 2.5, 3]).is_integer()
            [True, False, True]
        """
        ...
    def is_prime(self) -> List[bool]:
        """Element-wise primality check (elements truncated to integers).

        Returns:
            A list of booleans: True where the truncated element is prime.

        Example:
            >>> Vector([2, 3, 4, 5]).is_prime()
            [True, True, False, True]
        """
        ...

    # --- Filtering and selection ---
    def gt_mask(self, threshold: float) -> "Vector":
        """Generate a mask: 1.0 where self[i] > threshold, 0.0 otherwise.

        Args:
            threshold: The threshold value.

        Returns:
            A new Vector of 1.0/0.0 mask values.

        Example:
            >>> Vector([10, 20, 30]).gt_mask(15)
            Vector([0.0, 0.0, 1.0], dtype=float64)
        """
        ...
    def lt_mask(self, threshold: float) -> "Vector":
        """Generate a mask: 1.0 where self[i] < threshold, 0.0 otherwise.

        Args:
            threshold: The threshold value.

        Returns:
            A new Vector of 1.0/0.0 mask values.

        Example:
            >>> Vector([10, 20, 30]).lt_mask(15)
            Vector([1.0, 0.0, 0.0], dtype=float64)
        """
        ...
    def eq_mask(self, value: float) -> "Vector":
        """Generate a mask: 1.0 where self[i] == value, 0.0 otherwise.

        Args:
            value: The value to match.

        Returns:
            A new Vector of 1.0/0.0 mask values.

        Example:
            >>> Vector([1, 2, 3, 2]).eq_mask(2.0)
            Vector([0.0, 1.0, 0.0, 1.0], dtype=float64)
        """
        ...
    def filter_gt(self, threshold: float) -> "Vector":
        """Return only elements greater than threshold.

        Args:
            threshold: The threshold value.

        Returns:
            A new Vector containing only elements > threshold.

        Example:
            >>> Vector([10, 20, 30, 40]).filter_gt(25)
            Vector([30.0, 40.0], dtype=float64)
        """
        ...
    def filter_lt(self, threshold: float) -> "Vector":
        """Return only elements less than threshold.

        Args:
            threshold: The threshold value.

        Returns:
            A new Vector containing only elements < threshold.

        Example:
            >>> Vector([10, 20, 30, 40]).filter_lt(25)
            Vector([10.0, 20.0], dtype=float64)
        """
        ...
    def filter_by_mask(self, mask: Union[List[bool], "Vector"]) -> "Vector":
        """Return elements where mask[i] is truthy.

        Args:
            mask: A Vector of 1.0/0.0 values or a list of bools.
                  Must have the same length as this vector.

        Returns:
            A new Vector containing only masked elements.

        Raises:
            ValueError: If mask length differs from self length.

        Example:
            >>> v = Vector([1, 2, 3, 4])
            >>> v.filter_by_mask([True, False, True, False])
            Vector([1.0, 3.0], dtype=float64)
        """
        ...
    def filter_by_masks(self, masks: List[Any]) -> "Vector":
        """Return elements where ALL mask vectors are non-zero (logical AND).

        Fuses the AND check in a single pass with no intermediate mask allocation.

        Args:
            masks: A list of Vector masks (1.0/0.0). All must have the same
                   length as this vector.

        Returns:
            A new Vector containing elements passing all masks.

        Raises:
            ValueError: If any mask length differs from self length.

        Example:
            >>> v = Vector([1, 2, 3, 4, 5])
            >>> m1 = Vector([1, 0, 1, 0, 1])
            >>> m2 = Vector([1, 1, 0, 0, 1])
            >>> v.filter_by_masks([m1, m2])
            Vector([1.0, 5.0], dtype=float64)
        """
        ...
    def filter_where(
        self,
        conditions: List[Tuple["Vector", str, float]],
        mode: str = "all",
    ) -> "Vector":
        """Fully fused conditional filter with zero mask allocations.

        Args:
            conditions: List of (vector, operator, threshold) tuples.
                Supported operators: ``"lt"``/``"<"``, ``"gt"``/``">"``,
                ``"le"``/``"<="``, ``"ge"``/``">="``, ``"eq"``/``"=="``,
                ``"ne"``/``"!="``.
            mode: ``"all"`` (AND, default) or ``"any"`` (OR).

        Returns:
            A new Vector of elements passing all/any conditions.

        Example:
            >>> data = Vector([10, 20, 30, 40, 50])
            >>> income = Vector([100, 200, 50, 300, 80])
            >>> data.filter_where([(income, "lt", 150)])
            Vector([10.0, 30.0, 50.0], dtype=float64)
        """
        ...

    @staticmethod
    def multi_filter_where(
        vectors: List["Vector"],
        conditions: List[Tuple["Vector", str, float]],
        mode: str = "all",
    ) -> List["Vector"]:
        """Filter multiple vectors by the same conditions in a single pass.

        Checks conditions once per element, then gathers from all data vectors.

        Args:
            vectors: List of data Vector objects to filter (same length).
            conditions: Same format as ``filter_where``.
            mode: ``"all"`` (AND, default) or ``"any"`` (OR).

        Returns:
            A list of filtered Vectors in the same order as input.

        Example:
            >>> a = Vector([1, 2, 3, 4, 5])
            >>> b = Vector([10, 20, 30, 40, 50])
            >>> cond = Vector([100, 200, 50, 300, 80])
            >>> Vector.multi_filter_where([a, b], [(cond, "lt", 150)])
            [Vector([1.0, 3.0, 5.0], dtype=float64), Vector([10.0, 30.0, 50.0], dtype=float64)]
        """
        ...

    def where_(self, mask: Any, other: "Vector") -> "Vector":
        """Element-wise selection: pick from self where mask is True, from other where False.

        Args:
            mask: A list of bools (same length as self).
            other: A Vector to pick from when mask is False.

        Returns:
            A new Vector with selected elements.

        Raises:
            ValueError: If mask or other length differs from self.

        Example:
            >>> a = Vector([1, 2, 3])
            >>> b = Vector([10, 20, 30])
            >>> a.where_([True, False, True], b)
            Vector([1.0, 20.0, 3.0], dtype=float64)
        """
        ...

    def filter_by_mask(self, mask: Union[List[bool], "Vector"]) -> "Vector":
        """Return elements where ``mask[i]`` is truthy.

        Parallelized via chunked filtering for large vectors (≥ 8 192 elements).
        Releases the GIL during execution.

        Args:
            mask: A ``Vector`` of 1.0/0.0 values or a Python list of bools.
                  Must have the same length as this vector.

        Example:
            >>> v = Vector([1, 2, 3, 4])
            >>> v.filter_by_mask([True, False, True, False])
            Vector([1.0, 3.0])
        """
        ...

    def filter_by_masks(self, masks: List[Any]) -> "Vector":
        """Filter elements where **all** mask vectors are non-zero (logical AND).

        Fuses the AND check in a single pass — no intermediate combined mask
        is allocated, saving O(N) memory per additional mask.
        Parallelized and GIL-releasing.

        Args:
            masks: A list of ``Vector`` masks (1.0/0.0).
                   All must have the same length as this vector.

        Example:
            >>> v = Vector([1, 2, 3, 4, 5])
            >>> m1 = Vector([1, 0, 1, 0, 1])
            >>> m2 = Vector([1, 1, 0, 0, 1])
            >>> v.filter_by_masks([m1, m2])
            Vector([1.0, 5.0])
        """
        ...

    def filter_where(
        self,
        conditions: List[Tuple["Vector", str, float]],
        mode: str = "all",
    ) -> "Vector":
        """Fully fused conditional filter — **zero mask allocations**.

        Checks conditions directly on source vectors per-element without
        materializing any intermediate mask vector.

        Args:
            conditions: List of ``(vector, operator, threshold)`` tuples.
                Supported operators: ``"lt"``/``"<"``, ``"gt"``/``">"``,
                ``"le"``/``"<="``, ``"ge"``/``">="``, ``"eq"``/``"=="``,
                ``"ne"``/``"!="``.
            mode: ``"all"`` (AND, default) or ``"any"`` (OR).

        Example:
            >>> data = Vector([10, 20, 30, 40, 50])
            >>> income = Vector([100, 200, 50, 300, 80])
            >>> data.filter_where([(income, "lt", 150)])
            Vector([10.0, 30.0, 50.0])
        """
        ...

    @staticmethod
    def multi_filter_where(
        vectors: List["Vector"],
        conditions: List[Tuple["Vector", str, float]],
        mode: str = "all",
    ) -> List["Vector"]:
        """Filter multiple vectors by the same conditions in a single pass.

        Checks conditions **once** per element, then gathers from all data
        vectors simultaneously.  Significantly faster than calling
        ``filter_where`` separately on each vector.

        Parallelized and GIL-releasing.

        Args:
            vectors: List of data ``Vector`` objects to filter (must all
                     have the same length).
            conditions: Same format as ``filter_where``.
            mode: ``"all"`` (AND, default) or ``"any"`` (OR).

        Returns:
            A list of filtered ``Vector`` objects in the same order as
            the input.

        Example:
            >>> a = Vector([1, 2, 3, 4, 5])
            >>> b = Vector([10, 20, 30, 40, 50])
            >>> cond = Vector([100, 200, 50, 300, 80])
            >>> Vector.multi_filter_where([a, b], [(cond, "lt", 150)])
            [Vector([1.0, 3.0, 5.0]), Vector([10.0, 30.0, 50.0])]
        """
        ...

    def gt_mask(self, threshold: float) -> "Vector":
        """Generate a mask: ``1.0`` where ``self[i] > threshold``, ``0.0`` otherwise.

        Use with ``filter_by_mask`` or ``filter_by_masks`` for conditional filtering.
        For zero-allocation filtering, prefer ``filter_where`` instead.

        Example:
            >>> v = Vector([10, 20, 30, 40])
            >>> v.gt_mask(25)
            Vector([0.0, 0.0, 1.0, 1.0])
        """
        ...

    def lt_mask(self, threshold: float) -> "Vector":
        """Generate a mask: ``1.0`` where ``self[i] < threshold``, ``0.0`` otherwise.

        Example:
            >>> v = Vector([10, 20, 30, 40])
            >>> v.lt_mask(25)
            Vector([1.0, 1.0, 0.0, 0.0])
        """
        ...

    def eq_mask(self, value: float) -> "Vector":
        """Generate a mask: ``1.0`` where ``self[i] == value``, ``0.0`` otherwise.

        Example:
            >>> v = Vector([1, 2, 3, 2, 1])
            >>> v.eq_mask(2.0)
            Vector([0.0, 1.0, 0.0, 1.0, 0.0])
        """
        ...

    def filter_gt(self, threshold: float) -> "Vector":
        """Return only elements greater than ``threshold``.

        Shorthand for ``v.filter_by_mask(v.gt_mask(threshold))``.

        Example:
            >>> Vector([10, 20, 30, 40]).filter_gt(25)
            Vector([30.0, 40.0])
        """
        ...

    def filter_lt(self, threshold: float) -> "Vector":
        """Return only elements less than ``threshold``.

        Shorthand for ``v.filter_by_mask(v.lt_mask(threshold))``.

        Example:
            >>> Vector([10, 20, 30, 40]).filter_lt(25)
            Vector([10.0, 20.0])
        """
        ...

    def where_(self, mask: Any, other: "Vector") -> "Vector":
        """Element-wise selection: pick from ``self`` where mask is True,
        from ``other`` where mask is False.

        Similar to ``numpy.where(mask, self, other)``.

        Args:
            mask: A list of bools (same length as ``self``).
            other: A ``Vector`` to pick from when mask is False.

        Example:
            >>> a = Vector([1, 2, 3])
            >>> b = Vector([10, 20, 30])
            >>> a.where_([True, False, True], b)
            Vector([1.0, 20.0, 3.0])
        """
        ...

    # --- Sorting & Reordering ---
    def sort(self) -> "Vector":
        """Return a new Vector with elements sorted in ascending order.

        Returns:
            A new sorted Vector.

        Example:
            >>> Vector([3, 1, 4, 1, 5]).sort()
            Vector([1.0, 1.0, 3.0, 4.0, 5.0], dtype=float64)
        """
        ...
    def sort_desc(self) -> "Vector":
        """Return a new Vector with elements sorted in descending order.

        Returns:
            A new reverse-sorted Vector.

        Example:
            >>> Vector([3, 1, 4, 1, 5]).sort_desc()
            Vector([5.0, 4.0, 3.0, 1.0, 1.0], dtype=float64)
        """
        ...
    def argsort(self) -> List[int]:
        """Return the indices that would sort this vector.

        Returns:
            A list of indices that would produce ascending order.

        Example:
            >>> Vector([3, 1, 4, 1, 5]).argsort()
            [1, 3, 0, 2, 4]
        """
        ...
    def reverse(self) -> "Vector":
        """Return a new Vector with elements in reversed order.

        Returns:
            A new Vector with reversed elements.

        Example:
            >>> Vector([1, 2, 3]).reverse()
            Vector([3.0, 2.0, 1.0], dtype=float64)
        """
        ...
    def unique(self, sorted: bool = True) -> "Vector":
        """Return a new Vector containing only unique elements (sorted).

        Returns:
            A new Vector of deduplicated, sorted values.

        Example:
            >>> Vector([1, 2, 2, 3, 3]).unique()
            Vector([1.0, 2.0, 3.0], dtype=float64)
        """
        ...

    # --- Cumulative Operations ---
    def cumsum(self) -> "Vector":
        """Cumulative sum: out[i] = sum(self[0..=i]).

        Returns:
            A new Vector of the same length with prefix sums.

        Example:
            >>> Vector([1, 2, 3]).cumsum()
            Vector([1.0, 3.0, 6.0], dtype=float64)
        """
        ...
    def cumprod(self) -> "Vector":
        """Cumulative product: out[i] = prod(self[0..=i]).

        Returns:
            A new Vector of the same length with prefix products.

        Example:
            >>> Vector([1, 2, 3]).cumprod()
            Vector([1.0, 2.0, 6.0], dtype=float64)
        """
        ...
    def diff(self) -> "Vector":
        """First-order discrete difference: out[i] = self[i+1] - self[i].

        Returns:
            A new Vector of length n-1.

        Example:
            >>> Vector([1, 3, 6]).diff()
            Vector([2.0, 3.0], dtype=float64)
        """
        ...

    # --- Shaping & Slicing ---
    def head(self, n: int) -> "Vector":
        """Return the first n elements.

        Args:
            n: Number of elements to take from the start.

        Returns:
            A new Vector of the first ``n`` elements.

        Raises:
            ValueError: If n is greater than the vector length.

        Example:
            >>> Vector([10, 20, 30, 40, 50]).head(3)
            Vector([10.0, 20.0, 30.0], dtype=float64)
        """
        ...
    def tail(self, n: int) -> "Vector":
        """Return the last n elements.

        Args:
            n: Number of elements to take from the end.

        Returns:
            A new Vector of the last ``n`` elements.

        Raises:
            ValueError: If n is greater than the vector length.

        Example:
            >>> Vector([10, 20, 30, 40, 50]).tail(3)
            Vector([30.0, 40.0, 50.0], dtype=float64)
        """
        ...
    def chunks(self, chunk_size: int) -> List["Vector"]:
        """Split into a list of sub-vectors of size chunk_size.

        Args:
            chunk_size: Maximum size of each chunk. Last chunk may be smaller.

        Returns:
            A list of Vector chunks.

        Example:
            >>> Vector.range(5).chunks(2)
            [Vector([0.0, 1.0]), Vector([2.0, 3.0]), Vector([4.0])]
        """
        ...
    def append(self, val: float) -> "Vector":
        """Return a new Vector with val added at the end.

        Args:
            val: The value to append.

        Returns:
            A new Vector of length n+1.

        Example:
            >>> Vector([1, 2]).append(3)
            Vector([1.0, 2.0, 3.0], dtype=float64)
        """
        ...
    def extend(self, other: "Vector") -> "Vector":
        """Return a new Vector by concatenating other at the end.

        Args:
            other: Another Vector to concatenate.

        Returns:
            A new Vector containing self followed by other.

        Example:
            >>> Vector([1, 2]).extend(Vector([3, 4]))
            Vector([1.0, 2.0, 3.0, 4.0], dtype=float64)
        """
        ...

    # --- Specialized Math ---
    def lerp_scalar(self, other: float, t: float) -> "Vector":
        """Element-wise linear interpolation: ``self[i] + t * (other - self[i])``.

        Args:
            other: The target value to interpolate toward.
            t: Interpolation factor (0.0 = self, 1.0 = other).

        Returns:
            A new Vector with interpolated values.

        Example:
            >>> Vector([0, 1, 2]).lerp_scalar(10, 0.5)
            Vector([5.0, 5.5, 6.0], dtype=float64)
        """
        ...

    def abs_(self) -> None:
        """
        In-place element-wise absolute value.
        
        Examples:
            >>> from rmath import Vector
            >>> v = Vector([-1, 2, -3])
            >>> v.abs_(); v
            Vector([1.0, 2.0, 3.0], dtype=float64)
        """
        ...
    def absolute(self) -> "Vector":
        """
        Alias of `abs`.
        """
        ...
    def add_(self, other: Any) -> 'Tensor':
        """
        In-place addition. Accepts a float, Vector, or Vector32.
        
        Examples:
            >>> from rmath import Vector
            >>> v = Vector([1, 2, 3])
            >>> v.add_(10); v
            Vector([11.0, 12.0, 13.0], dtype=float64)
        """
        ...
    def add_scalar_(self, s: Any) -> None:
        """
        In-place addition of a scalar.
        
        Examples:
            >>> from rmath import Vector
            >>> v = Vector([1, 2, 3])
            >>> v.add_scalar_(10); v
            Vector([11.0, 12.0, 13.0], dtype=float64)
        """
        ...
    def astype(self, dtype: Any) -> "Vector":
        """
        Cast vector to a different dtype.
        
        Supported dtypes: `"float64"`, `"float32"`, `"int64"`, `"int32"`, `"bool"`.
        
        Examples:
            >>> from rmath import Vector
            >>> Vector([1, 2]).astype("float32").dtype
            'float32'
            >>> Vector([0.0, 2.0]).astype("bool").dtype
            'bool'
        """
        ...
    def clamp_(self, min: float, max: float) -> None:
        """
        In-place clamp elements to [min, max].
        
        Examples:
            >>> from rmath import Vector
            >>> v = Vector([-3, 0, 4])
            >>> v.clamp_(-1, 2); v
            Vector([-1.0, 0.0, 2.0], dtype=float64)
        """
        ...
    def clone(self) -> "Vector":
        """
        Return a shallow/COW clone of this Vector (PyTorch alias).
        """
        ...
    def copy(self) -> "Vector":
        """
        Return a shallow/COW clone of this Vector.
        """
        ...
    def copy_to_vec(self) -> List[float]:
        """
        Internal: copy data to Vec (for benchmarking).
        """
        ...
    def cos_(self) -> None:
        """
        In-place element-wise cosine.
        
        Examples:
            >>> from rmath import Vector
            >>> v = Vector([0, 1, 2])
            >>> v.cos_(); v
            Vector([1.0, 0.54030231, -0.41614684], dtype=float64)
        """
        ...
    def cumulative_product(self) -> "Vector":
        """
        Alias of `cumprod()`.
        """
        ...
    def cumulative_sum(self) -> "Vector":
        """
        Alias of `cumsum()`.
        """
        ...
    def div_(self, other: Any) -> 'Tensor':
        """
        In-place division. Accepts a float, Vector, or Vector32. Raises `ZeroDivisionError` on zero divisor.
        
        Examples:
            >>> from rmath import Vector
            >>> v = Vector([10, 20, 30])
            >>> v.div_(2); v
            Vector([5.0, 10.0, 15.0], dtype=float64)
        """
        ...
    def div_scalar_(self, s: Any) -> None:
        """
        In-place division by a scalar. Raises `ZeroDivisionError` on zero divisor.
        
        Examples:
            >>> from rmath import Vector
            >>> v = Vector([10, 20, 30])
            >>> v.div_scalar_(2); v
            Vector([5.0, 10.0, 15.0], dtype=float64)
        """
        ...
    def exp_(self) -> None:
        """
        In-place element-wise natural exponential: e^x.
        
        Examples:
            >>> from rmath import Vector
            >>> v = Vector([0, 1, 2])
            >>> v.exp_(); v
            Vector([1.0, 2.71828183, 7.3890561], dtype=float64)
        """
        ...
    def floordiv(self, other: Any) -> "Vector":
        """
        Floor division (alias of `__floordiv__`).
        """
        ...
    @staticmethod
    def from_buffer(buffer: Any) -> 'Vector32':
        """
        Create a Vector from any buffer-protocol compliant Python object.
        """
        ...
    @staticmethod
    def from_numpy(arr: Any) -> 'Array':
        """
        Create a Vector directly from a NumPy ndarray without Python iteration.
        """
        ...
    def is_negative(self) -> "VectorBool":
        """
        Returns a boolean mask: `True` if element is negative.
        """
        ...
    def is_positive(self) -> "VectorBool":
        """
        Returns a boolean mask: `True` if element is positive.
        """
        ...
    def is_zero(self) -> "VectorBool":
        """
        Returns a boolean mask: `True` if element is zero.
        """
        ...
    def modulo(self, other: Any) -> "Vector":
        """
        Modulo (alias of `__mod__`).
        """
        ...
    def mul_(self, other: Any) -> 'Tensor':
        """
        In-place multiplication. Accepts a float, Vector, or Vector32.
        
        Examples:
            >>> from rmath import Vector
            >>> v = Vector([1, 2, 3])
            >>> v.mul_(2); v
            Vector([2.0, 4.0, 6.0], dtype=float64)
        """
        ...
    def mul_scalar_(self, s: Any) -> None:
        """
        In-place multiplication by a scalar.
        
        Examples:
            >>> from rmath import Vector
            >>> v = Vector([1, 2, 3])
            >>> v.mul_scalar_(2); v
            Vector([2.0, 4.0, 6.0], dtype=float64)
        """
        ...
    def reciprocal(self) -> "Vector":
        """
        Alias of `recip`.
        """
        ...
    def searchsorted(self, values: Any) -> Any:
        """
        Binary search insertion indices for `values` in this sorted vector
        (np.searchsorted semantics, side='left').
        Adaptive: per-query binary search for small q, sort+merge for large q.
        
        Examples:
            >>> Vector([1, 3, 5]).searchsorted([2, 4, 5])
            [1, 2, 2]
        """
        ...
    def sign(self) -> "Vector":
        """
        Alias of `signum`.
        """
        ...
    def sin_(self) -> None:
        """
        In-place element-wise sine.
        
        Examples:
            >>> from rmath import Vector
            >>> v = Vector([0, 1, 2])
            >>> v.sin_(); v
            Vector([0.0, 0.84147098, 0.90929743], dtype=float64)
        """
        ...
    def sqrt_(self) -> None:
        """
        In-place element-wise square root.
        
        Examples:
            >>> from rmath import Vector
            >>> v = Vector([1, 4, 9])
            >>> v.sqrt_(); v
            Vector([1.0, 2.0, 3.0], dtype=float64)
        """
        ...
    def std(self) -> float:
        """
        Alias of `std_dev`.
        """
        ...
    def sub_(self, other: Any) -> 'Tensor':
        """
        In-place subtraction. Accepts a float, Vector, or Vector32.
        
        Examples:
            >>> from rmath import Vector
            >>> v = Vector([10, 20, 30])
            >>> v.sub_(5); v
            Vector([5.0, 15.0, 25.0], dtype=float64)
        """
        ...
    def sub_scalar_(self, s: Any) -> None:
        """
        In-place subtraction of a scalar.
        
        Examples:
            >>> from rmath import Vector
            >>> v = Vector([10, 20, 30])
            >>> v.sub_scalar_(5); v
            Vector([5.0, 15.0, 25.0], dtype=float64)
        """
        ...
    def to_f32(self) -> "Vector32":
        """
        Convert to float32 (Vector32). Data is narrowed with possible precision loss.
        
        Examples:
            >>> from rmath import Vector
            >>> v = Vector([1.5, 2.5]).to_f32()
            >>> v.dtype
            'float32'
        """
        ...
    def to_f64(self) -> "Vector":
        """
        Convert to float64 (identity conversion for Vector).
        
        Examples:
            >>> from rmath import Vector
            >>> v = Vector([1.5, 2.5]).to_f64()
            >>> v.dtype
            'float64'
        """
        ...
    def topk(self, k: int, largest: bool = True) -> tuple:
        """
        Return the k largest (or smallest) elements and their indices.
        """
        ...
    def var(self) -> float:
        """
        Alias of `variance`.
        """
        ...
    def vmax(self) -> float:
        """
        Alias of `max()`.
        """
        ...
    def vmin(self) -> float:
        """
        Alias of `min()`.
        """
        ...
    def vsum(self) -> float:
        """
        Alias of `sum()`.
        """
        ...
class VectorIter:
    """An iterator over Vector elements."""
    def __next__(self) -> float:
        """Return the next element.

        Returns:
            The next float in the iteration.

        Raises:
            StopIteration: When all elements have been yielded.
        """
        ...
    def __iter__(self) -> "VectorIter":
        """Return self as an iterator.

        Returns:
            This VectorIter instance.

        Example:
            >>> it = iter(Vector([1, 2, 3]))
            >>> next(it)
            1.0
        """
        ...

class VectorInt:
    @property
    def nbytes(self) -> int: ...
    """High-performance 64-bit signed integer vector with tiered inline/heap storage."""

    def __init__(self, data: Any = None) -> None:
        """Create a VectorInt from a list, sequence, or another vector.

        Args:
            data: Initial data (list of ints, VectorInt, etc.). Empty if None.

        Example:
            >>> VectorInt([1, 2, 3])
            VectorInt([1, 2, 3], dtype=int64)
        """
        ...

    @property
    def dtype(self) -> str:
        """Data type string (``'int64'``)."""
        ...
    @property
    def shape(self) -> List[int]:
        """Shape of the vector as a list."""
        ...
    @property
    def size(self) -> int:
        """Number of elements."""
        ...
    @property
    def ndim(self) -> int:
        """Number of dimensions (always 1)."""
        ...

    @staticmethod
    def zeros(n: int) -> "VectorInt":
        """Create a zero-filled VectorInt.

        Args:
            n: Length of the new vector.

        Returns:
            A new VectorInt of length n filled with 0.
        """
        ...

    @staticmethod
    def ones(n: int) -> "VectorInt":
        """Create a ones-filled VectorInt.

        Args:
            n: Length of the new vector.

        Returns:
            A new VectorInt of length n filled with 1.
        """
        ...

    @staticmethod
    def full(n: int, val: int) -> "VectorInt":
        """Create a VectorInt filled with a constant value.

        Args:
            n: Length of the new vector.
            val: Value to fill every element with.

        Returns:
            A new VectorInt of length n filled with val.
        """
        ...

    @staticmethod
    def range(start: Any, stop: Any = None, step: Any = None) -> "VectorInt":
        """Create a range VectorInt.

        Args:
            start: End value (exclusive) if stop is None, else start value.
            stop: End value (exclusive). If None, start is treated as stop.
            step: Step size. Defaults to 1.

        Returns:
            A new VectorInt with evenly spaced values.
        """
        ...

    @staticmethod
    def arange(start: Any, stop: Any = None, step: Any = None) -> "VectorInt":
        """Alias for ``range()``.

        Args:
            start: End value (exclusive) if stop is None, else start value.
            stop: End value (exclusive). If None, start is treated as stop.
            step: Step size. Defaults to 1.

        Returns:
            A new VectorInt with evenly spaced values.
        """
        ...

    def to_f64(self) -> Vector:
        """Convert to float64 Vector.

        Returns:
            A new Vector with f64 values.
        """
        ...

    def to_f32(self) -> Vector32:
        """Convert to float32 Vector32.

        Returns:
            A new Vector32 with f32 values.
        """
        ...

    def astype(self, dtype: Any) -> Any:
        """Cast to a different dtype.

        Args:
            dtype: ``'int64'``, ``'float64'``, or ``'float32'``.

        Returns:
            A new vector of the requested type.
        """
        ...

    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...
    def __str__(self) -> str: ...
    def __getitem__(self, key: Any) -> Any: ...
    def __add__(self, value: Any) -> Any: ...
    def __radd__(self, value: Any) -> Any: ...
    def __sub__(self, value: Any) -> Any: ...
    def __rsub__(self, value: Any) -> Any: ...
    def __mul__(self, value: Any) -> Any: ...
    def __rmul__(self, value: Any) -> Any: ...
    def __truediv__(self, value: Any) -> Any: ...
    def __rtruediv__(self, value: Any) -> Any: ...
    def __floordiv__(self, value: Any) -> Any: ...
    def __rfloordiv__(self, value: Any) -> Any: ...
    def __mod__(self, value: Any) -> Any: ...
    def __rmod__(self, value: Any) -> Any: ...
    def __pow__(self, value: Any, mod: Optional[int] = None) -> Any: ...
    def __neg__(self) -> "VectorInt": ...
    def __pos__(self) -> "VectorInt": ...
    def __abs__(self) -> "VectorInt": ...
    def __and__(self, value: Any) -> Any: ...
    def __or__(self, value: Any) -> Any: ...
    def __xor__(self, value: Any) -> Any: ...
    def __lshift__(self, value: Any) -> Any: ...
    def __rshift__(self, value: Any) -> Any: ...
    def __invert__(self) -> "VectorInt": ...

    def add(self, other: Any) -> Any:
        """Element-wise addition."""
        ...
    def sub(self, other: Any) -> Any:
        """Element-wise subtraction."""
        ...
    def mul(self, other: Any) -> Any:
        """Element-wise multiplication."""
        ...
    def div(self, other: Any) -> Any:
        """True division (returns float Vector)."""
        ...
    def floordiv(self, other: Any) -> Any:
        """Floor division (returns VectorInt)."""
        ...
    def modulo(self, other: Any) -> Any:
        """Modulo operation."""
        ...

    def add_(self, other: Any) -> "VectorInt":
        """In-place addition."""
        ...
    def sub_(self, other: Any) -> "VectorInt":
        """In-place subtraction."""
        ...
    def mul_(self, other: Any) -> "VectorInt":
        """In-place multiplication."""
        ...
    def div_(self, other: Any) -> "VectorInt":
        """In-place floor division."""
        ...

    def sum(self) -> int:
        """Sum of all elements."""
        ...
    def prod(self) -> int:
        """Product of all elements."""
        ...
    def min(self) -> int:
        """Minimum element."""
        ...
    def max(self) -> int:
        """Maximum element."""
        ...
    def argmin(self) -> int:
        """Index of the minimum element."""
        ...
    def argmax(self) -> int:
        """Index of the maximum element."""
        ...

    def sort(self) -> "VectorInt":
        """Return a new sorted VectorInt."""
        ...
    def sort_desc(self) -> "VectorInt":
        """Return a new reverse-sorted VectorInt."""
        ...
    def argsort(self) -> List[int]:
        """Return the indices that would sort this vector."""
        ...
    def reverse(self) -> "VectorInt":
        """Return a new reversed VectorInt."""
        ...

    def any(self) -> bool:
        """True if any element is non-zero."""
        ...
    def all(self) -> bool:
        """True if all elements are non-zero."""
        ...
    def is_zero(self) -> List[bool]:
        """Element-wise zero check."""
        ...
    def is_positive(self) -> List[bool]:
        """Element-wise positive check."""
        ...
    def is_negative(self) -> List[bool]:
        """Element-wise negative check."""
        ...

    def map(self, f: Any) -> "VectorInt":
        """Apply a Python callable elementwise."""
        ...
    def zip_map(self, other: "VectorInt", f: Any) -> "VectorInt":
        """Pairwise binary map."""
        ...
    def cumulative_sum(self) -> "VectorInt":
        """Cumulative sum."""
        ...
    def cumulative_product(self) -> "VectorInt":
        """Cumulative product."""
        ...

    def cumsum(self) -> "VectorInt":
        """Cumulative sum (alias)."""
        ...
    def cumprod(self) -> "VectorInt":
        """Cumulative product (alias)."""
        ...

    def diff(self, n: int = 1) -> "VectorInt":
        """Compute the n-th discrete difference.

        Args:
            n: Number of times to apply differencing.

        Returns:
            A new VectorInt with the differences.
        """
        ...

    def dot(self, other: "VectorInt") -> int:
        """Integer dot product.

        Args:
            other: Another VectorInt of the same length.

        Returns:
            The sum of element-wise products.
        """
        ...

    def head(self, n: int) -> "VectorInt":
        """Return the first n elements.

        Args:
            n: Number of elements from the start.

        Returns:
            A new VectorInt of the first n elements.
        """
        ...

    def tail(self, n: int) -> "VectorInt":
        """Return the last n elements.

        Args:
            n: Number of elements from the end.

        Returns:
            A new VectorInt of the last n elements.
        """
        ...

    def unique(self) -> "VectorInt":
        """Return sorted unique values."""
        ...

    def topk(self, k: int) -> Tuple["VectorInt", List[int]]:
        """Return the top-k largest values and their indices.

        Args:
            k: Number of elements to return.

        Returns:
            A tuple (values VectorInt, indices list).
        """
        ...

    def eq_mask(self, val: int) -> List[bool]:
        """Element-wise equality mask."""
        ...
    def gt_mask(self, val: int) -> List[bool]:
        """Element-wise greater-than mask."""
        ...
    def lt_mask(self, val: int) -> List[bool]:
        """Element-wise less-than mask."""
        ...

    def filter_gt(self, val: int) -> "VectorInt":
        """Return elements greater than val."""
        ...
    def filter_lt(self, val: int) -> "VectorInt":
        """Return elements less than val."""
        ...
    def filter_by_mask(self, mask: List[bool]) -> "VectorInt":
        """Return elements where mask is True."""
        ...
    def where_(self, mask: Any, other: "VectorInt") -> "VectorInt":
        """Element-wise conditional: self where mask, else other."""
        ...

    def is_prime(self) -> List[bool]:
        """Element-wise primality check."""
        ...
    def is_integer(self) -> List[bool]:
        """Always True for integer vectors."""
        ...
    def isfinite(self) -> List[bool]:
        """Always True for integer vectors."""
        ...
    def isinf(self) -> List[bool]:
        """Always False for integer vectors."""
        ...
    def isnan(self) -> List[bool]:
        """Always False for integer vectors."""
        ...

    # ── Math / Trig (promote to Vector f64) ─────────────────────────────────

    def sin(self) -> "Vector":
        """Element-wise sine. Returns Vector (f64).

        Example:
            >>> VectorInt([0, 1, 2]).sin()
            Vector([0.0, 0.8414709848078965, 0.9092974268256817], dtype=float64)
        """
        ...
    def cos(self) -> "Vector":
        """Element-wise cosine. Returns Vector (f64).

        Example:
            >>> VectorInt([0, 1, 2]).cos()
            Vector([1.0, 0.5403023058681399, -0.4161468365471424], dtype=float64)
        """
        ...
    def tan(self) -> "Vector":
        """Element-wise tangent. Returns Vector (f64).

        Example:
            >>> VectorInt([0, 1]).tan()
            Vector([0.0, 1.5574077246549023], dtype=float64)
        """
        ...
    def asin(self) -> "Vector":
        """Element-wise inverse sine. Returns Vector (f64).

        Example:
            >>> VectorInt([0, 1]).asin()
            Vector([0.0, 1.5707963267948966], dtype=float64)
        """
        ...
    def acos(self) -> "Vector":
        """Element-wise inverse cosine. Returns Vector (f64).

        Example:
            >>> VectorInt([1]).acos()
            Vector([0.0], dtype=float64)
        """
        ...
    def atan(self) -> "Vector":
        """Element-wise inverse tangent. Returns Vector (f64).

        Example:
            >>> VectorInt([0, 1]).atan()
            Vector([0.0, 0.7853981633974483], dtype=float64)
        """
        ...
    def sinh(self) -> "Vector":
        """Element-wise hyperbolic sine. Returns Vector (f64).

        Example:
            >>> VectorInt([0, 1]).sinh()
            Vector([0.0, 1.1752011936438014], dtype=float64)
        """
        ...
    def cosh(self) -> "Vector":
        """Element-wise hyperbolic cosine. Returns Vector (f64).

        Example:
            >>> VectorInt([0, 1]).cosh()
            Vector([1.0, 1.5430806348152437], dtype=float64)
        """
        ...
    def tanh(self) -> "Vector":
        """Element-wise hyperbolic tangent. Returns Vector (f64).

        Example:
            >>> VectorInt([0, 1]).tanh()
            Vector([0.0, 0.7615941559557649], dtype=float64)
        """
        ...
    def exp(self) -> "Vector":
        """Element-wise natural exponential e^x. Returns Vector (f64).

        Example:
            >>> VectorInt([0, 1, 2]).exp()
            Vector([1.0, 2.7182818284589283, 7.38905609893065], dtype=float64)
        """
        ...
    def exp2(self) -> "Vector":
        """Element-wise base-2 exponential 2^x. Returns Vector (f64).

        Example:
            >>> VectorInt([0, 1, 2]).exp2()
            Vector([1.0, 2.0, 4.0], dtype=float64)
        """
        ...
    def expm1(self) -> "Vector":
        """Element-wise e^x - 1 (accurate near x=0). Returns Vector (f64).

        Example:
            >>> VectorInt([0, 1]).expm1()
            Vector([0.0, 1.7182818284590453], dtype=float64)
        """
        ...
    def log(self) -> "Vector":
        """Element-wise natural logarithm ln(x). Returns Vector (f64).

        Example:
            >>> VectorInt([1, 2, 3]).log()
            Vector([0.0, 0.6931471805599453, 1.0986122886681098], dtype=float64)
        """
        ...
    def log2(self) -> "Vector":
        """Element-wise base-2 logarithm. Returns Vector (f64).

        Example:
            >>> VectorInt([1, 2, 4]).log2()
            Vector([0.0, 1.0, 2.0], dtype=float64)
        """
        ...
    def log10(self) -> "Vector":
        """Element-wise base-10 logarithm. Returns Vector (f64).

        Example:
            >>> VectorInt([1, 10, 100]).log10()
            Vector([0.0, 1.0, 2.0], dtype=float64)
        """
        ...
    def log1p(self) -> "Vector":
        """Element-wise ln(1 + x) (accurate near x=0). Returns Vector (f64).

        Example:
            >>> VectorInt([0, 1]).log1p()
            Vector([0.0, 0.6931471805599453], dtype=float64)
        """
        ...
    def sqrt(self) -> "Vector":
        """Element-wise square root. Returns Vector (f64).

        Example:
            >>> VectorInt([0, 1, 4, 9]).sqrt()
            Vector([0.0, 1.0, 2.0, 3.0], dtype=float64)
        """
        ...
    def cbrt(self) -> "Vector":
        """Element-wise cube root. Returns Vector (f64).

        Example:
            >>> VectorInt([1, 8, 27]).cbrt()
            Vector([1.0, 2.0, 3.0], dtype=float64)
        """
        ...
    def abs(self) -> "Vector":
        """Element-wise absolute value. Returns Vector (f64).

        Example:
            >>> VectorInt([-3, -1, 0, 2]).abs()
            Vector([3.0, 1.0, 0.0, 2.0], dtype=float64)
        """
        ...
    def ceil(self) -> "Vector":
        """Element-wise ceiling. Returns Vector (f64).

        Example:
            >>> VectorInt([1, 2]).ceil()
            Vector([1.0, 2.0], dtype=float64)
        """
        ...
    def floor(self) -> "Vector":
        """Element-wise floor. Returns Vector (f64).

        Example:
            >>> VectorInt([1, 2]).floor()
            Vector([1.0, 2.0], dtype=float64)
        """
        ...
    def round(self) -> "Vector":
        """Element-wise rounding. Returns Vector (f64).

        Example:
            >>> VectorInt([1, 2]).round()
            Vector([1.0, 2.0], dtype=float64)
        """
        ...
    def trunc(self) -> "Vector":
        """Element-wise truncation toward zero. Returns Vector (f64).

        Example:
            >>> VectorInt([1, 2]).trunc()
            Vector([1.0, 2.0], dtype=float64)
        """
        ...
    def fract(self) -> "Vector":
        """Element-wise fractional part. Returns Vector (f64).

        Example:
            >>> VectorInt([1, 2]).fract()
            Vector([0.0, 0.0], dtype=float64)
        """
        ...
    def signum(self) -> "Vector":
        """Element-wise signum (-1, 0, or +1). Returns Vector (f64).

        Example:
            >>> VectorInt([-5, 0, 5]).signum()
            Vector([-1.0, 0.0, 1.0], dtype=float64)
        """
        ...
    def recip(self) -> "Vector":
        """Element-wise reciprocal 1/x. Returns Vector (f64).

        Example:
            >>> VectorInt([1, 2, 4]).recip()
            Vector([1.0, 0.5, 0.25], dtype=float64)
        """
        ...
    def sigmoid(self) -> "Vector":
        """Element-wise sigmoid 1/(1+e^-x). Returns Vector (f64).

        Example:
            >>> VectorInt([0]).sigmoid()
            Vector([0.5], dtype=float64)
        """
        ...

    def __iter__(self) -> Any: ...
    def __contains__(self, key: str) -> bool: ...
    def __setitem__(self, key: Any, value: Any) -> None: ...
    def __array__(self, dtype: Any = None, copy: Any = None) -> Any: ...
    def to_numpy(self) -> Any: ...

    def copy(self) -> "VectorInt":
        """Return a copy of this vector."""
        ...
    def to_list(self) -> List[int]:
        """Convert to a Python list of ints."""
        ...
    def tolist(self) -> List[int]:
        """Alias for ``to_list()``."""
        ...

    def abs_(self) -> None: ...
    def add_scalar(self, s: Any) -> 'Vector': ...
    def add_scalar_(self, s: Any) -> None: ...
    def add_vec(self, other: Any) -> "VectorInt": ...
    def append(self, val: Any) -> 'Vector':
        """
        Append a single value, returning a new VectorInt.
        """
        ...
    def atan2_scalar(self, x: Any) -> 'Array': ...
    def chunks(self, chunk_size: Any) -> Iterator[Array]:
        """
        Split into chunks of size `chunk_size`.  Last chunk may be smaller.
        """
        ...
    def clamp(self, lo: float, hi: float) -> "Vector": ...
    def clamp_(self, min: float, max: float) -> None: ...
    def clip(self, lo: float, hi: float) -> "Vector": ...
    def clone(self) -> "VectorInt":
        """
        Return a shallow/COW clone of this VectorInt (PyTorch alias).
        """
        ...
    def copy_to_vec(self) -> List[float]:
        """
        Copy underlying data to a plain Vec<i64> (useful for benchmarking / interop).
        """
        ...
    def div_scalar(self, s: Any) -> 'Vector':
        """
        True division by a scalar — promotes to float64 `Vector`.
        """
        ...
    def div_scalar_(self, s: Any) -> None: ...
    def div_vec(self, other: Any) -> "Vector":
        """
        True division by a vector — promotes to float64 `Vector`.
        """
        ...
    def extend(self, other: Any) -> 'Vector':
        """
        Concatenate another VectorInt, returning a new VectorInt.
        """
        ...
    def filter_by_masks(self, masks: Any) -> 'Vector':
        """
        Keep elements where ALL mask lists are true at that index.
        Each mask may be a VectorBool, numpy bool array, or list of bools.
        """
        ...
    def filter_where(self, conditions: Any, mode: str = "all") -> 'Vector':
        """
        Fully-fused conditional filter — no intermediate mask allocations.
        
        Each condition is `(VectorInt, operator_str, threshold_i64)`.
        Supported operators: "lt" (<), "gt" (>), "le" (<=), "ge" (>=), "eq" (==), "ne" (!=).
        `mode`: "all" (AND — default) or "any" (OR).
        """
        ...
    @staticmethod
    def from_buffer(buffer: Any) -> 'Vector32':
        """
        Create a VectorInt from any buffer-protocol compliant Python object.
        """
        ...
    @staticmethod
    def from_numpy(arr: Any) -> 'Array':
        """
        Create a VectorInt directly from a NumPy ndarray without Python iteration.
        """
        ...
    def hypot_scalar(self, y: Any) -> 'Vector': ...
    def into_array(self) -> "Array":
        """
        Consume this VectorInt into an Array (promoted to float64).
        
        After this call, the VectorInt becomes empty (shape [0]).
        """
        ...
    def lazy(self) -> Any:
        """
        Return a LazyPipeline over this vector's data (promoted to f64 for pipeline compatibility).
        """
        ...
    def lerp_scalar(self, other: Any, t: Any) -> 'Array': ...
    def mul_scalar(self, s: Any) -> 'Vector': ...
    def mul_scalar_(self, s: Any) -> None: ...
    def mul_vec(self, other: Any) -> "VectorInt": ...
    @staticmethod
    def multi_filter_where(vectors: Any, conditions: Any, mode: str = "all") -> List['Vector']:
        """
        Filter multiple vectors simultaneously by conditions.
        
        `vectors` – list of data vectors to filter (all same length).
        `conditions` – list of `(condition_vector, operator, threshold)` tuples.
        `mode` – "all" (AND) or "any" (OR) across conditions.
        
        Returns a list of filtered vectors, one per input vector.
        """
        ...
    def pow(self, exp: int) -> "VectorInt": ...
    def pow_scalar(self, exp: int) -> "VectorInt":
        """
        Element-wise integer power `x ** exp` (non-negative exponent).
        """
        ...
    def searchsorted(self, values: Any) -> Any:
        """
        Binary search insertion indices for `values` in this sorted vector
        (np.searchsorted semantics, side='left').
        Adaptive: per-query binary search for small q, sort+merge for large q.
        """
        ...
    def softmax(self) -> "Vector":
        """
        Softmax via float64 promotion.
        """
        ...
    def standardize(self) -> "Vector":
        """
        Standardize (zero-mean, unit-variance) via float64 promotion.
        """
        ...
    def sub_scalar(self, s: Any) -> 'Vector': ...
    def sub_scalar_(self, s: Any) -> None: ...
    def sub_vec(self, other: Any) -> "VectorInt": ...
    @staticmethod
    def sum_range(start_or_stop: Any, stop: Optional[int] = None, step: float = 1.0) -> float:
        """
        Arithmetic sum of a range [start, stop) with `step`.
        Matches `VectorInt.sum_range(stop)` or `VectorInt.sum_range(start, stop, step)`.
        """
        ...
    def vmax(self) -> float: ...
    def vmin(self) -> float: ...
    def vsum(self) -> int: ...
class ComplexVector:
    """A high-performance container for complex-valued signals (f64 + i*f64).
    
    Ideal for FFTs and digital signal processing. Import from ``rmath.vector``.
    """
    def __init__(self, real: Sequence[float], imag: Sequence[float]) -> None:
        """Create a ComplexVector from real and imaginary parts.

        Args:
            real: Real parts of the complex numbers.
            imag: Imaginary parts of the complex numbers (must be same length as real).

        Raises:
            ValueError: If real and imag have different lengths.

        Example:
            >>> from rmath.vector import ComplexVector
            >>> cv = ComplexVector([1, 3], [2, 4])
            >>> cv.to_mags()
            Vector([2.23606798, 5.0], dtype=float64)
        """
        ...
    def to_mags(self) -> Vector:
        """Calculate the magnitude (modulus) of each element.

        Returns:
            A Vector of magnitudes: ``sqrt(real^2 + imag^2)``.

        Example:
            >>> from rmath.vector import ComplexVector
            >>> ComplexVector([3, 0], [4, 5]).to_mags()
            Vector([5.0, 5.0], dtype=float64)
        """
        ...
    def to_phases(self) -> Vector:
        """Calculate the phase angle (argument) of each element.

        Returns:
            A Vector of angles in radians: ``atan2(imag, real)``.

        Example:
            >>> from rmath.vector import ComplexVector
            >>> ComplexVector([1, 0], [0, 1]).to_phases()
            Vector([0.0, 1.57079633], dtype=float64)
        """
        ...
    def mask_inplace(self, mask: List[bool]) -> None:
        """Apply a boolean mask in-place (zeroes out elements where mask is False).

        Args:
            mask: A list of booleans (same length as the ComplexVector).

        Example:
            >>> from rmath.vector import ComplexVector
            >>> cv = ComplexVector([1, 2, 3], [4, 5, 6])
            >>> cv.mask_inplace([True, False, True])
            >>> cv.to_mags()
            Vector([4.12310563, 0.0, 6.70820393], dtype=float64)
        """
        ...
    def __len__(self) -> int:
        """Number of complex elements.

        Returns:
            The length of the ComplexVector.

        Example:
            >>> from rmath.vector import ComplexVector
            >>> len(ComplexVector([1, 2], [3, 4]))
            2
        """
        ...

# ── Functional API (Functional Wrappers) ─────────────────────────────────────

def rand(n: int, seed: Optional[int] = None) -> Vector:
    """Create a Vector of n uniform random values in [0, 1).

    Args:
        n: Length of the new vector.

    Returns:
        A new Vector of length n with random values.
    """
    ...
def randn(n: int, seed: Optional[int] = None) -> Vector:
    """Create a Vector of n standard normal random values (Z ~ N(0,1)).

    Args:
        n: Length of the new vector.

    Returns:
        A new Vector of length n with normally distributed values.
    """
    ...
def rand_seeded(n: int, seed: int) -> Vector:
    """Create a reproducible uniform-random Vector using a fixed seed.

    Args:
        n: Length of the new vector.
        seed: Random seed for reproducibility.

    Returns:
        A new Vector of length n with deterministic random values.
    """
    ...
def randn_seeded(n: int, seed: int) -> Vector:
    """Create a reproducible standard-normal Vector using a fixed seed.

    Args:
        n: Length of the new vector.
        seed: Random seed for reproducibility.

    Returns:
        A new Vector of length n with deterministic normal values.
    """
    ...

def linspace(start: float, stop: float, num: int) -> Vector:
    """Create a Vector with evenly spaced values over a closed interval.

    Args:
        start: Start of the interval (inclusive).
        stop: End of the interval (inclusive).
        num: Number of points to generate.

    Returns:
        A new Vector of length num.

    Raises:
        ValueError: If num is less than 2.
    """
    ...
def arange(start: Any, stop: Any = None, step: Any = None) -> Union[VectorInt, Vector]:
    """Create a range Vector or VectorInt with auto-dtype detection.

    If all arguments are integers, returns VectorInt. If any is float, returns Vector.

    Args:
        start: End value (exclusive) if stop is None, else start value.
        stop: End value (exclusive). If None, start is treated as stop.
        step: Step size between elements. Defaults to 1.

    Returns:
        A new VectorInt or Vector with evenly spaced values.
    """
    ...
def range(start: Any, stop: Any = None, step: Any = None) -> Union[VectorInt, Vector]:
    """Alias for ``arange()`` with auto-dtype detection.

    If all arguments are integers, returns VectorInt. If any is float, returns Vector.

    Args:
        start: End value (exclusive) if stop is None, else start value.
        stop: End value (exclusive). If None, start is treated as stop.
        step: Step size between elements. Defaults to 1.

    Returns:
        A new VectorInt or Vector with evenly spaced values.
    """
    ...
def sum_range(start_or_stop: Any, stop: Optional[float] = None, step: float = 1.0) -> float:
    """Closed-form arithmetic sum of a range in O(1) time without allocation.

    Args:
        start: Start value (inclusive). If stop is None, treated as end.
        stop: End value (exclusive). If None, start is treated as end.
        step: Step size between elements. Defaults to 1.0.

    Returns:
        The arithmetic sum of range(start, stop, step).

    Example:
        >>> sum_range(1, 101)  # sum of 1..100
        5050.0
    """
    ...

def zeros(n: int, dtype: Optional[str] = None) -> Union[VectorInt, Vector]:
    """Create a zero-filled Vector or VectorInt.

    Args:
        n: Length of the new vector.
        dtype: If ``"int64"`` or ``"int"``, returns VectorInt. Default (None) returns Vector.

    Returns:
        A new Vector or VectorInt of length n filled with zeros.
    """
    ...
def ones(n: int, dtype: Optional[str] = None) -> Union[VectorInt, Vector]:
    """Create a ones-filled Vector or VectorInt.

    Args:
        n: Length of the new vector.
        dtype: If ``"int64"`` or ``"int"``, returns VectorInt. Default (None) returns Vector.

    Returns:
        A new Vector or VectorInt of length n filled with ones.
    """
    ...
def full(n: int, val: Any) -> Union[VectorInt, Vector]:
    """Create a Vector or VectorInt filled with a constant value.

    If val is an integer, returns VectorInt. If val is a float, returns Vector.

    Args:
        n: Length of the new vector.
        val: Value to fill every element with.

    Returns:
        A new Vector or VectorInt of length n filled with val.
    """
    ...
def from_numpy(arr: Any) -> Vector:
    """Create a Vector directly from a NumPy ndarray without Python iteration.

    Args:
        arr: A NumPy ndarray with any numeric dtype.

    Returns:
        A new Vector with the array data (copied).
    """
    ...
def sort(v: Vector) -> Vector:
    """Return a new Vector sorted in ascending order.

    Args:
        v: The input Vector.

    Returns:
        A new sorted Vector.
    """
    ...
def argsort(v: Vector) -> List[int]:
    """Return the indices that would sort the vector in ascending order.

    Args:
        v: The input Vector.

    Returns:
        A list of indices that would produce ascending order.
    """
    ...
def unique(v: Vector, sorted: bool = True) -> Vector:
    """Return unique elements from the vector.

    Args:
        v: The input Vector.
        sorted: If True (default), return sorted unique values.

    Returns:
        A new Vector of deduplicated values.
    """
    ...
def topk(v: Vector, k: int, largest: bool = True) -> Tuple[Vector, List[int]]:
    """Return the k largest (or smallest) elements and their indices.

    Args:
        v: The input Vector.
        k: Number of elements to return.
        largest: If True (default), return largest; if False, return smallest.

    Returns:
        A tuple of (values Vector, indices list).

    Raises:
        ValueError: If k is greater than the vector length.
    """
    ...

def sin(v: Vector) -> Vector:
    """Element-wise sine."""
    ...
def cos(v: Vector) -> Vector:
    """Element-wise cosine."""
    ...
def tan(v: Vector) -> Vector:
    """Element-wise tangent."""
    ...
def asin(v: Vector) -> Vector:
    """Element-wise inverse sine (arcsin)."""
    ...
def acos(v: Vector) -> Vector:
    """Element-wise inverse cosine (arccos)."""
    ...
def atan(v: Vector) -> Vector:
    """Element-wise inverse tangent (arctan)."""
    ...
def sinh(v: Vector) -> Vector:
    """Element-wise hyperbolic sine."""
    ...
def cosh(v: Vector) -> Vector:
    """Element-wise hyperbolic cosine."""
    ...
def tanh(v: Vector) -> Vector:
    """Element-wise hyperbolic tangent."""
    ...
def exp(v: Vector) -> Vector:
    """Element-wise natural exponential: e^x."""
    ...
def exp2(v: Vector) -> Vector:
    """Element-wise base-2 exponential: 2^x."""
    ...
def expm1(v: Vector) -> Vector:
    """Element-wise e^x - 1, accurate for small x."""
    ...
def log(v: Vector) -> Vector:
    """Element-wise natural logarithm (base e)."""
    ...
def log2(v: Vector) -> Vector:
    """Element-wise base-2 logarithm."""
    ...
def log10(v: Vector) -> Vector:
    """Element-wise base-10 logarithm."""
    ...
def log1p(v: Vector) -> Vector:
    """Element-wise ln(1 + x), accurate for small x."""
    ...
def sqrt(v: Vector) -> Vector:
    """Element-wise square root."""
    ...
def cbrt(v: Vector) -> Vector:
    """Element-wise cube root."""
    ...
def abs(v: Vector) -> Vector:
    """Element-wise absolute value."""
    ...
def ceil(v: Vector) -> Vector:
    """Element-wise ceiling (round toward +inf)."""
    ...
def floor(v: Vector) -> Vector:
    """Element-wise floor (round toward -inf)."""
    ...
def round(v: Vector) -> Vector:
    """Element-wise rounding to nearest integer."""
    ...
def trunc(v: Vector) -> Vector:
    """Element-wise truncation toward zero."""
    ...
def fract(v: Vector) -> Vector:
    """Element-wise fractional part: x - floor(x)."""
    ...
def signum(v: Vector) -> Vector:
    """Element-wise signum: -1, 0, or +1."""
    ...
def recip(v: Vector) -> Vector:
    """Element-wise reciprocal: 1/x."""
    ...

def vsum(v: Vector) -> float:
    """Sum all elements using Kahan compensated summation.

    Args:
        v: The input Vector.

    Returns:
        The sum of all elements.
    """
    ...
def prod(v: Vector) -> float:
    """Product of all elements.

    Args:
        v: The input Vector.

    Returns:
        The product of all elements.
    """
    ...
def mean(v: Vector) -> float:
    """Arithmetic mean.

    Args:
        v: The input Vector.

    Returns:
        The average of all elements.

    Raises:
        ValueError: If the vector is empty.
    """
    ...
def variance(v: Vector) -> float:
    """Sample variance (Bessel's correction, n-1 divisor).

    Args:
        v: The input Vector.

    Returns:
        The sample variance.
    """
    ...
def pop_variance(v: Vector) -> float:
    """Population variance (n divisor).

    Args:
        v: The input Vector.

    Returns:
        The population variance.
    """
    ...
def std_dev(v: Vector) -> float:
    """Sample standard deviation.

    Args:
        v: The input Vector.

    Returns:
        The sample standard deviation.
    """
    ...
def pop_std_dev(v: Vector) -> float:
    """Population standard deviation.

    Args:
        v: The input Vector.

    Returns:
        The population standard deviation.
    """
    ...
def median(v: Vector) -> float:
    """Median value.

    Args:
        v: The input Vector.

    Returns:
        The median. Returns NaN for empty vectors.
    """
    ...
def percentile(v: Vector, q: float) -> float:
    """Value at the q-th percentile (0-100, linear interpolation).

    Args:
        v: The input Vector.
        q: Percentile value between 0 and 100.

    Returns:
        The interpolated value at the given percentile.
    """
    ...
def vmin(v: Vector) -> float:
    """Minimum element.

    Args:
        v: The input Vector.

    Returns:
        The smallest value.
    """
    ...
def vmax(v: Vector) -> float:
    """Maximum element.

    Args:
        v: The input Vector.

    Returns:
        The largest value.
    """
    ...
def argmin(v: Vector) -> int:
    """Index of the minimum element.

    Args:
        v: The input Vector.

    Returns:
        The index of the smallest value. Returns -1 for empty vectors.
    """
    ...
def argmax(v: Vector) -> int:
    """Index of the maximum element.

    Args:
        v: The input Vector.

    Returns:
        The index of the largest value. Returns -1 for empty vectors.
    """
    ...
def norm(v: Vector) -> float:
    """Euclidean (L2) norm: sqrt(sum(x^2)).

    Args:
        v: The input Vector.

    Returns:
        The L2 norm.
    """
    ...
def norm_l1(v: Vector) -> float:
    """Manhattan (L1) norm: sum(|x|).

    Args:
        v: The input Vector.

    Returns:
        The L1 norm.
    """
    ...
def norm_inf(v: Vector) -> float:
    """Infinity (max) norm: max(|x|).

    Args:
        v: The input Vector.

    Returns:
        The L-infinity norm.
    """
    ...
def norm_lp(v: Vector, p: float) -> float:
    """General Lp norm: (sum(|x|^p))^(1/p).

    Args:
        v: The input Vector.
        p: The norm order (must be > 0).

    Returns:
        The Lp norm.

    Raises:
        ValueError: If p is not positive.
    """
    ...
def dot(v1: Vector, v2: Vector) -> float:
    """Dot product of two vectors.

    Args:
        v1: First Vector.
        v2: Second Vector (same length as v1).

    Returns:
        The scalar dot product.

    Raises:
        ValueError: If lengths differ.
    """
    ...

def add_scalar(v: Vector, s: float) -> Vector:
    """Add a scalar to every element.

    Args:
        v: The input Vector.
        s: The scalar value to add.

    Returns:
        A new Vector where each element is v[i] + s.
    """
    ...
def sub_scalar(v: Vector, s: float) -> Vector:
    """Subtract a scalar from every element.

    Args:
        v: The input Vector.
        s: The scalar value to subtract.

    Returns:
        A new Vector where each element is v[i] - s.
    """
    ...
def mul_scalar(v: Vector, s: float) -> Vector:
    """Multiply every element by a scalar.

    Args:
        v: The input Vector.
        s: The scalar multiplier.

    Returns:
        A new Vector where each element is v[i] * s.
    """
    ...
def div_scalar(v: Vector, s: float) -> Vector:
    """Divide every element by a scalar.

    Args:
        v: The input Vector.
        s: The scalar divisor.

    Returns:
        A new Vector where each element is v[i] / s.

    Raises:
        ZeroDivisionError: If s is zero.
    """
    ...
def pow_scalar(v: Vector, e: float) -> Vector:
    """Raise every element to a scalar power.

    Args:
        v: The input Vector.
        e: The exponent.

    Returns:
        A new Vector where each element is v[i] ** e.
    """
    ...
def clamp(v: Vector, lo: float, hi: float) -> Vector:
    """Clamp every element to [lo, hi].

    Args:
        v: The input Vector.
        lo: Lower bound.
        hi: Upper bound.

    Returns:
        A new Vector with elements clamped.
    """
    ...

def add_vec(v1: Vector, v2: Vector) -> Vector:
    """Element-wise addition of two vectors.

    Args:
        v1: First Vector.
        v2: Second Vector (same length as v1).

    Returns:
        A new Vector where each element is v1[i] + v2[i].

    Raises:
        ValueError: If lengths differ.
    """
    ...
def sub_vec(v1: Vector, v2: Vector) -> Vector:
    """Element-wise subtraction of two vectors.

    Args:
        v1: First Vector.
        v2: Second Vector (same length as v1).

    Returns:
        A new Vector where each element is v1[i] - v2[i].

    Raises:
        ValueError: If lengths differ.
    """
    ...
def mul_vec(v1: Vector, v2: Vector) -> Vector:
    """Element-wise multiplication of two vectors.

    Args:
        v1: First Vector.
        v2: Second Vector (same length as v1).

    Returns:
        A new Vector where each element is v1[i] * v2[i].

    Raises:
        ValueError: If lengths differ.
    """
    ...
def div_vec(v1: Vector, v2: Vector) -> Vector:
    """Element-wise division of two vectors.

    Args:
        v1: First Vector.
        v2: Second Vector (same length as v1).

    Returns:
        A new Vector where each element is v1[i] / v2[i].

    Raises:
        ValueError: If lengths differ.
    """
    ...

def isnan(v: Vector) -> List[bool]:
    """Element-wise NaN check.

    Args:
        v: The input Vector.

    Returns:
        A list of booleans: True where the element is NaN.
    """
    ...
def isfinite(v: Vector) -> List[bool]:
    """Element-wise finiteness check (not NaN or inf).

    Args:
        v: The input Vector.

    Returns:
        A list of booleans: True where the element is finite.
    """
    ...
def isinf(v: Vector) -> List[bool]:
    """Element-wise infinity check.

    Args:
        v: The input Vector.

    Returns:
        A list of booleans: True where the element is inf or -inf.
    """
    ...
def is_integer(v: Vector) -> List[bool]:
    """Element-wise check for integer values.

    Args:
        v: The input Vector.

    Returns:
        A list of booleans: True where the element is an integer (e.g. 3.0).
    """
    ...
def is_prime(v: Vector) -> List[bool]:
    """Element-wise primality check (elements truncated to integers).

    Args:
        v: The input Vector.

    Returns:
        A list of booleans: True where the truncated element is prime.
    """
    ...


# ── Vector32 (single-precision f32) ──────────────────────────────────────────

class Vector32:
    def atan2(self, x: "Vector32") -> "Vector32":
        """Element-wise atan2(self[i], x[i])."""
        ...
    def hypot(self, y: "Vector32") -> "Vector32":
        """Element-wise sqrt(self[i]**2 + y[i]**2)."""
        ...
    def degrees(self) -> "Vector32":
        """Radians to degrees."""
        ...
    def radians(self) -> "Vector32":
        """Degrees to radians."""
        ...
    def asinh(self) -> "Vector32": ...
    def acosh(self) -> "Vector32": ...
    def atanh(self) -> "Vector32": ...
    @property
    def nbytes(self) -> int: ...
    def nonzero(self) -> "VectorInt": ...
    """Single-precision (float32) high-performance 1D numeric container.

    Identical API surface to ``Vector`` (float64), using IEEE-754 single
    precision (f32) internally.  Delivers approximately **2× memory savings**
    and **1.5–2× throughput** for throughput-bound workloads in exchange for
    ~7 decimal digits of precision instead of ~15.

    Type Promotion (NumPy-compatible):
        - ``Vector32 + Vector32``  →  ``Vector32``  (stays f32)
        - ``Vector32 + Vector``    →  ``Vector``    (upcast to f64)
        - ``Vector32 + float``     →  ``Vector32``  (scalar stays f32)
        - ``Vector32 + int``       →  ``Vector32``

    Use ``v.astype("float32")`` to downcast a ``Vector`` and
    ``v.astype("float64")`` (or ``v.to_f64()``) to promote back.

    Example::

        >>> v = rm.Vector([1.0, 2.0, 3.0])
        >>> v32 = v.astype("float32")
        >>> v32
        Vector([1.0, 2.0, 3.0], shape=(3,), dtype=float32)
        >>> v32.median()
        2.0
        >>> v32 + v          # type promotion → Vector (f64)
        Vector([2.0, 4.0, 6.0], shape=(3,), dtype=float64)
    """

    # ── Constructors ────────────────────────────────────────────────────────
    def __init__(self, data: Union[Sequence[float], Any]) -> None:
        """Create a Vector32 from a Python list/sequence or NumPy f32 array.

        Args:
            data: A sequence of numbers or a NumPy float32 array.

        Example:
            >>> Vector32([1.0, 2.0, 3.0])
            Vector([1.0, 2.0, 3.0], dtype=float32)
        """
        ...

    @staticmethod
    def zeros(n: int) -> "Vector32":
        """Create a zero-filled Vector32.

        Args:
            n: Length of the new vector.

        Returns:
            A new Vector32 of length ``n`` filled with ``0.0``.
        """
        ...
    @staticmethod
    def ones(n: int) -> "Vector32":
        """Create a ones-filled Vector32.

        Args:
            n: Length of the new vector.

        Returns:
            A new Vector32 of length ``n`` filled with ``1.0``.
        """
        ...
    @staticmethod
    def full(n: int, val: float) -> "Vector32":
        """Create a Vector32 filled with a constant value.

        Args:
            n: Length of the new vector.
            val: Value to fill every element with.

        Returns:
            A new Vector32 of length ``n`` filled with ``val``.
        """
        ...
    @staticmethod
    def arange(start: float, stop: Optional[float] = None, step: float = 1.0) -> "Vector32":
        """Create a range Vector32 (alias for ``range_py``).

        Args:
            start: End value (exclusive) if ``stop`` is None, else start value.
            stop: End value (exclusive). If None, ``start`` is treated as ``stop``.
            step: Step size between elements. Defaults to ``1.0``.

        Returns:
            A new Vector32 with evenly spaced values.
        """
        ...
    @staticmethod
    def range_py(start: float, stop: Optional[float] = None, step: float = 1.0) -> "Vector32":
        """Create a range Vector32.

        Args:
            start: End value (exclusive) if ``stop`` is None, else start value.
            stop: End value (exclusive). If None, ``start`` is treated as ``stop``.
            step: Step size between elements. Defaults to ``1.0``.

        Returns:
            A new Vector32 with evenly spaced values.
        """
        ...
    @staticmethod
    def linspace(start: float, stop: float, num: int) -> "Vector32":
        """Create a Vector32 with evenly spaced values over a closed interval.

        Args:
            start: Start of the interval (inclusive).
            stop: End of the interval (inclusive).
            num: Number of points to generate.

        Returns:
            A new Vector32 of length ``num``.
        """
        ...
    @staticmethod
    def random(n: int, seed: Optional[int] = None) -> "Vector32":
        """Create a Vector32 of uniform random values in [0, 1).

        Args:
            n: Length of the new vector.

        Returns:
            A new Vector32 of length ``n`` with random values.
        """
        ...
    @staticmethod
    def randn(n: int, seed: Optional[int] = None) -> "Vector32":
        """Create a Vector32 of standard normal random values (Z ~ N(0,1)).

        Args:
            n: Length of the new vector.

        Returns:
            A new Vector32 of length ``n`` with normally distributed values.
        """
        ...
    @staticmethod
    def rand_seeded(n: int, seed: int) -> "Vector32":
        """Create a reproducible uniform-random Vector32 using a fixed seed.

        Args:
            n: Length of the new vector.
            seed: Random seed for reproducibility.

        Returns:
            A new Vector32 of length ``n`` with deterministic random values.
        """
        ...
    @staticmethod
    def from_numpy(arr: Any) -> "Vector32":
        """Create a Vector32 directly from a NumPy float32 array.

        Args:
            arr: A NumPy ndarray with float32 dtype.

        Returns:
            A new Vector32 with the same data.

        Raises:
            TypeError: If the array is not float32.
        """
        ...
    @staticmethod
    def from_buffer(buffer: Any) -> "Vector32":
        """Create a Vector32 from any Python object exposing the buffer protocol.

        Args:
            buf: A buffer-protocol compliant object (e.g. bytes, bytearray).

        Returns:
            A new Vector32 with the buffer data.
        """
        ...

    # ── O(1) range-sum utility ───────────────────────────────────────────────
    @staticmethod
    def sum_range(start_or_stop: float, stop: Optional[float] = None, step: float = 1.0) -> float:
        """Arithmetic sum of a range in O(1) time — no allocation.

        Example::

            >>> Vector32.sum_range(1, 101)   # sum 1..100
            5050.0
        """
        ...

    # ── Properties ──────────────────────────────────────────────────────────
    @property
    def dtype(self) -> str:
        """Data type of vector elements (always ``"float32"``).

        Returns:
            Always ``"float32"``.
        """
        ...
    @property
    def shape(self) -> List[int]:
        """The dimensions of the vector as a list.

        Returns:
            A list with one element: ``[n]``.
        """
        ...
    @property
    def size(self) -> int:
        """Total number of elements in the vector.

        Returns:
            The length of the vector.
        """
        ...
    @property
    def ndim(self) -> int:
        """Number of dimensions.

        Returns:
            Always ``1`` for Vector32.
        """
        ...

    # ── Type conversion ──────────────────────────────────────────────────────
    def astype(self, dtype: Any) -> Any:
        """Convert to another dtype.

        Args:
            dtype: Target dtype. ``"float64"`` promotes to Vector; ``"float32"`` clones.

        Returns:
            A Vector (f64) or Vector32 depending on target dtype.

        Raises:
            ValueError: If dtype is not supported.
        """
        ...
    def to_f64(self) -> "Vector":
        """Promote to a 64-bit Vector (lossless).

        Returns:
            A new Vector with f64 precision.
        """
        ...
    def into_array(self) -> Any:
        """Consume this Vector32 into an rmath Array (data promoted to f64).

        Returns:
            An ``rmath.Array`` containing the data. The Vector32 is consumed.
        """
        ...
    def to_list(self) -> List[float]:
        """Convert the Vector32 to a native Python list.

        Returns:
            A Python ``list`` of floats.
        """
        ...
    def tolist(self) -> List[float]:
        """Alias for ``to_list()``.

        Returns:
            A Python ``list`` of floats.
        """
        ...
    def to_numpy(self) -> Any:
        """Export to a 1D NumPy ndarray with dtype float32.

        Returns:
            A ``numpy.ndarray`` with dtype ``float32``.
        """
        ...
    def copy_to_vec(self) -> List[float]:
        """Return a plain Python list copy (useful for benchmarking).

        Returns:
            A Python ``list`` of floats.
        """
        ...
    def clone(self) -> "Vector32":
        """Return a deep copy.

        Returns:
            A new Vector32 with copied data.
        """
        ...
    def copy(self) -> "Vector32":
        """Alias for ``clone()``.

        Returns:
            A new Vector32 with copied data.
        """
        ...
    def lazy(self) -> Any:
        """Bridge into a LazyPipeline (data promoted to f64).

        Returns:
            A ``LazyPipeline`` wrapping this Vector32's data.
        """
        ...

    # ── Protocol ────────────────────────────────────────────────────────────
    def __repr__(self) -> str:
        """Formal string representation.

        Returns:
            A string like ``Vector32([1.0, 2.0], dtype=float32)``.

        Example:
            >>> repr(Vector32([1, 2]))
            'Vector32([1.0, 2.0], dtype=float32)'
        """
        ...
    def __str__(self) -> str:
        """Human-readable string (same as repr).

        Returns:
            A string like ``Vector32([1.0, 2.0], dtype=float32)``.

        Example:
            >>> str(Vector32([1, 2]))
            'Vector32([1.0, 2.0], dtype=float32)'
        """
        ...
    def __len__(self) -> int:
        """Number of elements.

        Returns:
            The length of the vector.

        Example:
            >>> len(Vector32([1, 2, 3]))
            3
        """
        ...
    def __iter__(self) -> Any:
        """Iterate over elements.

        Returns:
            An iterator yielding each float in order.

        Example:
            >>> [x for x in Vector32([1, 2, 3])]
            [1.0, 2.0, 3.0]
        """
        ...
    def __contains__(self, key: str) -> bool:
        """Check if a value exists in the vector.

        Args:
            val: The value to search for.

        Returns:
            True if val is found, False otherwise.

        Example:
            >>> 2.0 in Vector32([1, 2, 3])
            True
        """
        ...
    def __getitem__(self, key: str) -> Union[float, "Vector32"]:
        """Element access by index (slice and list-of-indices not supported).

        Args:
            index: An int index.

        Returns:
            The float value at the given index.

        Raises:
            IndexError: If index is out of bounds.

        Example:
            >>> Vector32([10, 20, 30])[1]
            20.0
        """
        ...
    def __setitem__(self, key: str, value: float) -> None:
        """Set element at index.

        Args:
            index: The position to modify.
            value: The new value.

        Example:
            >>> v = Vector32([1, 2, 3])
            >>> v[1] = 99.0
            >>> v
            Vector32([1.0, 99.0, 3.0], dtype=float32)
        """
        ...
    def __array__(self, dtype: Optional[Any] = None, copy: Optional[bool] = None) -> Any:
        """NumPy array interface (zero-copy when possible)."""
        ...
    def __getstate__(self) -> Any:
        """Pickle support."""
        ...

    # ── Arithmetic operators ─────────────────────────────────────────────────
    # f32 op f32  → Vector32;  f32 op f64 / Vector → Vector (upcast)
    def __add__(self, value: Any) -> Union["Vector32", "Vector"]:
        """Element-wise addition.

        Args:
            other: A scalar, Vector32, or Vector to add element-wise.

        Returns:
            Vector32 if other is scalar or Vector32; Vector if other is Vector (upcast).

        Example:
            >>> Vector32([1, 2]) + Vector32([10, 20])
            Vector32([11.0, 22.0], dtype=float32)
            >>> Vector32([1, 2]) + 5.0
            Vector32([6.0, 7.0], dtype=float32)
            >>> Vector32([1, 2]) + Vector([100, 200])
            Vector([101.0, 202.0], dtype=float64)
        """
        ...
    def __radd__(self, value: Any) -> "Vector32":
        """Reflected element-wise addition (scalar + vector).

        Args:
            other: A scalar to add to each element.

        Returns:
            A new Vector32 with other added to each element.

        Example:
            >>> 5.0 + Vector32([1, 2])
            Vector32([6.0, 7.0], dtype=float32)
        """
        ...
    def __sub__(self, value: Any) -> Union["Vector32", "Vector"]:
        """Element-wise subtraction.

        Args:
            other: A scalar, Vector32, or Vector to subtract element-wise.

        Returns:
            Vector32 if other is scalar or Vector32; Vector if other is Vector (upcast).

        Example:
            >>> Vector32([10, 20]) - Vector32([1, 2])
            Vector32([9.0, 18.0], dtype=float32)
            >>> Vector32([10, 20]) - 5.0
            Vector32([5.0, 15.0], dtype=float32)
        """
        ...
    def __rsub__(self, value: Any) -> "Vector32":
        """Reflected element-wise subtraction (scalar - vector).

        Args:
            other: The scalar to subtract each element from.

        Returns:
            A new Vector32 where each element is other - self[i].

        Example:
            >>> 5.0 - Vector32([1, 2])
            Vector32([4.0, 3.0], dtype=float32)
        """
        ...
    def __mul__(self, value: Any) -> Union["Vector32", "Vector"]:
        """Element-wise multiplication.

        Args:
            other: A scalar, Vector32, or Vector to multiply element-wise.

        Returns:
            Vector32 if other is scalar or Vector32; Vector if other is Vector (upcast).

        Example:
            >>> Vector32([2, 3]) * Vector32([4, 5])
            Vector32([8.0, 15.0], dtype=float32)
            >>> Vector32([2, 3]) * 10.0
            Vector32([20.0, 30.0], dtype=float32)
        """
        ...
    def __rmul__(self, value: Any) -> "Vector32":
        """Reflected element-wise multiplication (scalar * vector).

        Args:
            other: A scalar multiplier.

        Returns:
            A new Vector32 with other multiplied into each element.

        Example:
            >>> 10.0 * Vector32([2, 3])
            Vector32([20.0, 30.0], dtype=float32)
        """
        ...
    def __truediv__(self, value: Any) -> Union["Vector32", "Vector"]:
        """Element-wise division.

        Args:
            other: A scalar, Vector32, or Vector divisor.

        Returns:
            Vector32 if other is scalar or Vector32; Vector if other is Vector (upcast).

        Raises:
            ZeroDivisionError: If dividing by zero.

        Example:
            >>> Vector32([10, 20]) / Vector32([2, 4])
            Vector32([5.0, 5.0], dtype=float32)
            >>> Vector32([10, 20]) / 5.0
            Vector32([2.0, 4.0], dtype=float32)
        """
        ...
    def __rtruediv__(self, value: Any) -> "Vector32":
        """Reflected element-wise division (scalar / vector).

        Args:
            other: The scalar dividend.

        Returns:
            A new Vector32 where each element is other / self[i].

        Example:
            >>> 30.0 / Vector32([2, 3, 5])
            Vector32([15.0, 10.0, 6.0], dtype=float32)
        """
        ...
    def __floordiv__(self, value: Any) -> "Vector32":
        """Element-wise floor division.

        Args:
            other: A scalar or Vector32 divisor.

        Returns:
            A new Vector32 with each element floor-divided by other.

        Example:
            >>> Vector32([7, 10]) // Vector32([2, 3])
            Vector32([3.0, 3.0], dtype=float32)
        """
        ...
    def __mod__(self, value: Any) -> "Vector32":
        """Element-wise modulo.

        Args:
            other: A scalar or Vector32 modulus.

        Returns:
            A new Vector32 with each element modulo other.

        Example:
            >>> Vector32([10, 11]) % Vector32([3, 4])
            Vector32([1.0, 3.0], dtype=float32)
        """
        ...
    def __pow__(self, value: Any, mod: Optional[int] = None) -> "Vector32":
        """Element-wise exponentiation.

        Args:
            other: A scalar or Vector32 exponent.

        Returns:
            A new Vector32 with each element raised to the power of other.

        Example:
            >>> Vector32([2, 3]) ** Vector32([3, 2])
            Vector32([8.0, 9.0], dtype=float32)
            >>> Vector32([2, 3]) ** 2.0
            Vector32([4.0, 9.0], dtype=float32)
        """
        ...
    def __neg__(self) -> "Vector32":
        """Element-wise negation.

        Returns:
            A new Vector32 with each element negated.

        Example:
            >>> -Vector32([1, -2, 3])
            Vector32([-1.0, 2.0, -3.0], dtype=float32)
        """
        ...
    def __pos__(self) -> "Vector32":
        """Element-wise unary plus (identity).

        Returns:
            A copy of the Vector32.

        Example:
            >>> +Vector32([1, -2])
            Vector32([1.0, -2.0], dtype=float32)
        """
        ...
    def __abs__(self) -> "Vector32":
        """Element-wise absolute value.

        Returns:
            A new Vector32 with each element replaced by its absolute value.

        Example:
            >>> abs(Vector32([-3, 4, -5]))
            Vector32([3.0, 4.0, 5.0], dtype=float32)
        """
        ...

    # ── In-place operators ───────────────────────────────────────────────────
    def __iadd__(self, value: Any) -> "Vector32":
        """In-place element-wise addition.

        Args:
            other: A scalar or Vector32 to add in-place.

        Example:
            >>> v = Vector32([1, 2, 3]); v += 5.0; v
            Vector32([6.0, 7.0, 8.0], dtype=float32)
        """
        ...
    def __isub__(self, value: Any) -> "Vector32":
        """In-place element-wise subtraction.

        Args:
            other: A scalar or Vector32 to subtract in-place.

        Example:
            >>> v = Vector32([10, 20, 30]); v -= Vector32([1, 2, 3]); v
            Vector32([9.0, 18.0, 27.0], dtype=float32)
        """
        ...
    def __imul__(self, value: Any) -> "Vector32":
        """In-place element-wise multiplication.

        Args:
            other: A scalar or Vector32 to multiply in-place.

        Example:
            >>> v = Vector32([1, 2, 3]); v *= 2.0; v
            Vector32([2.0, 4.0, 6.0], dtype=float32)
        """
        ...
    def __itruediv__(self, value: Any) -> "Vector32":
        """In-place element-wise division.

        Args:
            other: A scalar or Vector32 to divide by in-place.

        Example:
            >>> v = Vector32([10, 20, 30]); v /= Vector32([2, 4, 5]); v
            Vector32([5.0, 5.0, 6.0], dtype=float32)
        """
        ...

    # ── Named arithmetic ─────────────────────────────────────────────────────
    def add(self, other: Union[float, int, "Vector32", "Vector"]) -> Union["Vector32", "Vector"]:
        """Element-wise addition. Accepts a scalar, Vector32, or Vector.

        Args:
            other: A scalar value, Vector32, or Vector to add.

        Returns:
            Vector32 if other is scalar or Vector32; Vector if other is Vector (upcast).

        Raises:
            TypeError: If other is not a numeric type or Vector.
        """
        ...
    def sub(self, other: Union[float, int, "Vector32", "Vector"]) -> Union["Vector32", "Vector"]:
        """Element-wise subtraction.

        Args:
            other: A scalar value, Vector32, or Vector to subtract.

        Returns:
            Vector32 if other is scalar or Vector32; Vector if other is Vector (upcast).
        """
        ...
    def mul(self, other: Union[float, int, "Vector32", "Vector"]) -> Union["Vector32", "Vector"]:
        """Element-wise multiplication.

        Args:
            other: A scalar value, Vector32, or Vector to multiply.

        Returns:
            Vector32 if other is scalar or Vector32; Vector if other is Vector (upcast).
        """
        ...
    def div(self, other: Union[float, int, "Vector32", "Vector"]) -> Union["Vector32", "Vector"]:
        """Element-wise division.

        Args:
            other: A scalar value, Vector32, or Vector to divide by.

        Returns:
            Vector32 if other is scalar or Vector32; Vector if other is Vector (upcast).

        Raises:
            ZeroDivisionError: If a scalar divisor is zero.
        """
        ...
    def pow(self, exp: int) -> "Vector32":
        """Element-wise exponentiation.

        Args:
            other: A scalar exponent or Vector32 of per-element exponents.

        Returns:
            A new Vector32.
        """
        ...
    def add_scalar(self, s: float) -> "Vector32":
        """Add a scalar to every element.

        Args:
            s: The scalar value to add.

        Returns:
            A new Vector32 where each element is ``self[i] + s``.
        """
        ...
    def sub_scalar(self, s: float) -> "Vector32":
        """Subtract a scalar from every element.

        Args:
            s: The scalar value to subtract.

        Returns:
            A new Vector32 where each element is ``self[i] - s``.
        """
        ...
    def mul_scalar(self, s: float) -> "Vector32":
        """Multiply every element by a scalar.

        Args:
            s: The scalar multiplier.

        Returns:
            A new Vector32 where each element is ``self[i] * s``.
        """
        ...
    def div_scalar(self, s: float) -> "Vector32":
        """Divide every element by a scalar.

        Args:
            s: The scalar divisor.

        Returns:
            A new Vector32 where each element is ``self[i] / s``.

        Raises:
            ZeroDivisionError: If ``s`` is zero.
        """
        ...
    def pow_scalar(self, exp: float) -> "Vector32":
        """Raise every element to a scalar power.

        Args:
            exp: The exponent.

        Returns:
            A new Vector32 where each element is ``self[i] ** exp``.
        """
        ...
    def add_vec(self, other: "Vector32") -> "Vector32":
        """Element-wise addition with another Vector32 (typed, fast path).

        Args:
            other: Another Vector32 of the same length.

        Returns:
            A new Vector32 where each element is ``self[i] + other[i]``.

        Raises:
            ValueError: If lengths differ.
        """
        ...
    def sub_vec(self, other: "Vector32") -> "Vector32":
        """Element-wise subtraction with another Vector32 (typed, fast path).

        Args:
            other: Another Vector32 of the same length.

        Returns:
            A new Vector32 where each element is ``self[i] - other[i]``.

        Raises:
            ValueError: If lengths differ.
        """
        ...
    def mul_vec(self, other: "Vector32") -> "Vector32":
        """Element-wise multiplication with another Vector32 (typed, fast path).

        Args:
            other: Another Vector32 of the same length.

        Returns:
            A new Vector32 where each element is ``self[i] * other[i]``.

        Raises:
            ValueError: If lengths differ.
        """
        ...
    def div_vec(self, other: "Vector32") -> "Vector32":
        """Element-wise division with another Vector32 (typed, fast path).

        Args:
            other: Another Vector32 of the same length.

        Returns:
            A new Vector32 where each element is ``self[i] / other[i]``.

        Raises:
            ValueError: If lengths differ.
        """
        ...
    def dot(self, other: "Vector32") -> float:
        """Dot product of two Vector32s.

        Args:
            other: Another Vector32 of the same length.

        Returns:
            The scalar dot product.

        Raises:
            ValueError: If lengths differ.
        """
        ...

    # ── In-place named mutations ─────────────────────────────────────────────
    def add_(self, other: "Vector32") -> None:
        """In-place element-wise addition with another Vector32.

        Args:
            other: A Vector32 or scalar to add in-place.
        """
        ...
    def sub_(self, other: "Vector32") -> None:
        """In-place element-wise subtraction with another Vector32.

        Args:
            other: A Vector32 or scalar to subtract.
        """
        ...
    def mul_(self, other: "Vector32") -> None:
        """In-place element-wise multiplication with another Vector32.

        Args:
            other: A Vector32 or scalar multiplier.
        """
        ...
    def div_(self, other: "Vector32") -> None:
        """In-place element-wise division with another Vector32.

        Args:
            other: A Vector32 or scalar divisor.
        """
        ...
    def add_scalar_(self, s: float) -> None:
        """In-place addition of a scalar to every element.

        Args:
            s: The scalar value to add.
        """
        ...
    def sub_scalar_(self, s: float) -> None:
        """In-place subtraction of a scalar from every element.

        Args:
            s: The scalar to subtract.
        """
        ...
    def mul_scalar_(self, s: float) -> None:
        """In-place multiplication of every element by a scalar.

        Args:
            s: The scalar multiplier.
        """
        ...
    def div_scalar_(self, s: float) -> None:
        """In-place division of every element by a scalar.

        Args:
            s: The scalar divisor.
        """
        ...
    def sin_(self) -> None:
        """In-place element-wise sine.

        Example:
            >>> v = Vector32([0, 1]); v.sin_(); v
            Vector32([0.0, 0.841471], dtype=float32)
        """
        ...
    def cos_(self) -> None:
        """In-place element-wise cosine.

        Example:
            >>> v = Vector32([0, 1]); v.cos_(); v
            Vector32([1.0, 0.540302], dtype=float32)
        """
        ...
    def exp_(self) -> None:
        """In-place element-wise natural exponential.

        Example:
            >>> v = Vector32([0, 1, 2]); v.exp_(); v
            Vector32([1.0, 2.718279, 7.389056], dtype=float32)
        """
        ...
    def sqrt_(self) -> None:
        """In-place element-wise square root.

        Example:
            >>> v = Vector32([4, 9]); v.sqrt_(); v
            Vector32([2.0, 3.0], dtype=float32)
        """
        ...
    def abs_(self) -> None:
        """In-place element-wise absolute value.

        Example:
            >>> v = Vector32([-1, 2, -3]); v.abs_(); v
            Vector32([1.0, 2.0, 3.0], dtype=float32)
        """
        ...
    def clamp_(self, min: float, max: float) -> None:
        """In-place clamp elements to [lo, hi].

        Args:
            lo: Lower bound.
            hi: Upper bound.
        """
        ...

    # ── Element-wise math ────────────────────────────────────────────────────
    def ceil(self) -> "Vector32":
        """Round each element toward +infinity.

        Example:
            >>> Vector32([1.2, 2.7]).ceil()
            Vector32([2.0, 3.0], dtype=float32)
        """
        ...
    def floor(self) -> "Vector32":
        """Round each element toward -infinity.

        Example:
            >>> Vector32([1.2, 2.7]).floor()
            Vector32([1.0, 2.0], dtype=float32)
        """
        ...
    def round(self) -> "Vector32":
        """Round each element to the nearest integer.

        Example:
            >>> Vector32([1.2, 2.7]).round()
            Vector32([1.0, 3.0], dtype=float32)
        """
        ...
    def trunc(self) -> "Vector32":
        """Truncate each element toward zero.

        Example:
            >>> Vector32([-1.5, 0.5, 2.7]).trunc()
            Vector32([-1.0, 0.0, 2.0], dtype=float32)
        """
        ...
    def fract(self) -> "Vector32":
        """Return the fractional part of each element.

        Example:
            >>> Vector32([1.5, 2.7]).fract()
            Vector32([0.5, 0.7], dtype=float32)
        """
        ...
    def abs(self) -> "Vector32":
        """Element-wise absolute value.

        Example:
            >>> Vector32([1, 2, 3]).abs()
            Vector32([1.0, 2.0, 3.0], dtype=float32)
        """
        ...
    def sqrt(self) -> "Vector32":
        """Element-wise square root.

        Example:
            >>> Vector32([4, 9]).sqrt()
            Vector32([2.0, 3.0], dtype=float32)
        """
        ...
    def cbrt(self) -> "Vector32":
        """Element-wise cube root.

        Example:
            >>> Vector32([8, 27]).cbrt()
            Vector32([2.0, 3.0], dtype=float32)
        """
        ...
    def signum(self) -> "Vector32":
        """Element-wise sign: -1.0, 0.0, or 1.0.

        Example:
            >>> Vector32([-2, 0, 3]).signum()
            Vector32([-1.0, 0.0, 1.0], dtype=float32)
        """
        ...
    def recip(self) -> "Vector32":
        """Element-wise reciprocal: 1/x.

        Example:
            >>> Vector32([1, 2]).recip()
            Vector32([1.0, 0.5], dtype=float32)
        """
        ...
    def sigmoid(self) -> "Vector32":
        """Element-wise sigmoid: ``1 / (1 + exp(-x))``.

        Example:
            >>> Vector32([-1, 0, 1]).sigmoid()
            Vector32([0.268941, 0.5, 0.731059], dtype=float32)
        """
        ...
    def softmax(self) -> "Vector32":
        """Softmax transformation: ``exp(x_i - max) / sum(exp(x - max))``."""
        ...
    def standardize(self) -> "Vector32":
        """Standardize to zero-mean, unit-variance.

        Returns:
            A new standardized Vector32.

        Example:
            >>> Vector32([1, 2, 3]).standardize()
            Vector32([-1.0, 0.0, 1.0], dtype=float32)
        """
        ...
    def clamp(self, lo: float, hi: float) -> "Vector32":
        """Clamp every element to [lo, hi].

        Args:
            lo: Lower bound.
            hi: Upper bound.

        Returns:
            A new Vector32 with elements clamped.
        """
        ...
    def clip(self, lo: float, hi: float) -> "Vector32":
        """Alias for ``clamp``.

        Args:
            lo: Lower bound.
            hi: Upper bound.
        """
        ...
    def lerp_scalar(self, other: float, t: float) -> "Vector32":
        """Element-wise linear interpolation: ``self[i] + t * (other - self[i])``."""
        ...
    def hypot_scalar(self, y: float) -> "Vector32":
        """Element-wise hypotenuse: ``sqrt(self[i]^2 + y^2)``.

        Args:
            y: The second leg length.

        Example:
            >>> Vector32([3, 4]).hypot_scalar(0.0)
            Vector32([3.0, 4.0], dtype=float32)
        """
        ...
    def atan2_scalar(self, x: float) -> "Vector32":
        """Element-wise two-argument arctangent: ``atan2(self[i], x)``."""
        ...

    # ── Trigonometric ────────────────────────────────────────────────────────
    def sin(self) -> "Vector32":
        """Element-wise sine.

        Example:
            >>> Vector32([0, 1]).sin()
            Vector32([0.0, 0.841471], dtype=float32)
        """
        ...
    def cos(self) -> "Vector32":
        """Element-wise cosine.

        Example:
            >>> Vector32([0, 1]).cos()
            Vector32([1.0, 0.540302], dtype=float32)
        """
        ...
    def tan(self) -> "Vector32":
        """Element-wise tangent.

        Example:
            >>> Vector32([0, 1]).tan()
            Vector32([0.0, 1.557408], dtype=float32)
        """
        ...
    def asin(self) -> "Vector32":
        """Element-wise inverse sine (arcsin).

        Example:
            >>> Vector32([0, 0.5]).asin()
            Vector32([0.0, 0.523599], dtype=float32)
        """
        ...
    def acos(self) -> "Vector32":
        """Element-wise inverse cosine (arccos).

        Example:
            >>> Vector32([1, 0.5]).acos()
            Vector32([0.0, 1.047198], dtype=float32)
        """
        ...
    def atan(self) -> "Vector32":
        """Element-wise inverse tangent (arctan).

        Example:
            >>> Vector32([0, 1]).atan()
            Vector32([0.0, 0.785398], dtype=float32)
        """
        ...
    def sinh(self) -> "Vector32":
        """Element-wise hyperbolic sine.

        Example:
            >>> Vector32([0, 1]).sinh()
            Vector32([0.0, 1.175201], dtype=float32)
        """
        ...
    def cosh(self) -> "Vector32":
        """Element-wise hyperbolic cosine.

        Example:
            >>> Vector32([0, 1]).cosh()
            Vector32([1.0, 1.543081], dtype=float32)
        """
        ...
    def tanh(self) -> "Vector32":
        """Element-wise hyperbolic tangent.

        Example:
            >>> Vector32([0, 1]).tanh()
            Vector32([0.0, 0.761594], dtype=float32)
        """
        ...

    # ── Exponential / Logarithm ──────────────────────────────────────────────
    def exp(self) -> "Vector32":
        """Element-wise natural exponential: ``e^x``.

        Example:
            >>> Vector32([0, 1, 2]).exp()
            Vector32([1.0, 2.718279, 7.389056], dtype=float32)
        """
        ...
    def exp2(self) -> "Vector32":
        """Element-wise base-2 exponential: ``2^x``.

        Example:
            >>> Vector32([0, 1, 2]).exp2()
            Vector32([1.0, 2.0, 4.0], dtype=float32)
        """
        ...
    def expm1(self) -> "Vector32":
        """Element-wise ``e^x - 1``, accurate for small x.

        Example:
            >>> Vector32([0, 0.001]).expm1()
            Vector32([0.0, 0.001001], dtype=float32)
        """
        ...
    def log(self) -> "Vector32":
        """Element-wise natural logarithm (base e).

        Example:
            >>> Vector32([1, 2, 3]).log()
            Vector32([0.0, 0.693147, 1.098612], dtype=float32)
        """
        ...
    def log2(self) -> "Vector32":
        """Element-wise base-2 logarithm.

        Example:
            >>> Vector32([1, 2, 4]).log2()
            Vector32([0.0, 1.0, 2.0], dtype=float32)
        """
        ...
    def log10(self) -> "Vector32":
        """Element-wise base-10 logarithm.

        Example:
            >>> Vector32([1, 10]).log10()
            Vector32([0.0, 1.0], dtype=float32)
        """
        ...
    def log1p(self) -> "Vector32":
        """Element-wise ``ln(1 + x)``, accurate for small x.

        Example:
            >>> Vector32([0, 0.001]).log1p()
            Vector32([0.0, 0.001], dtype=float32)
        """
        ...

    # ── Statistics & Reductions ──────────────────────────────────────────────
    def sum(self) -> float:
        """Sum all elements using Kahan compensated summation.

        Returns:
            The sum of all elements.
        """
        ...
    def vsum(self) -> float:
        """Vectorized parallel sum (alias for ``sum()``).

        Returns:
            The sum of all elements.
        """
        ...
    def prod(self) -> float:
        """Product of all elements.

        Returns:
            The product of all elements.
        """
        ...
    def mean(self) -> float:
        """Arithmetic mean. Returns ``NaN`` for empty vectors."""
        ...
    def median(self) -> float:
        """Median value.

        Returns:
            The median of the vector.
        """
        ...
    def percentile(self, q: float) -> float:
        """Value at the q-th percentile (0-100).

        Args:
            q: Percentile value between 0 and 100.

        Returns:
            The interpolated value.
        """
        ...
    def variance(self) -> float:
        """Sample variance (n-1 divisor).

        Returns:
            The sample variance.
        """
        ...
    def pop_variance(self) -> float:
        """Population variance (n divisor).

        Returns:
            The population variance.
        """
        ...
    def std_dev(self) -> float:
        """Sample standard deviation.

        Returns:
            The sample std dev (n-1 divisor).
        """
        ...
    def pop_std_dev(self) -> float:
        """Population standard deviation.

        Returns:
            The population std dev (n divisor).
        """
        ...
    def min(self) -> float:
        """Minimum element.

        Returns:
            The smallest value.
        """
        ...
    def vmin(self) -> float:
        """Alias for ``min()``.

        Returns:
            The smallest value.
        """
        ...
    def max(self) -> float:
        """Maximum element.

        Returns:
            The largest value.
        """
        ...
    def vmax(self) -> float:
        """Alias for ``max()``.

        Returns:
            The largest value.
        """
        ...
    def argmin(self) -> int:
        """Index of the minimum element.

        Returns:
            The index of the smallest value.
        """
        ...
    def argmax(self) -> int:
        """Index of the maximum element.

        Returns:
            The index of the largest value.
        """
        ...
    def norm(self) -> float:
        """Euclidean (L2) norm: ``sqrt(sum(x^2))``.

        Returns:
            The L2 norm.
        """
        ...
    def norm_l1(self) -> float:
        """Manhattan (L1) norm: ``sum(|x|)``.

        Returns:
            The L1 norm.
        """
        ...
    def norm_inf(self) -> float:
        """Infinity (max) norm: ``max(|x|)``.

        Returns:
            The L-infinity norm.
        """
        ...
    def norm_lp(self, p: float) -> float:
        """General Lp norm: ``(sum(|x|^p))^(1/p)``.

        Args:
            p: The norm order.

        Returns:
            The Lp norm.
        """
        ...

    # ── Predicates ───────────────────────────────────────────────────────────
    def any(self) -> bool:
        """Return True if any element is non-zero.

        Returns:
            True if at least one element is truthy.
        """
        ...
    def all(self) -> bool:
        """Return True if all elements are non-zero.

        Returns:
            True if every element is truthy.
        """
        ...
    def isnan(self) -> List[bool]:
        """Element-wise NaN check.

        Returns:
            A list of booleans: True where element is NaN.
        """
        ...
    def isfinite(self) -> List[bool]:
        """Element-wise finiteness check (not NaN or inf).

        Returns:
            A list of booleans: True where element is finite.
        """
        ...
    def isinf(self) -> List[bool]:
        """Element-wise infinity check.

        Returns:
            A list of booleans: True where element is inf or -inf.
        """
        ...
    def is_integer(self) -> List[bool]:
        """Element-wise check for integer values.

        Returns:
            A list of booleans: True where element is integer-valued.
        """
        ...
    def is_prime(self) -> List[bool]:
        """Element-wise primality check (elements truncated to integers)."""
        ...

    # ── Masks & Filtering ────────────────────────────────────────────────────
    def gt_mask(self, threshold: float) -> "Vector32":
        """Generate a mask: 1.0 where self[i] > threshold, 0.0 otherwise."""
        ...
    def lt_mask(self, threshold: float) -> "Vector32":
        """Generate a mask: 1.0 where self[i] < threshold, 0.0 otherwise."""
        ...
    def eq_mask(self, value: float) -> "Vector32":
        """Generate a mask: 1.0 where self[i] == value, 0.0 otherwise.

        Args:
            value: The value to compare against.

        Returns:
            A Vector32 mask of 0.0s and 1.0s.

        Example:
            >>> Vector32([1, 2, 3]).eq_mask(2.0)
            Vector32([0.0, 1.0, 0.0], dtype=float32)
        """
        ...
    def filter_gt(self, threshold: float) -> "Vector32":
        """Return only elements greater than threshold.

        Args:
            threshold: The threshold value.

        Returns:
            A new Vector32 with elements > threshold.
        """
        ...
    def filter_lt(self, threshold: float) -> "Vector32":
        """Return only elements less than threshold.

        Args:
            threshold: The threshold value.

        Returns:
            A new Vector32 with elements < threshold.
        """
        ...
    def filter_by_mask(self, mask: Union[List[bool], "Vector32"]) -> "Vector32":
        """Return elements where mask[i] is truthy.

        Args:
            mask: A list of booleans.

        Returns:
            A new Vector32 with only truthy-masked elements.
        """
        ...
    def filter_by_masks(self, masks: List[Any]) -> "Vector32":
        """Return elements where ALL mask vectors are non-zero (logical AND)."""
        ...
    def filter_where(
        self,
        conditions: List[Tuple["Vector32", str, float]],
        mode: str = "all",
    ) -> "Vector32":
        """Fully fused conditional filter with zero mask allocations.

        Args:
            conditions: List of (vector, operator, threshold) tuples.
            mode: ``"all"`` (AND, default) or ``"any"`` (OR).
        """
        ...
    @staticmethod
    def multi_filter_where(
        vectors: List["Vector32"],
        conditions: List[Tuple["Vector32", str, float]],
        mode: str = "all",
    ) -> List["Vector32"]:
        """Filter multiple Vector32s by the same conditions in a single pass."""
        ...
    def where_(self, mask: Any, other: "Vector32") -> "Vector32":
        """Element-wise selection: pick from self where mask is True, from other where False."""
        ...

    # ── Functional ops (Python callbacks) ────────────────────────────────────
    def map(self, f: Callable[[float], float]) -> "Vector32":
        """Apply a Python callable elementwise.

        Args:
            f: A function that takes a float and returns a float.

        Returns:
            A new Vector32 with f applied to each element.

        Example:
            >>> Vector32([1, 2, 3]).map(lambda x: x * 2)
            Vector32([2.0, 4.0, 6.0], dtype=float32)
        """
        ...

    def zip_map(self, other: Union["Vector32", Sequence[float]], f: Callable[[float, float], float]) -> "Vector32":
        """Pairwise binary map: ``f(a[i], b[i])``.

        Args:
            other: Another Vector32.
            f: A binary callable.

        Returns:
            A new Vector32 with f applied pairwise.

        Example:
            >>> Vector32([1, 2, 3]).zip_map(Vector32([10, 20, 30]), lambda a, b: a + b)
            Vector32([11.0, 22.0, 33.0], dtype=float32)
        """
        ...

    # ── Sorting & Reordering ─────────────────────────────────────────────────
    def sort(self) -> "Vector32":
        """Return a new Vector32 with elements sorted in ascending order."""
        ...
    def sort_desc(self) -> "Vector32":
        """Return a new Vector32 with elements sorted in descending order."""
        ...
    def argsort(self) -> List[int]:
        """Return the indices that would sort this vector.

        Returns:
            A list of indices in ascending order.
        """
        ...
    def reverse(self) -> "Vector32":
        """Return a new Vector32 with elements in reversed order.

        Returns:
            A new reversed Vector32.

        Example:
            >>> Vector32([1, 2, 3]).reverse()
            Vector32([3.0, 2.0, 1.0], dtype=float32)
        """
        ...
    def unique(self, sorted: Optional[bool] = None) -> "Vector32":
        """Return a new Vector32 containing only unique elements (sorted)."""
        ...
    def topk(self, k: int, largest: bool = True) -> Tuple["Vector32", List[int]]:
        """Return the top-k largest values and their original indices.

        Args:
            k: Number of elements to return.

        Returns:
            A tuple (values Vector32, indices list).
        """
        ...

    # ── Cumulative Operations ────────────────────────────────────────────────
    def cumsum(self) -> "Vector32":
        """Cumulative sum: out[i] = sum(self[0..=i]).

        Returns:
            A new Vector32 of prefix sums.

        Example:
            >>> Vector32([1, 2, 3]).cumsum()
            Vector32([1.0, 3.0, 6.0], dtype=float32)
        """
        ...
    def cumprod(self) -> "Vector32":
        """Cumulative product: out[i] = prod(self[0..=i]).

        Returns:
            A new Vector32 of prefix products.

        Example:
            >>> Vector32([1, 2, 3]).cumprod()
            Vector32([1.0, 2.0, 6.0], dtype=float32)
        """
        ...
    def diff(self) -> "Vector32":
        """First-order discrete difference: out[i] = self[i+1] - self[i]."""
        ...

    # ── Shaping & Slicing ────────────────────────────────────────────────────
    def head(self, n: int) -> "Vector32":
        """Return the first n elements.

        Args:
            n: Number of elements to take.

        Returns:
            A new Vector32 of the first n elements.
        """
        ...
    def tail(self, n: int) -> "Vector32":
        """Return the last n elements.

        Args:
            n: Number of elements from the end.

        Returns:
            A new Vector32 of the last n elements.
        """
        ...
    def chunks(self, chunk_size: int) -> List["Vector32"]:
        """Split into a list of sub-vectors of size chunk_size.

        Args:
            chunk_size: Maximum size of each chunk.

        Returns:
            A list of Vector32 chunks.
        """
        ...
    def append(self, val: float) -> "Vector32":
        """Return a new Vector32 with val added at the end.

        Args:
            val: The value to append.

        Returns:
            A new Vector32 of length n+1.

        Example:
            >>> Vector32([1, 2]).append(4.0)
            Vector32([1.0, 2.0, 4.0], dtype=float32)
        """
        ...
    def extend(self, other: "Vector32") -> "Vector32":
        """Return a new Vector32 by concatenating other at the end.

        Args:
            other: Another Vector32 to concatenate.

        Returns:
            A new Vector32 of length n + len(other).
        """
        ...


    def absolute(self) -> "Vector32":
        """
        Alias of `abs`.
        """
        ...
    def cumulative_product(self) -> "Vector32": ...
    def cumulative_sum(self) -> "Vector32": ...
    def floordiv(self, other: Any) -> "Vector32":
        """
        Floor division (alias of `__floordiv__`).
        """
        ...
    def is_negative(self) -> "VectorBool": ...
    def is_positive(self) -> "VectorBool": ...
    def is_zero(self) -> "VectorBool": ...
    def modulo(self, other: Any) -> "Vector32":
        """
        Modulo (alias of `__mod__`).
        """
        ...
    @staticmethod
    def range(start: int, stop: Optional[int] = None, step: float = 1.0) -> 'Array': ...
    def reciprocal(self) -> "Vector32":
        """
        Alias of `recip`.
        """
        ...
    def searchsorted(self, values: Any) -> Any:
        """
        Binary search insertion indices for `values` in this sorted vector
        (np.searchsorted semantics, side='left').
        Adaptive: per-query binary search for small q, sort+merge for large q.
        """
        ...
    def sign(self) -> "Vector32":
        """
        Alias of `signum`.
        """
        ...
    def std(self) -> float:
        """
        Alias of `std_dev`.
        """
        ...
    def to_f32(self) -> "Vector32": ...
    def var(self) -> float:
        """
        Alias of `variance`.
        """
        ...
#: Alias: ``Float32Vector`` is the same class as ``Vector32``.
Float32Vector = Vector32
IntVector = VectorInt

__all__ = [
    "Vector",
    "Vector32",
    "Float32Vector",
    "VectorInt",
    "VectorIter",
    "ComplexVector",
    # functional wrappers
    "rand", "randn", "rand_seeded", "randn_seeded",
    "linspace", "arange", "range", "sum_range",
    "zeros", "ones", "full",
    "sin", "cos", "tan", "asin", "acos", "atan",
    "sinh", "cosh", "tanh",
    "exp", "exp2", "expm1",
    "log", "log2", "log10", "log1p",
    "sqrt", "cbrt", "abs", "ceil", "floor", "round", "trunc", "fract",
    "signum", "recip",
    "vsum", "prod", "mean", "variance", "pop_variance",
    "std_dev", "pop_std_dev", "median", "percentile",
    "vmin", "vmax", "argmin", "argmax",
    "norm", "norm_l1", "norm_inf", "norm_lp", "dot",
    "add_scalar", "sub_scalar", "mul_scalar", "div_scalar", "pow_scalar",
    "clamp",
    "add_vec", "sub_vec", "mul_vec", "div_vec",
    "isnan", "isfinite", "isinf", "is_integer", "is_prime",
    "from_numpy",
    "sort", "argsort", "unique", "topk",
]

class VectorInt32:
    @property
    def nbytes(self) -> int: ...
    """VectorInt32 (see the live module)."""
    def __init__(self, *args: Any, **kwargs: Any) -> None: ...
    def abs(self, *args: Any, **kwargs: Any) -> "Vector": ...
    def abs_(self, *args: Any, **kwargs: Any) -> None: ...
    def acos(self, *args: Any, **kwargs: Any) -> "Vector": ...
    def add(self, other: Any) -> "VectorInt32": ...
    def add_(self, other: Any) -> 'Tensor': ...
    def add_scalar(self, s: Any) -> 'Vector': ...
    def add_scalar_(self, s: Any) -> None: ...
    def add_vec(self, other: Any) -> "VectorInt32": ...
    def all(self, *args: Any, **kwargs: Any) -> bool: ...
    def any(self, *args: Any, **kwargs: Any) -> bool: ...
    def append(self, val: Any) -> 'Vector': ...
    @staticmethod
    def arange(start: int, stop: Optional[int] = None, step: Any = None) -> 'Array': ...
    def argmax(self, *args: Any, **kwargs: Any) -> int: ...
    def argmin(self, *args: Any, **kwargs: Any) -> int: ...
    def argsort(self, *args: Any, **kwargs: Any) -> list: ...
    def asin(self, *args: Any, **kwargs: Any) -> "Vector": ...
    def astype(self, dtype: Any) -> "Vector": ...
    def atan(self, *args: Any, **kwargs: Any) -> "Vector": ...
    def atan2_scalar(self, x: Any) -> 'Array': ...
    def cbrt(self, *args: Any, **kwargs: Any) -> "Vector": ...
    def ceil(self, *args: Any, **kwargs: Any) -> "Vector": ...
    def chunks(self, chunk_size: Any) -> Iterator[Array]: ...
    def clamp(self, lo: float, hi: float) -> "Vector": ...
    def clamp_(self, min: float, max: float) -> None: ...
    def clip(self, lo: float, hi: float) -> "Vector": ...
    def clone(self, *args: Any, **kwargs: Any) -> "VectorInt32": ...
    def copy(self, *args: Any, **kwargs: Any) -> "VectorInt32": ...
    def copy_to_vec(self, *args: Any, **kwargs: Any) -> List[float]: ...
    def cos(self, *args: Any, **kwargs: Any) -> "Vector": ...
    def cosh(self, *args: Any, **kwargs: Any) -> "Vector": ...
    def cumprod(self, *args: Any, **kwargs: Any) -> "VectorInt32": ...
    def cumsum(self, *args: Any, **kwargs: Any) -> "VectorInt32": ...
    def cumulative_product(self, *args: Any, **kwargs: Any) -> "VectorInt32": ...
    def cumulative_sum(self, *args: Any, **kwargs: Any) -> "VectorInt32": ...
    def diff(self, n: int = 1) -> "VectorInt32": ...
    def div(self, other: Any) -> "Vector": ...
    def div_(self, other: Any) -> 'Tensor': ...
    def div_scalar(self, s: Any) -> 'Vector': ...
    def div_scalar_(self, s: Any) -> None: ...
    def div_vec(self, other: Any) -> "Vector": ...
    def dot(self, other: Any) -> int: ...
    dtype: str
    def eq_mask(self, val: Any) -> 'Vector': ...
    def exp(self, *args: Any, **kwargs: Any) -> "Vector": ...
    def exp2(self, *args: Any, **kwargs: Any) -> "Vector": ...
    def expm1(self, *args: Any, **kwargs: Any) -> "Vector": ...
    def extend(self, other: Any) -> 'Vector': ...
    def filter_by_mask(self, mask: Any) -> 'Vector': ...
    def filter_by_masks(self, masks: Any) -> 'Vector': ...
    def filter_gt(self, val: Any) -> 'LazyPipeline': ...
    def filter_lt(self, val: Any) -> 'LazyPipeline': ...
    def filter_where(self, conditions: Any, mode: str = "all") -> 'Vector': ...
    def floor(self, *args: Any, **kwargs: Any) -> "Vector": ...
    def floordiv(self, other: Any) -> "VectorInt32": ...
    def fract(self, *args: Any, **kwargs: Any) -> "Vector": ...
    @staticmethod
    def from_buffer(buffer: Any) -> 'Vector32': ...
    @staticmethod
    def from_numpy(arr: Any) -> 'Array': ...
    @staticmethod
    def full(n: int, val: Any) -> 'Array': ...
    def gt_mask(self, val: Any) -> 'Vector': ...
    def head(self, n: int) -> "VectorInt32": ...
    def hypot_scalar(self, y: Any) -> 'Vector': ...
    def into_array(self, *args: Any, **kwargs: Any) -> "Array": ...
    def is_integer(self, *args: Any, **kwargs: Any) -> "VectorBool": ...
    def is_negative(self, *args: Any, **kwargs: Any) -> "VectorBool": ...
    def is_positive(self, *args: Any, **kwargs: Any) -> "VectorBool": ...
    def is_prime(self, *args: Any, **kwargs: Any) -> "VectorBool": ...
    def is_zero(self, *args: Any, **kwargs: Any) -> "VectorBool": ...
    def isfinite(self, *args: Any, **kwargs: Any) -> "VectorBool": ...
    def isinf(self, *args: Any, **kwargs: Any) -> "VectorBool": ...
    def isnan(self, *args: Any, **kwargs: Any) -> "VectorBool": ...
    def lazy(self, *args: Any, **kwargs: Any) -> Any: ...
    def lerp_scalar(self, other: Any, t: Any) -> 'Array': ...
    def log(self, *args: Any, **kwargs: Any) -> "Vector": ...
    def log10(self, *args: Any, **kwargs: Any) -> "Vector": ...
    def log1p(self, *args: Any, **kwargs: Any) -> "Vector": ...
    def log2(self, *args: Any, **kwargs: Any) -> "Vector": ...
    def lt_mask(self, val: Any) -> 'Vector': ...
    def map(self, f: Any) -> 'Vector': ...
    def max(self, *args: Any, **kwargs: Any) -> float: ...
    def min(self, *args: Any, **kwargs: Any) -> float: ...
    def modulo(self, other: Any) -> "VectorInt32": ...
    def mul(self, other: Any) -> "VectorInt32": ...
    def mul_(self, other: Any) -> 'Tensor': ...
    def mul_scalar(self, s: Any) -> 'Vector': ...
    def mul_scalar_(self, s: Any) -> None: ...
    def mul_vec(self, other: Any) -> "VectorInt32": ...
    @staticmethod
    def multi_filter_where(vectors: Any, conditions: Any, mode: str = "all") -> List['Vector']: ...
    ndim: int
    @staticmethod
    def ones(n: int) -> 'Array': ...
    def pow(self, exp: int) -> "VectorInt32": ...
    def pow_scalar(self, exp: int) -> "VectorInt32": ...
    def prod(self, *args: Any, **kwargs: Any) -> int: ...
    @staticmethod
    def range(start: int, stop: Optional[int] = None, step: Any = None) -> 'Array': ...
    def recip(self, *args: Any, **kwargs: Any) -> "Vector": ...
    def reverse(self, *args: Any, **kwargs: Any) -> "VectorInt32": ...
    def round(self, *args: Any, **kwargs: Any) -> "Vector": ...
    def searchsorted(self, values: Any) -> Any: ...
    shape: Tuple[int, ...]
    def sigmoid(self, *args: Any, **kwargs: Any) -> "Vector": ...
    def signum(self, *args: Any, **kwargs: Any) -> "Vector": ...
    def sin(self, *args: Any, **kwargs: Any) -> "Vector": ...
    def sinh(self, *args: Any, **kwargs: Any) -> "Vector": ...
    size: int
    def softmax(self, *args: Any, **kwargs: Any) -> "Vector": ...
    def sort(self, *args: Any, **kwargs: Any) -> "VectorInt32": ...
    def sort_desc(self, *args: Any, **kwargs: Any) -> "VectorInt32": ...
    def sqrt(self, *args: Any, **kwargs: Any) -> "Vector": ...
    def standardize(self, *args: Any, **kwargs: Any) -> "Vector": ...
    def sub(self, other: Any) -> "VectorInt32": ...
    def sub_(self, other: Any) -> 'Tensor': ...
    def sub_scalar(self, s: Any) -> 'Vector': ...
    def sub_scalar_(self, s: Any) -> None: ...
    def sub_vec(self, other: Any) -> "VectorInt32": ...
    def sum(self, *args: Any, **kwargs: Any) -> int: ...
    @staticmethod
    def sum_range(start_or_stop: Any, stop: Optional[int] = None, step: float = 1.0) -> float: ...
    def tail(self, n: int) -> "VectorInt32": ...
    def tan(self, *args: Any, **kwargs: Any) -> "Vector": ...
    def tanh(self, *args: Any, **kwargs: Any) -> "Vector": ...
    def to_f32(self, *args: Any, **kwargs: Any) -> "Vector32": ...
    def to_f64(self, *args: Any, **kwargs: Any) -> "Vector": ...
    def to_list(self, *args: Any, **kwargs: Any) -> list: ...
    def to_numpy(self) -> Any: ...
    def tolist(self, *args: Any, **kwargs: Any) -> list: ...
    def topk(self, k: int) -> Tuple['VectorInt', List[int]]: ...
    def trunc(self, *args: Any, **kwargs: Any) -> "Vector": ...
    def unique(self, *args: Any, **kwargs: Any) -> "VectorInt32": ...
    def vmax(self, *args: Any, **kwargs: Any) -> float: ...
    def vmin(self, *args: Any, **kwargs: Any) -> float: ...
    def vsum(self, *args: Any, **kwargs: Any) -> int: ...
    def where_(self, mask: Any, other: Any) -> 'Vector': ...
    @staticmethod
    def zeros(n: int) -> 'Array': ...
    def zip_map(self, other: Any, f: Any) -> 'Vector': ...
Int32Vector = VectorInt32  # alias of VectorInt32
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
def seed(seed: Optional[int]) -> Any:
    """
    numpy-style alias of `manual_seed`.
    """
    ...