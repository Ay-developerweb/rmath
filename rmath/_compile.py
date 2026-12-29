"""`rmath.scalar.compile`: write a formula like scalar code, run it all in Rust."""
import inspect
import numbers

from ._rmath import Scalar, _eval_program
from .array import Array
from .vector import Vector


class _Tape:
    def __init__(self):
        self.program = []

    def emit(self, op, a=0, b=0, value=0.0):
        self.program.append((op, a, b, value))
        return _Expr(self, len(self.program) - 1)


def _is_number(value):
    return isinstance(value, (numbers.Real, Scalar))


def _unary(op):
    def method(self):
        return self._tape.emit(op, self._index)
    method.__name__ = op
    return method


def _binary(op, reflected=False):
    def method(self, other):
        other = self._lift(other)
        if other is None:
            return NotImplemented
        a, b = (other, self) if reflected else (self, other)
        return self._tape.emit(op, a._index, b._index)
    method.__name__ = op
    return method


def _named_binary(op):
    def method(self, other):
        return self._tape.emit(op, self._index, self._require(other)._index)
    method.__name__ = op
    return method


class _Expr:
    """Stands for one value while the formula is being recorded."""

    __slots__ = ("_tape", "_index")
    __array_ufunc__ = None  # makes NumPy scalars defer to the reflected operators
    __hash__ = None

    def __init__(self, tape, index):
        self._tape = tape
        self._index = index

    def _lift(self, value):
        if isinstance(value, _Expr):
            if value._tape is not self._tape:
                raise ValueError("cannot mix values from different compiled functions")
            return value
        if _is_number(value):
            return self._tape.emit("const", value=float(value))
        return None

    def _require(self, value):
        lifted = self._lift(value)
        if lifted is None:
            raise TypeError(f"unsupported operand in a compiled function: {type(value).__name__}")
        return lifted

    __add__, __radd__ = _binary("add"), _binary("add", True)
    __sub__, __rsub__ = _binary("sub"), _binary("sub", True)
    __mul__, __rmul__ = _binary("mul"), _binary("mul", True)
    __truediv__, __rtruediv__ = _binary("div"), _binary("div", True)
    __floordiv__, __rfloordiv__ = _binary("floordiv"), _binary("floordiv", True)
    __mod__, __rmod__ = _binary("mod"), _binary("mod", True)
    __pow__, __rpow__ = _binary("pow"), _binary("pow", True)
    __neg__ = _unary("neg")
    __abs__ = _unary("abs")

    def __pos__(self):
        return self

    abs, sqrt, cbrt = _unary("abs"), _unary("sqrt"), _unary("cbrt")
    sin, cos, tan = _unary("sin"), _unary("cos"), _unary("tan")
    asin, acos, atan = _unary("asin"), _unary("acos"), _unary("atan")
    sinh, cosh, tanh = _unary("sinh"), _unary("cosh"), _unary("tanh")
    asinh, acosh, atanh = _unary("asinh"), _unary("acosh"), _unary("atanh")
    exp, exp2, expm1 = _unary("exp"), _unary("exp2"), _unary("expm1")
    log2, log10, log1p = _unary("log2"), _unary("log10"), _unary("log1p")
    floor, ceil, trunc = _unary("floor"), _unary("ceil"), _unary("trunc")
    round, fract, signum = _unary("round"), _unary("fract"), _unary("signum")
    pow, atan2, hypot = _named_binary("pow"), _named_binary("atan2"), _named_binary("hypot")

    def log(self, base=None):
        natural = self._tape.emit("ln", self._index)
        if base is None:
            return natural
        return natural / self._require(base).log()

    def clamp(self, low, high):
        lower = self._tape.emit("clamp_low", self._index, self._require(low)._index)
        return self._tape.emit("clamp_high", lower._index, self._require(high)._index)

    def lerp(self, other, t):
        return self + (self._require(other) - self) * t

    def _no_value(self, *_):
        raise TypeError(
            "a compiled function has no value while it is recorded: use methods such as "
            "x.sin() instead of math.sin(x), and do not branch on x"
        )

    __bool__ = __float__ = __int__ = __index__ = _no_value
    __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = _no_value


def _as_vector(value):
    if isinstance(value, Vector):
        return value
    if getattr(value, "ndim", 1) != 1:
        raise ValueError("compiled functions take 1-D inputs")
    if isinstance(value, Array):
        return Vector(value.to_flat_list())
    if type(value).__module__ == "numpy":
        import numpy  # already loaded, since the caller passed one of its arrays

        # Copies the buffer directly, far faster than going through a list.
        return Vector.from_numpy(numpy.ascontiguousarray(value, dtype=numpy.float64))
    if hasattr(value, "tolist"):
        return Vector(value.tolist())
    return Vector(list(value))


class Compiled:
    """A recorded formula. Call it with numbers or 1-D sequences of equal length."""

    def __init__(self, program, arity, name):
        self._program = program
        self._arity = arity
        self.__name__ = name

    def __call__(self, *args):
        if len(args) != self._arity:
            raise TypeError(f"{self.__name__} takes {self._arity} arguments, got {len(args)}")
        vectors = [None if _is_number(a) else _as_vector(a) for a in args]
        lengths = {len(v) for v in vectors if v is not None}
        if len(lengths) > 1:
            raise ValueError("all inputs must have the same length")
        length = lengths.pop() if lengths else 1
        inputs = [Vector.full(length, float(a)) if v is None else v for a, v in zip(args, vectors)]
        result = _eval_program(self._program, inputs, length)
        if all(v is None for v in vectors):
            return result.to_list()[0]
        return result


def compile(function):
    """Record `function` once and return a version of it that runs in Rust.

    Operators and methods such as `x.sin()` are recorded. The function cannot
    branch on its arguments. Results follow float rules: invalid inputs give
    `nan` or `inf` instead of raising.

    Example:
        >>> f = rmath.scalar.compile(lambda x: x.sin() * x + 1)
        >>> f([0.0, 1.0, 2.0])
    """
    parameters = inspect.signature(function).parameters.values()
    positional = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    if not parameters or any(p.kind not in positional for p in parameters):
        raise TypeError("compile needs a function with one or more positional arguments")
    tape = _Tape()
    arguments = [tape.emit("input", i) for i in range(len(parameters))]
    result = function(*arguments)
    if _is_number(result):
        result = tape.emit("const", value=float(result))
    else:
        result = arguments[0]._require(result)
    tape.emit("copy", result._index)
    return Compiled(tape.program, len(arguments), getattr(function, "__name__", "compiled"))
