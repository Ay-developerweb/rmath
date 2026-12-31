"""Make synthetic numeric tables: describe the columns, get back rows of data.

Columns are numbers or True/False. Category names can be added when writing a CSV.

Example:
    >>> from rmath import synth
    >>> t = synth.Table(rows=1000, seed=42)
    >>> t.normal("age", mean=35, std=10, low=18, high=70, integer=True)
    >>> t.category("plan", weights=[7, 2, 1])   # codes 0, 1, 2
    >>> t.column("income", lambda age: 1000 + 90 * age, noise=400)
    >>> t.missing("income", 0.05)
    >>> print(t.head())
"""
import csv
import inspect
import math
import operator
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Union

from ._compile import compile as _compile, where as _where
from ._rmath import _check_fits, _column_stack, _nonzero
from .array import Array, Generator, Tensor
from .vector import Vector, VectorBool, VectorInt

Column = Union[Vector, VectorInt, VectorBool]


class Table:
    """A table of synthetic data with `rows` rows.

    Each method adds or changes one column and returns the table, so calls can
    be chained. The same `seed` and the same calls give the same table.
    Read a column with `table["name"]`.
    """

    def __init__(self, rows: int, seed: Optional[int] = None) -> None:
        rows = operator.index(rows)
        if rows < 0:
            raise ValueError("rows must be >= 0")
        self.rows = rows
        self.columns: Dict[str, Column] = {}
        self._codes: Dict[str, int] = {}  # category column: number of codes
        self._random = Generator(seed)

    # -- new columns -------------------------------------------------------

    def normal(self, name: str, mean: float, std: float, low: Optional[float] = None,
               high: Optional[float] = None, integer: bool = False) -> "Table":
        """Numbers clustered around `mean`, such as heights or ages."""
        self._new(name)
        values = Vector(self._random.normal(mean, std, self.rows))
        return self._number(name, values, low, high, integer)

    def uniform(self, name: str, low: float, high: float) -> "Table":
        """Numbers spread evenly between `low` and `high`."""
        self._new(name)
        self.columns[name] = Vector(self._random.uniform(low, high, self.rows))
        return self

    def integer(self, name: str, low: int, high: int) -> "Table":
        """Whole numbers from `low` to `high`, both included."""
        self._new(name)
        if high >= 2**63 - 1:
            raise ValueError("high must be below 2**63 - 1")
        self.columns[name] = self._random.integers(low, high + 1, self.rows)
        return self

    def category(self, name: str, weights: Sequence[float]) -> "Table":
        """A code from 0 to `len(weights) - 1`, picked in proportion to its
        weight. Map the codes to names yourself, for example with pandas."""
        self._new(name)
        weights = list(weights)
        self.columns[name] = self._random.categorical(weights, self.rows)
        self._codes[name] = len(weights)
        return self

    def boolean(self, name: str, probability: Union[float, Callable]) -> "Table":
        """True/False. `probability` is a number, or a formula of other columns
        that gives the chance of True for each row."""
        self._new(name)
        if not callable(probability):
            self.columns[name] = self._random.bernoulli(probability, self.rows)
            return self
        chances = self._formula(probability)
        if _compile(lambda p: _where((p >= 0) & (p <= 1), 0.0, 1.0))(chances).sum():
            raise ValueError(f"column {name!r}: the formula must give chances from 0 to 1")
        draws = Vector(self._random.uniform(0.0, 1.0, self.rows))
        self.columns[name] = _nonzero(_compile(lambda u, p: u < p)(draws, chances))
        return self

    def column(self, name: str, formula: Callable, noise: float = 0.0, low: Optional[float] = None,
               high: Optional[float] = None, integer: bool = False) -> "Table":
        """A column worked out from others. The formula's argument names say
        which columns it reads; `noise` adds random scatter.

        Categories arrive as their positions and True/False as 1 and 0. The
        formula follows the rules of `rmath.scalar.compile`.
        """
        self._new(name)
        if not noise >= 0:
            raise ValueError("noise must be >= 0")
        values = self._formula(formula)
        if noise:
            values = values.add_vec(Vector(self._random.normal(0.0, noise, self.rows)))
        return self._number(name, values, low, high, integer)

    # -- imperfections -----------------------------------------------------

    def missing(self, name: str, fraction: float) -> "Table":
        """Blank out about `fraction` of a column. The column becomes a
        `Vector` with NaN in the blank rows."""
        values = self._floats(name)
        blank = Vector(self._random.bernoulli(fraction, self.rows))
        self.columns[name] = _compile(lambda x, b: _where(b > 0, math.nan, x))(values, blank)
        return self

    def outliers(self, name: str, fraction: float, scale: float = 5.0) -> "Table":
        """Push about `fraction` of a numeric column `scale` standard deviations
        up or down."""
        if not (scale >= 0 and math.isfinite(scale)):
            raise ValueError("scale must be finite and >= 0")
        column = self[name]
        if name in self._codes or isinstance(column, VectorBool):
            raise ValueError("outliers needs a numeric column")
        values = self._floats(name)
        known = max(_compile(lambda x: _where(x == x, 1.0, 0.0))(values).sum(), 1.0)
        mean = _compile(lambda x: _where(x == x, x, 0.0))(values).sum() / known
        squares = _compile(lambda x: _where(x == x, (x - mean) * (x - mean), 0.0))(values).sum()
        spread = scale * math.sqrt(squares / known)
        chosen = Vector(self._random.bernoulli(fraction, self.rows))
        up = Vector(self._random.bernoulli(0.5, self.rows))
        push = _compile(lambda x, c, u: _where(c > 0, x + _where(u > 0, spread, -spread), x))
        changed = push(values, chosen, up)
        if isinstance(column, VectorInt):
            changed = changed.round().astype("int64")
        self.columns[name] = changed
        return self

    # -- reading -----------------------------------------------------------

    def __getitem__(self, name: str) -> Column:
        if name not in self.columns:
            raise KeyError(f"no column {name!r}; columns are {list(self.columns)}")
        return self.columns[name]

    def __len__(self) -> int:
        return self.rows

    def to_array(self, names: Optional[Sequence[str]] = None) -> Array:
        """A `rows x columns` Array of the named columns (default: all)."""
        names = list(self.columns) if names is None else names
        return _column_stack([self._floats(n) for n in names])

    def to_tensor(self, names: Optional[Sequence[str]] = None) -> Tensor:
        """`to_array` as a `Tensor`, ready for `rmath.nn`."""
        return Tensor(self.to_array(names))

    def head(self, n: int = 5) -> str:
        """The first `n` rows as text."""
        if n < 0:
            raise ValueError("n must be >= 0")
        names = list(self.columns)
        rows = [names] + self._rows(0, min(n, self.rows))
        widths = [max(len(row[i]) for row in rows) for i in range(len(names))]
        return "\n".join("  ".join(cell.rjust(w) for cell, w in zip(row, widths)) for row in rows)

    def to_csv(self, path: str, labels: Optional[Mapping[str, Sequence[str]]] = None) -> None:
        """Write the table to a CSV file. True/False become 1/0 and blank values
        are left empty.

        `labels` writes a category column as text, without changing the table:
        `labels={"plan": ["free", "pro", "team"]}` writes code 0 as "free".
        """
        labels = labels or {}
        names = list(self.columns)
        for name, texts in labels.items():
            if name not in self._codes:
                raise ValueError(f"labels: {name!r} is not a category column")
            if len(texts) != self._codes[name]:
                raise ValueError(f"labels: {name!r} needs {self._codes[name]} labels, got {len(texts)}")
        with open(path, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(names)
            # In batches, so the text of a large table is not all held at once.
            for start in range(0, self.rows, 100_000):
                rows = self._rows(start, min(start + 100_000, self.rows), full=True)
                for name, texts in labels.items():
                    position = names.index(name)
                    for row in rows:
                        if row[position]:
                            row[position] = str(texts[int(float(row[position]))])
                writer.writerows(rows)

    def __repr__(self) -> str:
        return f"Table(rows={self.rows})\n{self.head()}"

    # -- helpers -----------------------------------------------------------

    def _new(self, name: str) -> None:
        if name in self.columns:
            raise ValueError(f"column {name!r} already exists")

    def _floats(self, name: str) -> Vector:
        return _vector(self[name])

    def _formula(self, formula: Callable) -> Vector:
        names = list(inspect.signature(formula).parameters)
        compiled = _compile(formula)
        return compiled(*[self._floats(n) for n in names])

    def _number(self, name, values, low, high, integer) -> "Table":
        low = -math.inf if low is None else low
        high = math.inf if high is None else high
        if not low <= high:
            raise ValueError("low must not be above high")
        if low != -math.inf or high != math.inf:
            values = values.clamp(low, high)
        if integer:
            limit = 2.0**63
            if _compile(lambda x: _where((x >= -limit) & (x < limit), 0.0, 1.0))(values).sum():
                raise ValueError(f"column {name!r} has blank or too large values, so cannot be whole numbers")
            values = values.round().astype("int64")
        self.columns[name] = values
        return self

    def _rows(self, start: int, stop: int, full: bool = False) -> List[List[str]]:
        cells = [[_text(v, full) for v in c[start:stop].to_list()] for c in self.columns.values()]
        return [list(row) for row in zip(*cells)]


def _text(value, full: bool) -> str:
    if value != value:
        return "" if full else "nan"
    if full and isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float) and not full:
        return f"{value:.2f}"
    return str(value)


# -- simulation ------------------------------------------------------------


def simulate(start: Mapping[str, float], rules: Mapping[str, Callable], steps: int, runs: int = 1000,
             random: Optional[Mapping[str, Callable]] = None, seed: Optional[int] = None,
             history: bool = False) -> "Simulation":
    """Play your own rules forward `steps` times, in `runs` independent runs.

    `start` gives each value's starting number. `random` says what to draw at
    every step, as `lambda g, n:` using a `Generator` and the number of runs.
    Each rule returns a value's next number; its argument names pick the values
    and draws it reads. All rules read the previous step. Rules follow
    `rmath.scalar.compile`, so use `scalar.where` in place of `if`.

    Only the latest values are kept, to save memory. Pass `history=True` to
    read every step with `sim[name]` or `chance(..., ever=True)`.

    Example:
        >>> sim = synth.simulate(
        ...     start={"cash": 1000},
        ...     random={"sales": lambda g, n: g.poisson(90, n)},
        ...     rules={"cash": lambda cash, sales: cash + 5 * sales - 450},
        ...     steps=30, runs=10_000, seed=42, history=True)
        >>> sim.chance(lambda cash: cash < 0, ever=True)
    """
    random = dict(random or {})
    steps, runs = operator.index(steps), operator.index(runs)
    if steps < 0 or runs < 1:
        raise ValueError("simulate needs steps >= 0 and runs >= 1")
    unknown = [n for n in rules if n not in start]
    if unknown:
        raise ValueError(f"rules for {unknown} have no starting value")
    shared = [n for n in random if n in start]
    if shared:
        raise ValueError(f"{shared} cannot be both a value and a random draw")

    compiled = {}
    for name, rule in rules.items():
        inputs = list(inspect.signature(rule).parameters)
        missing = [n for n in inputs if n not in start and n not in random]
        if missing:
            raise ValueError(f"rule for {name!r} reads unknown names {missing}")
        compiled[name] = (_compile(rule), inputs)

    if history:
        # Refused now, rather than running out of memory part way through.
        _check_fits(min((steps + 1) * runs * len(start), 2**62))

    generator = Generator(seed)
    state = {name: Vector.full(runs, float(value)) for name, value in start.items()}
    past = {name: [value] for name, value in state.items()}
    for _ in range(steps):
        draws = {}
        for name, draw in random.items():
            draws[name] = _vector(draw(generator, runs))
            if len(draws[name]) != runs:
                raise ValueError(f"random draw {name!r} must give {runs} values")
        known = {**state, **draws}
        state = {**state, **{name: formula(*[known[n] for n in inputs])
                             for name, (formula, inputs) in compiled.items()}}
        if history:
            for name, value in state.items():
                past[name].append(value)
    if not history:
        past = {name: [value] for name, value in state.items()}
    return Simulation(past, steps, runs, history)


class Simulation:
    """The result of `simulate`."""

    def __init__(self, values: Dict[str, List[Vector]], steps: int, runs: int, history: bool) -> None:
        self._values = values
        self._kept = history
        self.steps = steps
        self.runs = runs

    def __getitem__(self, name: str) -> Array:
        """A `runs x (steps + 1)` Array: one row per run. Needs `history=True`."""
        self._need_history()
        return _column_stack(self._values[name])

    def _need_history(self) -> None:
        if not self._kept:
            raise ValueError("only the final values were kept; call simulate with history=True")

    def final(self, name: str) -> Vector:
        """The value of `name` in every run after the last step."""
        return self._values[name][-1]

    def mean(self, name: str) -> float:
        return self.final(name).mean()

    def percentile(self, name: str, q: float) -> float:
        """The final value that `q` percent of runs do not exceed."""
        if not 0 <= q <= 100:
            raise ValueError("q must be between 0 and 100")
        return self.final(name).percentile(q)

    def chance(self, condition: Callable, ever: bool = False) -> float:
        """The share of runs where `condition` holds at the end, or with
        `ever=True`, at any step."""
        names = list(inspect.signature(condition).parameters)
        unknown = [n for n in names if n not in self._values]
        if unknown:
            raise ValueError(f"the condition reads unknown names {unknown}")
        compiled = _compile(condition)
        if ever:
            self._need_history()
        either = _compile(lambda a, b: _where((a > 0) | (b > 0) | (b < 0), 1.0, 0.0))
        hit = Vector.full(self.runs, 0.0)
        for step in range(self.steps + 1) if ever else [-1]:
            hit = either(hit, compiled(*[self._values[n][step] for n in names]))
        return hit.sum() / self.runs


def _vector(values) -> Vector:
    """Any rmath numbers, such as a random draw, as a `Vector`."""
    return values if isinstance(values, Vector) else Vector(values)
