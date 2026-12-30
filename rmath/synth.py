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
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Union

from ._compile import compile as _compile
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
        values = Vector(self._random.normal(mean, std, self.rows).to_flat_list())
        return self._number(name, values, low, high, integer)

    def uniform(self, name: str, low: float, high: float) -> "Table":
        """Numbers spread evenly between `low` and `high`."""
        self._new(name)
        self.columns[name] = Vector(self._random.uniform(low, high, self.rows).to_flat_list())
        return self

    def integer(self, name: str, low: int, high: int) -> "Table":
        """Whole numbers from `low` to `high`, both included."""
        self._new(name)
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
        chances = self._formula(probability).to_list()
        draws = self._random.uniform(0.0, 1.0, self.rows).to_flat_list()
        self.columns[name] = VectorBool([u < p for u, p in zip(draws, chances)])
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
            values = values.add_vec(Vector(self._random.normal(0.0, noise, self.rows).to_flat_list()))
        return self._number(name, values, low, high, integer)

    # -- imperfections -----------------------------------------------------

    def missing(self, name: str, fraction: float) -> "Table":
        """Blank out about `fraction` of a column. The column becomes a
        `Vector` with NaN in the blank rows."""
        values = self._floats(name)
        blank = self._random.bernoulli(fraction, self.rows).to_list()
        self.columns[name] = Vector([math.nan if b else v for v, b in zip(values, blank)])
        return self

    def outliers(self, name: str, fraction: float, scale: float = 5.0) -> "Table":
        """Push about `fraction` of a numeric column `scale` standard deviations
        up or down."""
        column = self[name]
        if name in self._codes or isinstance(column, VectorBool):
            raise ValueError("outliers needs a numeric column")
        values = self._floats(name)
        known = [v for v in values if v == v]
        mean = math.fsum(known) / max(len(known), 1)
        spread = scale * math.sqrt(math.fsum((v - mean) ** 2 for v in known) / max(len(known), 1))
        chosen = self._random.bernoulli(fraction, self.rows).to_list()
        up = self._random.bernoulli(0.5, self.rows).to_list()
        changed = [v + (spread if u else -spread) if c else v for v, c, u in zip(values, chosen, up)]
        if isinstance(column, VectorInt):
            self.columns[name] = VectorInt([round(v) for v in changed])
        else:
            self.columns[name] = Vector(changed)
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
        columns = [self._floats(n) for n in (names or list(self.columns))]
        return Array([list(row) for row in zip(*columns)])

    def to_tensor(self, names: Optional[Sequence[str]] = None) -> Tensor:
        """`to_array` as a `Tensor`, ready for `rmath.nn`."""
        return Tensor(self.to_array(names))

    def head(self, n: int = 5) -> str:
        """The first `n` rows as text."""
        names = list(self.columns)
        rows = [names] + self._rows(min(n, self.rows))
        widths = [max(len(row[i]) for row in rows) for i in range(len(names))]
        return "\n".join("  ".join(cell.rjust(w) for cell, w in zip(row, widths)) for row in rows)

    def to_csv(self, path: str, labels: Optional[Mapping[str, Sequence[str]]] = None) -> None:
        """Write the table to a CSV file. True/False become 1/0 and blank values
        are left empty.

        `labels` writes a category column as text, without changing the table:
        `labels={"plan": ["free", "pro", "team"]}` writes code 0 as "free".
        """
        rows = self._rows(self.rows, full=True)
        names = list(self.columns)
        for name, texts in (labels or {}).items():
            if name not in self._codes:
                raise ValueError(f"labels: {name!r} is not a category column")
            if len(texts) != self._codes[name]:
                raise ValueError(f"labels: {name!r} needs {self._codes[name]} labels, got {len(texts)}")
            position = names.index(name)
            for row in rows:
                if row[position]:
                    row[position] = str(texts[int(float(row[position]))])
        with open(path, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(names)
            writer.writerows(rows)

    def __repr__(self) -> str:
        return f"Table(rows={self.rows})\n{self.head()}"

    # -- helpers -----------------------------------------------------------

    def _new(self, name: str) -> None:
        if name in self.columns:
            raise ValueError(f"column {name!r} already exists")

    def _floats(self, name: str) -> List[float]:
        return [float(v) for v in self[name].to_list()]

    def _formula(self, formula: Callable) -> Vector:
        names = list(inspect.signature(formula).parameters)
        compiled = _compile(formula)
        return compiled(*[Vector(self._floats(n)) for n in names])

    def _number(self, name, values, low, high, integer) -> "Table":
        low = -math.inf if low is None else low
        high = math.inf if high is None else high
        if not low <= high:
            raise ValueError("low must not be above high")
        numbers = [v if v != v else min(max(v, low), high) for v in values.to_list()]
        if integer:
            self.columns[name] = VectorInt([round(v) for v in numbers])
        else:
            self.columns[name] = Vector(numbers)
        return self

    def _rows(self, count: int, full: bool = False) -> List[List[str]]:
        cells = [[_text(v, full) for v in c.to_list()[:count]] for c in self.columns.values()]
        return [list(row) for row in zip(*cells)]


def _text(value, full: bool) -> str:
    if value != value:
        return "" if full else "nan"
    if full and isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float) and not full:
        return f"{value:.2f}"
    return str(value)
