import csv
import math

import pytest

import rmath
from rmath import synth
from rmath.array import Array, Tensor
from rmath.vector import Vector, VectorBool, VectorInt


def make(rows=20_000, seed=42):
    t = synth.Table(rows, seed=seed)
    t.normal("age", 35, 10, low=18, high=70, integer=True)
    t.category("plan", [7, 2, 1])
    t.integer("visits", 1, 3)
    t.column("income", lambda age: 1000 + 90 * age, noise=400)
    t.boolean("left", lambda age: 0.6 - 0.008 * age)
    return t


def test_types_and_ranges():
    t = make()
    assert rmath.synth is synth and len(t) == 20_000
    assert isinstance(t["age"], VectorInt) and isinstance(t["income"], Vector)
    assert isinstance(t["left"], VectorBool)
    ages = t["age"].to_list()
    assert min(ages) >= 18 and max(ages) <= 70
    assert set(t["visits"].to_list()) == {1, 2, 3}
    assert t["plan"].to_list().count(0) / len(t) == pytest.approx(0.7, abs=0.02)


def test_relationships():
    t = make()
    ages, income, left = (t[n].to_list() for n in ("age", "income", "left"))
    residual = [i - (1000 + 90 * a) for i, a in zip(income, ages)]
    assert sum(residual) / len(residual) == pytest.approx(0, abs=15)
    young = [x for x, a in zip(left, ages) if a < 30]
    old = [x for x, a in zip(left, ages) if a > 45]
    assert sum(young) / len(young) > sum(old) / len(old) + 0.1


def test_reproducible():
    assert make(100).head(100) == make(100).head(100)
    assert make(100).head(100) != make(100, seed=1).head(100)


def test_missing_and_outliers():
    t = make()
    t.outliers("income", 0.01, scale=8)
    t.missing("income", 0.1)
    t.missing("plan", 0.1)
    income = t["income"].to_list()
    assert sum(map(math.isnan, income)) / len(t) == pytest.approx(0.1, abs=0.01)
    assert any(math.isnan(v) for v in t["plan"].to_list())
    assert max(v for v in income if v == v) > 9000


def test_exports(tmp_path):
    t = make(50)
    t.missing("income", 0.5)
    assert tuple(t.to_array(["age", "income"]).shape) == (50, 2)
    assert isinstance(t.to_tensor(["age", "left"]), Tensor)
    path = tmp_path / "data.csv"
    t.to_csv(str(path))
    rows = list(csv.reader(path.open()))
    assert rows[0] == ["age", "plan", "visits", "income", "left"] and len(rows) == 51
    assert rows[1][1] in {"0", "1", "2"} and rows[1][4] in {"0", "1"}
    loaded, header = Array.load_csv_with_header(str(path))
    assert header == rows[0] and tuple(loaded.shape) == (50, 5)
    assert loaded.to_flat_list()[4::5] == [float(v) for v in t["left"].to_list()]
    assert "" in [r[3] for r in rows[1:]]
    assert repr(t).startswith("Table(rows=50)")


@pytest.mark.parametrize(
    "call,error",
    [
        (lambda t: t.uniform("age", 0, 1), ValueError),
        (lambda t: t["nope"], KeyError),
        (lambda t: t.column("x", lambda nope: nope), KeyError),
        (lambda t: t.category("x", [0, 0]), ValueError),
        (lambda t: t.outliers("plan", 0.1), ValueError),
        (lambda t: t.normal("x", 0, 1, low=2, high=1), ValueError),
        (lambda t: t.missing("age", 2), ValueError),
    ],
)
def test_invalid(call, error):
    with pytest.raises(error):
        call(make(10))


def test_csv_labels(tmp_path):
    t = make(50)
    t.missing("plan", 0.3)
    path = tmp_path / "named.csv"
    t.to_csv(str(path), labels={"plan": ["free", "pro", "team"]})
    plans = [r[1] for r in list(csv.reader(path.open()))[1:]]
    assert set(plans) <= {"free", "pro", "team", ""} and "" in plans and "free" in plans
    assert all(isinstance(v, float) for v in t["plan"].to_list())
    for bad in ({"age": ["a"]}, {"plan": ["a"]}, {"nope": ["a"]}):
        with pytest.raises(ValueError):
            t.to_csv(str(path), labels=bad)


def test_pandas_types():
    pd = pytest.importorskip("pandas")
    kinds = pd.DataFrame(make(10).columns).dtypes
    assert kinds["left"] == bool and kinds["age"] == "int64" and kinds["income"] == "float64"


def test_empty():
    assert make(0)["age"].to_list() == []


@pytest.mark.parametrize(
    "call,error",
    [
        (lambda t: synth.Table(2.5), TypeError),
        (lambda t: t.integer("x", 0, 2**63 - 1), ValueError),
        (lambda t: t.boolean("x", lambda age: age), ValueError),
        (lambda t: t.boolean("x", lambda age: age * math.nan), ValueError),
        (lambda t: t.column("x", lambda age: age * 1e300, integer=True), ValueError),
        (lambda t: t.outliers("age", 0.1, scale=math.nan), ValueError),
        (lambda t: t.outliers("age", 0.1, scale=-1), ValueError),
        (lambda t: t.head(-1), ValueError),
    ],
)
def test_rejected(call, error):
    with pytest.raises(error):
        call(make(10))


def test_no_names_gives_no_columns():
    assert make(4).to_array([]).to_flat_list() == []
