import csv
import io
import math
import random
import struct

import pytest

from rmath import synth
from rmath.vector import Vector, VectorBool, VectorInt


def expected(names, columns, labels=None):
    """What Python's csv module writes for the same values."""
    labels = labels or {}
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(names)
    for row in zip(*[c.to_list() for c in columns]):
        cells = []
        for name, v in zip(names, row):
            if v != v:
                cells.append("")
            elif name in labels:
                cells.append(labels[name][int(v)])
            else:
                cells.append(str(int(v)) if isinstance(v, bool) else str(v))
        writer.writerow(cells)
    return out.getvalue().encode("utf-8")


def written(table, path, **kwargs):
    table.to_csv(path, **kwargs)
    return path.read_bytes()


def test_numbers_are_written_like_python(tmp_path):
    rng = random.Random(0)
    values = [0.0, -0.0, 1.0, -2.5, 0.1, 1 / 3, 1e-4, 1e-5, 1.5e-7, 1e15, 1e16, 1.2345e22,
              123456789.125, 5e-324, 1.7976931348623157e308, math.inf, -math.inf, math.nan]
    values += [struct.unpack("d", rng.randbytes(8))[0] for _ in range(100_000)] if hasattr(rng, "randbytes") else []
    values += [rng.uniform(-1e6, 1e6) for _ in range(50_000)]
    # Values exactly halfway between two shortest forms.
    values += [-2065594985630696.25, 2065594985630696.75]
    values += [rng.randrange(2**49, 2**52) + 0.25 * rng.randrange(4) for _ in range(20_000)]
    values += [rng.randrange(1, 2**53) * 2.0 ** rng.randrange(-30, 30) for _ in range(20_000)]
    t = synth.Table(len(values), seed=0)
    t.columns["x"] = Vector(values)
    t.columns["i"] = VectorInt([rng.randint(-2**63, 2**63 - 1) for _ in values])
    t.columns["b"] = VectorBool([rng.random() < 0.5 for _ in values])
    assert written(t, tmp_path / "a.csv") == expected(["x", "i", "b"], list(t.columns.values()))


def test_labels_and_names_are_quoted(tmp_path):
    t = synth.Table(200, seed=1)
    t.category("plan, type", [1, 1, 1]).missing("plan, type", 0.2)
    labels = {"plan, type": ['say "hi"', "a,b", "naïve\nline"]}
    got = written(t, tmp_path / "a.csv", labels=labels)
    assert got == expected(list(t.columns), list(t.columns.values()), labels)


@pytest.mark.parametrize("rows", [0, 1, 16_383, 16_384, 16_385, 700_000])
def test_row_order_across_pieces(tmp_path, rows):
    t = synth.Table(rows, seed=2)
    t.columns["n"] = VectorInt(list(range(rows)))
    assert written(t, tmp_path / "a.csv") == expected(["n"], [t["n"]])


def test_one_blank_column(tmp_path):
    t = synth.Table(3, seed=1).uniform("x", 0, 1).missing("x", 1.0)
    assert written(t, tmp_path / "a.csv") == b'x\r\n""\r\n""\r\n""\r\n'


def test_table_without_columns(tmp_path):
    assert written(synth.Table(5), tmp_path / "a.csv") == b"\r\n"


def test_unwritable_path(tmp_path):
    with pytest.raises(OSError):
        synth.Table(1).to_csv(tmp_path / "nowhere" / "a.csv")
