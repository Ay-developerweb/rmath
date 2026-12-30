# Synthetic tables

`rmath.synth.Table` makes a table of invented but realistic numeric data. Use it to test code, to practise model training, or in place of data you cannot share.

```python
from rmath import synth

t = synth.Table(rows=1000, seed=42)
t.normal("age", mean=35, std=10, low=18, high=70, integer=True)
t.category("plan", weights=[7, 2, 1])   # codes 0, 1, 2
t.column("income", lambda age: 1000 + 90 * age, noise=400)
# older customers leave less often
t.boolean("left", lambda age: 0.6 - 0.008 * age)
t.missing("income", 0.05)

print(t.head())
t.to_csv("customers.csv")
```

## Columns

| Method | Column type |
|---|---|
| `normal(name, mean, std, low=None, high=None, integer=False)` | `Vector` or `VectorInt` |
| `uniform(name, low, high)` | `Vector` |
| `integer(name, low, high)` (both ends included) | `VectorInt` |
| `category(name, weights)` | `VectorInt` of codes from 0 |
| `boolean(name, probability)` | `VectorBool` |
| `column(name, formula, noise=0.0, low=None, high=None, integer=False)` | `Vector` or `VectorInt` |

A formula's argument names choose the columns it reads. It follows the rules of [`scalar.compile`](/api/compile): use `scalar.where` in place of `if`.

## Imperfections

- `missing(name, fraction)` blanks some rows. The column becomes a `Vector` with `nan`.
- `outliers(name, fraction, scale=5.0)` moves some values `scale` standard deviations away.

## Reading the result

- `t["age"]` returns the column.
- `t.head(n)`, `t.to_array(names)`, `t.to_tensor(names)`.
- `t.to_csv(path)` writes True/False as 1/0, so `Array.load_csv_with_header` can read the file back.
- `t.to_csv(path, labels={"plan": ["free", "pro", "team"]})` writes category codes as text. The table and its arrays stay numeric. A file with text columns cannot be read back with `load_csv_with_header`.

## With pandas

Columns are numbers or True/False. Do text work in pandas or Polars:

```python
import pandas as pd

df = pd.DataFrame(t.columns)          # int64, float64 and bool columns
df["plan"] = df["plan"].map({0: "free", 1: "pro", 2: "team"})
```
