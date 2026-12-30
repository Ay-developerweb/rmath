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

Every method below belongs to the table and adds **one column**. The first argument is the column's name.

| Use this | When the value is | Example |
|---|---|---|
| `normal` | mostly near an average | height, age, exam score |
| `uniform` | any number in a range, all equally likely | discount rate, position on a map |
| `integer` | a whole number in a range | dice roll, number of children |
| `category` | one of a few kinds | subscription plan, region |
| `boolean` | yes or no | did the customer leave? |
| `column` | worked out from other columns | income that rises with age |

### `normal(name, mean, std)`

`mean` is the usual value and `std` is how far values spread from it. `low` and `high` cut off impossible values, and `integer=True` rounds.

```python
t.normal("age", mean=35, std=10, low=18, high=70, integer=True)
# 27, 37, 32, 48, ...   mostly between 25 and 45
```

### `uniform(name, low, high)`

```python
t.uniform("discount", 0.0, 0.3)
# 0.04, 0.27, 0.13, ...
```

### `integer(name, low, high)`

Both ends are included.

```python
t.integer("dice", 1, 6)
# 3, 6, 1, 1, ...
```

### `category(name, weights)`

One weight per kind. `[7, 2, 1]` gives about 70% code 0, 20% code 1 and 10% code 2. The column holds codes; names are added only when writing a CSV.

```python
t.category("plan", [7, 2, 1])
# 0, 0, 1, 0, 2, ...
```

### `boolean(name, probability)`

A number gives every row the same chance. A formula gives each row its own chance.

```python
t.boolean("newsletter", 0.4)                       # 40% True
t.boolean("left", lambda age: 0.6 - 0.008 * age)   # older people leave less
```

### `column(name, formula)`

The formula's argument names must be columns you have already added. `noise` scatters the result so it is not a perfect line.

```python
t.column("income", lambda age: 1000 + 90 * age, noise=400)
# age 30 gives about 3700, give or take 400
```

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

## Simulation

`synth.simulate` plays your own rules forward many times, to show how often each outcome happens.

```python
# A shop starts with 1,000 in cash, earns 5 per sale and pays 450 a day.
sim = synth.simulate(
    start={"cash": 1000},
    random={"sales": lambda g, n: g.poisson(90, n)},
    rules={"cash": lambda cash, sales: cash + 5 * sales - 450},
    steps=30, runs=10_000, seed=42, history=True)

sim.chance(lambda cash: cash < 0, ever=True)   # share of runs that ever run out
sim.percentile("cash", 5)                      # a bad month
sim.mean("cash")
```

- `random` names what to draw at each step, as `lambda g, n:` with a `Generator` and the number of runs.
- Each rule gives a value's next number. Its argument names pick the values and draws it reads, all from the previous step.
- `sim.final("cash")` is the last step of every run.
- Only the latest values are kept, to save memory. With `history=True`, `sim["cash"]` is an `Array` with one row per run, and `chance(..., ever=True)` works.
