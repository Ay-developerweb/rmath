import click

from . import stats as stats_mod
from . import csv_tool as csv_mod
from . import matrix as matrix_mod
from . import fft_tool as fft_mod
from . import random_gen as random_mod
from . import calc as calc_mod
from . import bench as bench_mod
from . import ml as ml_mod


@click.group()
def cli():
    """rmt — rmath CLI toolkit for statistics, CSV, matrix ops, and more."""


@cli.group()
def stats():
    """Statistical analysis toolkit."""


@stats.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--json", "as_json", is_flag=True, help="Output as JSON")
def describe(file, as_json):
    """Describe a CSV dataset (count, mean, std, min, 25%, 50%, 75%, max)."""
    stats_mod.describe(file, as_json)


@stats.command()
@click.argument("file_a", type=click.Path(exists=True))
@click.argument("file_b", type=click.Path(exists=True))
@click.option("--json", "as_json", is_flag=True, help="Output as JSON")
def ttest(file_a, file_b, as_json):
    """Independent two-sample t-test between two CSV files."""
    stats_mod.ttest(file_a, file_b, as_json)


@stats.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--json", "as_json", is_flag=True, help="Output as JSON")
def corr(file, as_json):
    """Pearson correlation matrix of columns in a CSV file."""
    stats_mod.corr(file, as_json)


@stats.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--json", "as_json", is_flag=True, help="Output as JSON")
def covariance(file, as_json):
    """Covariance matrix of columns in a CSV file."""
    stats_mod.covariance(file, as_json)


@stats.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--output", "-o", type=click.Path(), default=None, help="Output CSV file")
@click.option("--method", type=click.Choice(["minmax", "zscore"]), default="minmax", help="Normalization method")
def normalize(file, output, method):
    """Normalize columns (minmax or zscore)."""
    stats_mod.normalize(file, output, method)


@stats.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--bins", default=10, type=int, help="Number of bins")
@click.option("--column", default=None, type=str, help="Column name or index")
def histogram(file, bins, column):
    """Generate histogram of a column."""
    stats_mod.histogram(file, bins, column)


@cli.group()
def csv():
    """CSV analytics toolkit."""


@csv.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--json", "as_json", is_flag=True, help="Output as JSON")
def describe(file, as_json):
    """Describe a CSV file (summary statistics for all columns)."""
    csv_mod.describe(file, as_json)


@csv.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--json", "as_json", is_flag=True, help="Output as JSON")
def corr(file, as_json):
    """Pairwise column correlation matrix."""
    csv_mod.corr(file, as_json)


@csv.command()
@click.argument("file", type=click.Path(exists=True))
@click.argument("output", type=click.Path())
@click.option("--method", type=click.Choice(["minmax", "zscore"]), default="minmax")
def normalize(file, output, method):
    """Normalize numeric columns to [0,1] or z-scores."""
    csv_mod.normalize(file, output, method)


@csv.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--output", "-o", type=click.Path(), default=None)
def zscore(file, output):
    """Convert columns to z-scores."""
    csv_mod.zscore(file, output)


@csv.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--output", "-o", type=click.Path(), default=None)
def standardize(file, output):
    """Standardize columns (zero mean, unit variance)."""
    csv_mod.standardize(file, output)


@cli.group()
def matrix():
    """Matrix operations (linear algebra)."""


@matrix.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--json", "as_json", is_flag=True, help="Output as JSON")
def inverse(file, as_json):
    """Compute matrix inverse."""
    matrix_mod.inverse(file, as_json)


@matrix.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--json", "as_json", is_flag=True, help="Output as JSON")
def eig(file, as_json):
    """Compute eigenvalues and eigenvectors."""
    matrix_mod.eig(file, as_json)


@matrix.command()
@click.argument("file_a", type=click.Path(exists=True))
@click.argument("file_b", type=click.Path(exists=True))
@click.option("--json", "as_json", is_flag=True, help="Output as JSON")
def solve(file_a, file_b, as_json):
    """Solve linear system Ax = b."""
    matrix_mod.solve(file_a, file_b, as_json)


@matrix.command()
@click.argument("file_a", type=click.Path(exists=True))
@click.argument("file_b", type=click.Path(exists=True))
@click.option("--json", "as_json", is_flag=True, help="Output as JSON")
def multiply(file_a, file_b, as_json):
    """Multiply two matrices."""
    matrix_mod.multiply(file_a, file_b, as_json)


@cli.group()
def fft():
    """Signal processing with FFT."""


@fft.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--json", "as_json", is_flag=True)
def transform(file, as_json):
    """Compute FFT of a signal."""
    fft_mod.fft_cmd(file, as_json)


@fft.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--json", "as_json", is_flag=True)
def ifft(file, as_json):
    """Compute inverse FFT."""
    fft_mod.ifft_cmd(file, as_json)


@fft.command()
@click.argument("file", type=click.Path(exists=True))
def spectrum(file):
    """Compute power spectrum from a WAV file or signal CSV."""
    fft_mod.spectrum(file)


@cli.group()
def random():
    """Random data generation."""


@random.command()
@click.option("--rows", default=100, type=int, help="Number of rows")
@click.option("--cols", default=10, type=int, help="Number of columns")
@click.option("--mean", default=0.0, type=float, help="Mean")
@click.option("--std", default=1.0, type=float, help="Standard deviation")
@click.option("--output", "-o", type=click.Path(), default=None, help="Output CSV file")
def normal(rows, cols, mean, std, output):
    """Generate normally distributed random data."""
    random_mod.normal(rows, cols, mean, std, output)


@random.command()
@click.option("--rows", default=100, type=int, help="Number of rows")
@click.option("--cols", default=10, type=int, help="Number of columns")
@click.option("--low", default=0.0, type=float)
@click.option("--high", default=1.0, type=float)
@click.option("--output", "-o", type=click.Path(), default=None, help="Output CSV file")
def uniform(rows, cols, low, high, output):
    """Generate uniformly distributed random data."""
    random_mod.uniform(rows, cols, low, high, output)


@cli.command()
@click.argument("expression", nargs=-1, required=True)
def calc(expression):
    """Evaluate a mathematical expression."""
    expr = " ".join(expression)
    calc_mod.evaluate(expr)


@cli.group()
def bench():
    """CPU benchmark using rmath."""


@bench.command()
@click.option("--json", "as_json", is_flag=True)
def matrix(as_json):
    """Benchmark matrix operations."""
    bench_mod.matrix_bench(as_json=as_json)


@cli.group()
def ml():
    """Machine learning workflows."""


@ml.command()
@click.argument("train_file", type=click.Path(exists=True))
@click.option("--output", "-o", type=click.Path(), default="model.bin")
@click.option("--target", default=None, help="Target column name or index")
def train_linear(train_file, output, target):
    """Train a linear regression model."""
    ml_mod.train_linear(train_file, output, target)


@ml.command()
@click.argument("model_file", type=click.Path(exists=True))
@click.argument("test_file", type=click.Path(exists=True))
@click.option("--output", "-o", type=click.Path(), default=None)
def predict(model_file, test_file, output):
    """Make predictions with a trained model."""
    ml_mod.predict(model_file, test_file, output)


@ml.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--output", "-o", type=click.Path(), default=None)
def normalize(file, output):
    """Normalize features for ML."""
    ml_mod.normalize(file, output)


def main():
    cli()


if __name__ == "__main__":
    main()
