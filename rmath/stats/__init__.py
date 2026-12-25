"""
rmath.stats — Industrial-strength Statistical Analysis.

Powered by a parallelized Rust engine for high-throughput computation.
Features include:
    - Descriptive stats: mean, variance, std_dev, skewness, kurtosis.
    - Inferential engines: t-test, f-test, and p-value approximations.
    - Vectorized operations for large-scale data processing.
"""
from collections import namedtuple as _namedtuple

from .._rmath import stats as _stats

for name in dir(_stats):
    if not name.startswith('_'):
        globals()[name] = getattr(_stats, name)


class AnovaResult(_namedtuple("AnovaResult", "statistic df_between df_within")):
    """Result of :func:`anova_oneway`.

    Unpacks as ``(statistic, df_between, df_within)``; the p-value is the
    ``pvalue`` attribute.
    """

    def __new__(cls, statistic, df_between, df_within, pvalue):
        self = super().__new__(cls, statistic, df_between, df_within)
        self.pvalue = pvalue
        return self

    def __getnewargs__(self):
        return (*self, self.pvalue)

    def __repr__(self):
        return (f"AnovaResult(statistic={self.statistic!r}, pvalue={self.pvalue!r}, "
                f"df_between={self.df_between!r}, df_within={self.df_within!r})")


def anova_oneway(groups):
    """Perform a one-way ANOVA across two or more groups.

    >>> result = anova_oneway([[1, 2, 3], [4, 5, 6]])
    >>> f, df_between, df_within = result
    >>> significant = result.pvalue < 0.05
    """
    return AnovaResult(*_stats.anova_oneway(groups))
