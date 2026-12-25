"""Result types layered over the compiled functions.

The extension registers its own module objects as ``rmath.stats`` and friends,
so the ``rmath/<name>/__init__.py`` files never run. Python-level additions have
to be attached to those module objects from here.
"""
from collections import namedtuple

from ._rmath import stats as _stats

_anova_oneway = _stats.anova_oneway


class AnovaResult(namedtuple("AnovaResult", "statistic df_between df_within")):
    """Result of :func:`rmath.stats.anova_oneway`.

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
    return AnovaResult(*_anova_oneway(groups))


_stats.AnovaResult = AnovaResult
_stats.anova_oneway = anova_oneway
