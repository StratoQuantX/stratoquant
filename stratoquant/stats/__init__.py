"""
stratoquant.stats
=================
Statistical tests for financial time series.

Every test returns a dict with at least ``test_statistic`` (or the test's named
statistic), ``p_value`` and a boolean conclusion at the chosen ``alpha``.
``verbose=True`` prints a short report.
"""

from .causality import granger_causality_test
from .cointegration import cointegration_test
from .normality import jarque_bera_test, shapiro_wilk_test
from .stationarity import adf_test, kpss_test, pp_test

__all__ = [
    "adf_test",
    "kpss_test",
    "pp_test",
    "cointegration_test",
    "granger_causality_test",
    "jarque_bera_test",
    "shapiro_wilk_test",
]
