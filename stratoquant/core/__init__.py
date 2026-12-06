"""
stratoquant.core
================
Shared building blocks used by every other subpackage.

Nothing in ``core`` imports from another ``stratoquant`` subpackage, so any
module may depend on it without creating cycles.
"""

from .constants import (
    CALENDAR_DAYS_PER_YEAR,
    DEFAULT_RISK_FREE_RATE,
    PERIODS_PER_YEAR,
    TRADING_DAYS_PER_YEAR,
    periods_per_year,
)
from .timeseries import log_returns, simple_returns
from .validation import (
    broadcast_inputs,
    check_option_type,
    check_positive,
    require_columns,
    scalar_or_array,
)

__all__ = [
    "CALENDAR_DAYS_PER_YEAR",
    "DEFAULT_RISK_FREE_RATE",
    "PERIODS_PER_YEAR",
    "TRADING_DAYS_PER_YEAR",
    "periods_per_year",
    "log_returns",
    "simple_returns",
    "broadcast_inputs",
    "check_option_type",
    "check_positive",
    "require_columns",
    "scalar_or_array",
]
