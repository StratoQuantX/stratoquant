"""Market conventions shared across the library."""

TRADING_DAYS_PER_YEAR = 252
CALENDAR_DAYS_PER_YEAR = 365

#: Default annualized risk-free rate for performance metrics. Zero on purpose:
#: pass the rate you actually want rather than relying on a hidden assumption.
DEFAULT_RISK_FREE_RATE = 0.0

PERIODS_PER_YEAR = {
    "daily": TRADING_DAYS_PER_YEAR,
    "weekly": 52,
    "monthly": 12,
    "annual": 1,
}


def periods_per_year(freq: str) -> int:
    """Number of periods per year for a frequency label ('daily', 'weekly', ...)."""
    try:
        return PERIODS_PER_YEAR[freq]
    except KeyError:
        raise ValueError(
            f"freq must be one of {list(PERIODS_PER_YEAR)}, got '{freq}'."
        ) from None
