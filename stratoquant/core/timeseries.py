"""Small time-series helpers shared by volatility, data and portfolio code."""

import numpy as np
import pandas as pd


def log_returns(prices: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Log returns ``ln(P_t / P_{t-1})`` with the leading NaN row dropped."""
    return np.log(prices / prices.shift(1)).iloc[1:]


def simple_returns(prices: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Arithmetic returns ``P_t / P_{t-1} - 1`` with the leading NaN row dropped."""
    return prices.pct_change().iloc[1:]
