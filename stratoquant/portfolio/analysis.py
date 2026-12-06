"""Static-weight portfolio analysis."""

import numpy as np
import pandas as pd

from ..core.constants import DEFAULT_RISK_FREE_RATE, periods_per_year
from .metrics import drawdown, sharpe_ratio, wealth_index


def portfolio_analysis(
    returns: pd.DataFrame,
    weights=None,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
    freq: str = "daily",
) -> dict:
    """
    Performance of a portfolio rebalanced to fixed weights every period.

    Parameters
    ----------
    returns        : periodic simple returns, one column per asset
    weights        : portfolio weights (default: equal weights)
    risk_free_rate : annualized risk-free rate
    freq           : 'daily', 'weekly', 'monthly' or 'annual'

    Returns
    -------
    dict with returns, volatility, sharpe_ratio, cumulative_returns,
    cumulative_index, drawdown, max_drawdown.
    """
    periods = periods_per_year(freq)
    n_assets = returns.shape[1]
    weights = (np.full(n_assets, 1 / n_assets) if weights is None
               else np.asarray(weights, dtype=float))
    if weights.shape != (n_assets,):
        raise ValueError(
            f"Weight vector length ({weights.size}) must match number of assets ({n_assets})."
        )

    port = returns.dot(weights)
    index = wealth_index(port)
    dd = drawdown(port)

    return {
        "returns": port,
        "volatility": float(port.std() * np.sqrt(periods)),
        "sharpe_ratio": sharpe_ratio(port, risk_free_rate, freq),
        "cumulative_returns": index - 1,
        "cumulative_index": index,
        "drawdown": dd,
        "max_drawdown": float(dd.min()),
    }
