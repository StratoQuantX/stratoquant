"""
Performance statistics for a series of periodic simple returns.

All functions take the annualized ``risk_free_rate`` and a frequency label
('daily', 'weekly', 'monthly', 'annual') and convert internally.
"""

import numpy as np
import pandas as pd

from ..core.constants import DEFAULT_RISK_FREE_RATE, periods_per_year


def wealth_index(returns: pd.Series) -> pd.Series:
    """Cumulative growth of 1 unit: prod(1 + r)."""
    return (1 + returns).cumprod()


def drawdown(returns: pd.Series) -> pd.Series:
    """Drawdown from the running peak of the wealth index (always <= 0)."""
    wealth = wealth_index(returns)
    peak = wealth.cummax()
    return (wealth - peak) / peak


def max_drawdown(returns: pd.Series) -> float:
    """Worst peak-to-trough drawdown (a negative number, or 0)."""
    return float(drawdown(returns).min())


def sharpe_ratio(returns: pd.Series, risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
                 freq: str = "daily") -> float:
    """Annualized Sharpe ratio: mean excess return / std * sqrt(periods per year)."""
    periods = periods_per_year(freq)
    r = returns.dropna()
    std = r.std()
    if len(r) < 2 or not std > 0:
        return np.nan
    return float((r.mean() - risk_free_rate / periods) / std * np.sqrt(periods))


def sortino_ratio(returns: pd.Series, risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
                  freq: str = "daily") -> float:
    """
    Annualized Sortino ratio using the downside deviation
    sqrt(mean(min(r - rf, 0)^2)) taken over all periods.
    """
    periods = periods_per_year(freq)
    r = returns.dropna()
    excess = r - risk_free_rate / periods
    downside = np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2))
    if len(r) < 2 or not downside > 0:
        return np.nan
    return float(excess.mean() / downside * np.sqrt(periods))


def performance_metrics(returns: pd.Series, risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
                        freq: str = "daily") -> dict:
    """
    Standard performance summary of a periodic simple-return series.

    Returns
    -------
    dict with total_return, ann_return, ann_volatility, sharpe_ratio,
    sortino_ratio, calmar_ratio, max_drawdown, win_rate, avg_win, avg_loss,
    profit_factor, var_95, cvar_95 (historical, per period) and n_periods.
    Empty dict for an empty series.
    """
    periods = periods_per_year(freq)
    r = returns.dropna()
    n = len(r)
    if n == 0:
        return {}

    total_return = float((1 + r).prod() - 1)
    ann_return = float((1 + total_return) ** (periods / n) - 1)
    mdd = max_drawdown(r)

    gains, losses = r[r > 0], r[r < 0]
    var_95 = float(np.percentile(r, 5))

    return {
        "total_return": total_return,
        "ann_return": ann_return,
        "ann_volatility": float(r.std() * np.sqrt(periods)),
        "sharpe_ratio": sharpe_ratio(r, risk_free_rate, freq),
        "sortino_ratio": sortino_ratio(r, risk_free_rate, freq),
        "calmar_ratio": ann_return / abs(mdd) if mdd < 0 else np.nan,
        "max_drawdown": mdd,
        "win_rate": len(gains) / (len(gains) + len(losses)) if len(gains) + len(losses) else np.nan,
        "avg_win": float(gains.mean()) if len(gains) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "profit_factor": float(gains.sum() / -losses.sum()) if len(losses) else np.nan,
        "var_95": var_95,
        "cvar_95": float(r[r <= var_95].mean()),
        "n_periods": n,
    }
