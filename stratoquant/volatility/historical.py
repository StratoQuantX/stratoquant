"""Historical and realized volatility estimators."""

import numpy as np
import pandas as pd

from ..core.constants import TRADING_DAYS_PER_YEAR
from ..core.timeseries import log_returns
from ..core.validation import require_columns


def _last_window_returns(prices: pd.Series, window: int) -> pd.Series:
    rets = log_returns(prices).dropna()
    if len(rets) < window:
        raise ValueError(f"Not enough observations: got {len(rets)}, need at least {window}.")
    return rets.iloc[-window:]


def _report(kind: str, prices, window: int, vol: float) -> None:
    name = getattr(prices, "name", None) or "series"
    print(f"{kind} volatility ({name}, window={window}): {vol:.6f} ({vol:.2%})")


def historical_volatility(prices: pd.Series, window: int = 252, verbose: bool = False) -> float:
    """
    Annualized standard deviation of the last ``window`` daily log returns.

    This is the classic close-to-close estimator: returns are demeaned.
    """
    rets = _last_window_returns(prices, window)
    vol = float(rets.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
    if verbose:
        _report("Historical", prices, window, vol)
    return vol


def realized_volatility(prices: pd.Series, window: int = 252, verbose: bool = False) -> float:
    """
    Annualized realized volatility of the last ``window`` daily log returns:
    ``sqrt(252 * mean(r_t^2))``.

    Unlike ``historical_volatility`` returns are not demeaned. This is the
    convention used for variance swaps and realized-vs-implied comparisons.
    """
    rets = _last_window_returns(prices, window)
    vol = float(np.sqrt(TRADING_DAYS_PER_YEAR * np.mean(rets**2)))
    if verbose:
        _report("Realized", prices, window, vol)
    return vol


def realized_vol_estimators(
    ohlcv: pd.DataFrame,
    window: int = 21,
    annualize: bool = True,
) -> pd.DataFrame:
    """
    Rolling realized-volatility estimators from OHLC data.

    Columns
    -------
    close_to_close : rolling std of close-to-close log returns
    parkinson      : Parkinson (1980) high-low range estimator
    garman_klass   : Garman-Klass (1980) OHLC estimator
    yang_zhang     : Yang-Zhang (2000): overnight + open-to-close + Rogers-Satchell

    Range-based estimators are more statistically efficient than close-to-close.
    Parkinson and Garman-Klass assume zero drift and no overnight jumps.
    Yang-Zhang is robust to both.
    """
    require_columns(ohlcv, ["open", "high", "low", "close"], "ohlcv")
    if window < 2:
        raise ValueError("window must be at least 2.")

    o = np.log(ohlcv["open"])
    h = np.log(ohlcv["high"])
    lo = np.log(ohlcv["low"])
    c = np.log(ohlcv["close"])
    c_prev = c.shift(1)
    ann = np.sqrt(TRADING_DAYS_PER_YEAR) if annualize else 1.0

    close_to_close = (c - c_prev).rolling(window).std() * ann

    hl_sq = (h - lo) ** 2
    parkinson = np.sqrt(hl_sq.rolling(window).mean() / (4 * np.log(2))) * ann

    gk_term = 0.5 * hl_sq - (2 * np.log(2) - 1) * (c - o) ** 2
    garman_klass = np.sqrt(gk_term.rolling(window).mean().clip(lower=0)) * ann

    k = 0.34 / (1.34 + (window + 1) / (window - 1))
    overnight_var = (o - c_prev).rolling(window).var()
    open_close_var = (c - o).rolling(window).var()
    rogers_satchell = ((h - c) * (h - o) + (lo - c) * (lo - o)).rolling(window).mean()
    yz_var = overnight_var + k * open_close_var + (1 - k) * rogers_satchell
    yang_zhang = np.sqrt(yz_var.clip(lower=0)) * ann

    result = pd.DataFrame(
        {
            "close_to_close": close_to_close,
            "parkinson": parkinson,
            "garman_klass": garman_klass,
            "yang_zhang": yang_zhang,
        },
        index=ohlcv.index,
    )
    return result.dropna(how="all")
