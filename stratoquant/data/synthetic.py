"""Synthetic market data for offline work and tests."""

import numpy as np
import pandas as pd

from ..core.constants import TRADING_DAYS_PER_YEAR


def simulate_prices(
    S0: float = 100.0,
    mu: float = 0.05,
    sigma: float = 0.20,
    n_days: int = 252,
    n_assets: int = 1,
    ticker_names: list[str] | None = None,
    seed: int | None = None,
    start: str = "2023-01-01",
) -> pd.DataFrame:
    """
    Simulate geometric Brownian motion price paths on a business-day calendar.

    Parameters
    ----------
    S0, mu, sigma : initial price, annualized drift, annualized volatility
    n_days        : number of business days
    n_assets      : number of independent paths
    ticker_names  : column names (default: ASSET_1, ASSET_2, ...)
    seed          : random seed
    start         : first date of the index

    Returns
    -------
    n_assets == 1 : OHLCV DataFrame satisfying low <= open, close <= high
    n_assets  > 1 : close prices, one column per asset

    Examples
    --------
    ohlcv = simulate_prices(S0=100, sigma=0.25, seed=42)
    prices = simulate_prices(n_assets=4, ticker_names=['A', 'B', 'C', 'D'], seed=0)
    """
    if ticker_names is None:
        ticker_names = [f"ASSET_{i + 1}" for i in range(n_assets)]
    elif len(ticker_names) != n_assets:
        raise ValueError("len(ticker_names) must equal n_assets.")

    rng = np.random.default_rng(seed)
    dt = 1 / TRADING_DAYS_PER_YEAR
    dates = pd.bdate_range(start=start, periods=n_days)

    z = rng.standard_normal((n_days, n_assets))
    log_ret = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    prices = S0 * np.exp(np.cumsum(log_ret, axis=0))

    if n_assets > 1:
        df = pd.DataFrame(prices, index=dates, columns=ticker_names)
        df.index.name = "date"
        return df

    close = prices[:, 0]
    open_ = np.concatenate([[S0], close[:-1]])
    wick = sigma * np.sqrt(dt) * S0 * 0.5
    body_high = np.maximum(open_, close)
    body_low = np.minimum(open_, close)

    df = pd.DataFrame(
        {
            "open": open_,
            "high": body_high + np.abs(rng.normal(0, wick, n_days)),
            "low": body_low - np.abs(rng.normal(0, wick, n_days)),
            "close": close,
            "volume": rng.integers(500_000, 5_000_000, n_days).astype(float),
        },
        index=dates,
    )
    df.index.name = "date"
    df.attrs["ticker"] = ticker_names[0]
    return df
