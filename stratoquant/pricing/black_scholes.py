"""Black-Scholes closed-form pricing (no dividends), fully vectorized."""

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..core.validation import broadcast_inputs, check_option_type, check_positive, scalar_or_array


def d1_d2(S, K, T, r, sigma) -> tuple[np.ndarray, np.ndarray]:
    """
    Black-Scholes d1 and d2, broadcast over all inputs.

    Entries with T <= 0 are NaN; callers substitute the expiry value.
    """
    S, K, T, r, sigma = broadcast_inputs(S, K, T, r, sigma)
    sqrt_T = np.sqrt(np.where(T > 0, T, np.nan))
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    return d1, d2


def black_scholes_price(S, K, T, r, sigma, option_type: str):
    """
    European option price under Black-Scholes, vectorized over every input.

    Parameters
    ----------
    S, K, T, r, sigma : scalars or broadcast-compatible arrays
    option_type       : 'call' or 'put'

    Returns
    -------
    float if every input is scalar, else np.ndarray. Expired options (T <= 0)
    are worth their intrinsic value.

    Examples
    --------
    black_scholes_price(100, 100, 1.0, 0.05, 0.2, 'call')            # 10.4506
    black_scholes_price(100, np.linspace(80, 120, 41), 1.0, 0.05, 0.2, 'call')
    """
    check_option_type(option_type)
    check_positive(S=S, K=K, sigma=sigma)
    originals = (S, K, T, r, sigma)
    S, K, T, r, sigma = broadcast_inputs(S, K, T, r, sigma)
    d1, d2 = d1_d2(S, K, T, r, sigma)
    discount = np.exp(-r * T)

    if option_type == "call":
        intrinsic = np.maximum(S - K, 0.0)
        live = S * norm.cdf(d1) - K * discount * norm.cdf(d2)
    else:
        intrinsic = np.maximum(K - S, 0.0)
        live = K * discount * norm.cdf(-d2) - S * norm.cdf(-d1)

    return scalar_or_array(np.where(T <= 0, intrinsic, live), *originals)


def bs_price_surface(S, K_grid, T_grid, r, sigma, option_type: str) -> pd.DataFrame:
    """
    Black-Scholes prices over a strike x maturity grid.

    Returns
    -------
    DataFrame with index = K_grid and columns = T_grid.

    Example
    -------
    df = bs_price_surface(100, np.linspace(80, 120, 9), [0.25, 0.5, 1.0], 0.05, 0.2, 'call')
    df.loc[100.0, 1.0]
    """
    K_grid = np.asarray(K_grid, dtype=float)
    T_grid = np.asarray(T_grid, dtype=float)
    K_mesh, T_mesh = np.meshgrid(K_grid, T_grid, indexing="ij")
    prices = black_scholes_price(S, K_mesh, T_mesh, r, sigma, option_type)
    return pd.DataFrame(prices, index=K_grid, columns=T_grid)
