"""Black-Scholes implied volatility."""

import logging
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from ..core.validation import check_option_type, require_columns
from ..pricing.black_scholes import black_scholes_price

logger = logging.getLogger(__name__)

_VOL_BRACKET = (1e-6, 5.0)


def implied_volatility(market_price, S, K, T, r, option_type: str = "call",
                       verbose: bool = False) -> float:
    """
    Black-Scholes implied volatility by Brent's method.

    Raises
    ------
    ValueError   : price outside the no-arbitrage bounds, or T <= 0
    RuntimeError : no root inside the volatility bracket (1e-6, 5.0)
    """
    check_option_type(option_type)
    if T <= 0:
        raise ValueError("T must be positive to imply a volatility.")

    discounted_K = K * np.exp(-r * T)
    if option_type == "call":
        lower, upper = max(S - discounted_K, 0.0), S
    else:
        lower, upper = max(discounted_K - S, 0.0), discounted_K

    if market_price < lower:
        raise ValueError(
            f"market_price={market_price:.4f} is below the arbitrage bound {lower:.4f}."
        )
    if market_price >= upper:
        raise ValueError(
            f"market_price={market_price:.4f} is at or above the arbitrage bound {upper:.4f}."
        )

    def pricing_error(sigma):
        return black_scholes_price(S, K, T, r, sigma, option_type) - market_price

    try:
        iv = brentq(pricing_error, *_VOL_BRACKET, xtol=1e-10, maxiter=500)
    except ValueError as exc:
        raise RuntimeError(
            f"No implied vol in {_VOL_BRACKET} for {option_type} "
            f"(S={S}, K={K}, T={T}, price={market_price})."
        ) from exc

    if verbose:
        print(f"Implied volatility ({option_type}): {iv:.6f} ({iv:.2%})")
    return float(iv)


def compute_iv_dataframe(
    prices_df: pd.DataFrame,
    S: float,
    r: float,
    price_col: str = "price",
    strike_col: str = "strike",
    maturity_col: str = "maturity",
    type_col: str = "option_type",
    default_type: str = "call",
    min_price: float = 0.01,
    verbose: bool = False,
) -> pd.DataFrame:
    """
    Implied volatility for every row of a flat option-price table.

    Parameters
    ----------
    prices_df    : one row per option with price, strike and maturity (years)
                   columns, and optionally an option-type column
    S, r         : spot price and risk-free rate
    price_col    : price column ('price', 'mid', 'last', ...)
    type_col     : option-type column; ``default_type`` is used if absent.
                   fetch_option_chain output uses 'type', which is also accepted.
    min_price    : rows priced below this are skipped
    verbose      : print a one-line success summary

    Returns
    -------
    Copy of ``prices_df`` with added columns:
        log_moneyness : ln(K / F) with F = S * exp(r * T)
        intrinsic     : discounted intrinsic value
        implied_vol   : IV as a decimal, NaN when it cannot be computed
        iv_error      : reason for a NaN, else None
    """
    require_columns(prices_df, [price_col, strike_col, maturity_col], "prices_df")
    df = prices_df.copy()

    if type_col not in df.columns and type_col == "option_type" and "type" in df.columns:
        type_col = "type"  # fetch_option_chain naming
    if type_col in df.columns:
        types = df[type_col].astype(str).str.lower().str.strip().to_numpy()
    else:
        types = np.full(len(df), default_type)

    T = df[maturity_col].to_numpy(dtype=float)
    K = df[strike_col].to_numpy(dtype=float)
    price = df[price_col].to_numpy(dtype=float)
    discounted_K = K * np.exp(-r * T)

    with np.errstate(divide="ignore", invalid="ignore"):
        df["log_moneyness"] = np.log(K / (S * np.exp(r * T)))
    df["intrinsic"] = np.where(
        types == "call", np.maximum(S - discounted_K, 0), np.maximum(discounted_K - S, 0)
    )

    ivs = np.full(len(df), np.nan)
    errors = np.full(len(df), None, dtype=object)

    for i in range(len(df)):
        if i and i % 500 == 0:
            logger.debug("compute_iv_dataframe: %d/%d rows", i, len(df))
        if types[i] not in ("call", "put"):
            errors[i] = f"unknown option_type: {types[i]!r}"
        elif not T[i] > 0:
            errors[i] = "T <= 0"
        elif not price[i] >= min_price:
            errors[i] = f"price {price[i]:.4f} < min_price {min_price}"
        else:
            try:
                ivs[i] = implied_volatility(price[i], S, K[i], T[i], r, types[i])
            except (ValueError, RuntimeError) as exc:
                errors[i] = str(exc)[:120]

    df["implied_vol"] = ivs
    df["iv_error"] = errors

    if verbose:
        n_ok = int(np.isfinite(ivs).sum())
        print(f"IVs computed: {n_ok}/{len(df)} ({len(df) - n_ok} failed).")
    return df


def rolling_iv_dataframe(
    option_prices: pd.DataFrame,
    S_series: pd.Series,
    r: float,
    price_col: str = "price",
    strike_col: str = "strike",
    maturity_col: str = "maturity",
    type_col: str = "option_type",
    default_type: str = "call",
    min_price: float = 0.01,
    annualize: bool | None = None,
    verbose: bool = False,
) -> pd.DataFrame:
    """
    Implied volatility of each contract through time.

    Parameters
    ----------
    option_prices : DatetimeIndex-ed rows of (price, strike, remaining maturity in
                    years[, option type]); several rows per date for several contracts
    S_series      : spot prices on a DatetimeIndex. When a date is missing, the most
                    recent earlier spot is used.
    annualize     : deprecated and ignored. Implied vols are already annualized.

    Returns
    -------
    DataFrame indexed by date with one column per (strike, type) contract, named
    ``IV_K{strike}_{type}`` (e.g. ``IV_K97.5_call``). NaN where IV is unavailable.
    """
    if annualize is not None:
        warnings.warn(
            "rolling_iv_dataframe(annualize=...) is deprecated and has no effect: "
            "implied volatilities are already annualized.",
            DeprecationWarning,
            stacklevel=2,
        )
    require_columns(option_prices, [price_col, strike_col, maturity_col], "option_prices")
    if not isinstance(option_prices.index, pd.DatetimeIndex):
        raise ValueError("option_prices must have a DatetimeIndex.")
    if not isinstance(S_series.index, pd.DatetimeIndex):
        raise ValueError("S_series must have a DatetimeIndex.")

    has_type = type_col in option_prices.columns
    types = (
        option_prices[type_col].astype(str).str.lower()
        if has_type
        else pd.Series(default_type, index=option_prices.index)
    )
    strikes = option_prices[strike_col].astype(float)

    # Key contracts by the exact (strike, type) pair; the name is only a label.
    keys = list(dict.fromkeys(zip(strikes, types)))
    names = {key: f"IV_K{key[0]:g}_{key[1]}" for key in keys}
    spot = S_series.sort_index()

    dates = option_prices.index.unique().sort_values()
    results = pd.DataFrame(np.nan, index=dates, columns=list(names.values()))

    for row_date, K, otype, price, T in zip(
        option_prices.index, strikes, types,
        option_prices[price_col].astype(float), option_prices[maturity_col].astype(float),
    ):
        if verbose:
            logger.info("rolling_iv_dataframe: %s", row_date.date())
        S_t = spot.asof(row_date)
        if pd.isna(S_t) or not T > 0 or not price >= min_price:
            continue
        try:
            results.loc[row_date, names[(K, otype)]] = implied_volatility(
                price, float(S_t), K, T, r, otype
            )
        except (ValueError, RuntimeError):
            pass

    return results
