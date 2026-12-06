"""Listed option chains."""

import warnings

import pandas as pd

from ._yahoo import import_yfinance

_CHAIN_COLUMNS = [
    "strike", "expiry", "type", "bid", "ask", "mid", "last",
    "volume", "open_interest", "implied_volatility",
    "in_the_money", "underlying_price", "moneyness",
]


def fetch_option_expiries(ticker: str) -> list[str]:
    """All available option expiry dates for ``ticker``, as 'YYYY-MM-DD' strings."""
    yf = import_yfinance()
    return list(yf.Ticker(ticker).options)


def fetch_option_chain(
    ticker: str,
    expiry: str | None = None,
    option_type: str | None = None,
    min_volume: int = 0,
    min_oi: int = 0,
    moneyness_range: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """
    Fetch one expiry of an option chain as a clean DataFrame.

    Parameters
    ----------
    ticker          : underlying ticker, e.g. 'SPY'
    expiry          : 'YYYY-MM-DD'; nearest available expiry if None or unavailable
    option_type     : 'call', 'put' or None for both
    min_volume      : drop rows with volume below this
    min_oi          : drop rows with open interest below this
    moneyness_range : (low, high) bounds on strike/spot, e.g. (0.9, 1.1)

    Returns
    -------
    DataFrame with columns: strike, expiry, type, bid, ask, mid, last, volume,
    open_interest, implied_volatility, in_the_money, underlying_price,
    moneyness (= strike / spot). ``attrs`` holds 'ticker', 'spot' and 'expiry'.
    """
    if option_type not in (None, "call", "put"):
        raise ValueError(f"option_type must be 'call', 'put' or None, got {option_type!r}.")

    yf = import_yfinance()
    tkr = yf.Ticker(ticker)

    try:
        spot = float(tkr.fast_info["lastPrice"])
    except Exception:
        hist = tkr.history(period="1d")
        if hist.empty:
            raise ValueError(f"Cannot fetch spot price for '{ticker}'.") from None
        spot = float(hist["Close"].iloc[-1])

    available = tkr.options
    if not available:
        raise ValueError(f"No option data available for '{ticker}'.")

    if expiry is None:
        expiry = available[0]
    elif expiry not in available:
        target = pd.Timestamp(expiry)
        nearest = min(available, key=lambda d: abs(pd.Timestamp(d) - target))
        warnings.warn(
            f"Expiry '{expiry}' not available for {ticker}. Using nearest: '{nearest}'.",
            UserWarning,
            stacklevel=2,
        )
        expiry = nearest

    chain_raw = tkr.option_chain(expiry)

    def _clean(df: pd.DataFrame, otype: str) -> pd.DataFrame:
        df = df.rename(columns={
            "impliedVolatility": "implied_volatility",
            "openInterest": "open_interest",
            "inTheMoney": "in_the_money",
            "lastPrice": "last",
        }).copy()
        df["type"] = otype
        df["expiry"] = pd.Timestamp(expiry)
        df["underlying_price"] = spot
        df["moneyness"] = df["strike"] / spot
        df["mid"] = (df["bid"] + df["ask"]) / 2
        return df[[c for c in _CHAIN_COLUMNS if c in df.columns]]

    parts = []
    if option_type in (None, "call"):
        parts.append(_clean(chain_raw.calls, "call"))
    if option_type in (None, "put"):
        parts.append(_clean(chain_raw.puts, "put"))
    result = pd.concat(parts, ignore_index=True)

    if min_volume > 0:
        result = result[result["volume"].fillna(0) >= min_volume]
    if min_oi > 0:
        result = result[result["open_interest"].fillna(0) >= min_oi]
    if moneyness_range is not None:
        lo, hi = moneyness_range
        result = result[result["moneyness"].between(lo, hi)]

    result = result.sort_values(["type", "strike"]).reset_index(drop=True)
    result.attrs.update(ticker=ticker, spot=spot, expiry=expiry)
    return result
