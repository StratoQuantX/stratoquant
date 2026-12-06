"""Risk-free rate proxies."""

from ._yahoo import import_yfinance

#: Yahoo Finance US Treasury yield tickers by tenor.
TREASURY_TICKERS = {
    "3m": "^IRX",   # 13-week T-bill
    "5y": "^FVX",   # 5-year T-note
    "10y": "^TNX",  # 10-year T-note
    "30y": "^TYX",  # 30-year T-bond
}


def fetch_risk_free_rate(tenor: str = "3m", as_decimal: bool = True) -> float:
    """
    Latest US Treasury yield for ``tenor`` as a risk-free rate proxy.

    Parameters
    ----------
    tenor      : one of '3m', '5y', '10y', '30y'
    as_decimal : return 0.045 rather than 4.5 (default: True)

    Example
    -------
    r = fetch_risk_free_rate('3m')
    """
    if tenor not in TREASURY_TICKERS:
        raise ValueError(f"tenor must be one of {list(TREASURY_TICKERS)}, got '{tenor}'.")

    yf = import_yfinance()
    hist = yf.Ticker(TREASURY_TICKERS[tenor]).history(period="5d")
    if hist.empty:
        raise ValueError(f"Could not fetch risk-free rate for tenor '{tenor}'.")

    rate_pct = float(hist["Close"].iloc[-1])
    return rate_pct / 100 if as_decimal else rate_pct
