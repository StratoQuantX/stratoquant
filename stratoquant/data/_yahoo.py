"""Yahoo Finance plumbing shared by the data fetchers (not part of the public API)."""

from datetime import datetime, timedelta

import pandas as pd

OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]


def import_yfinance():
    """Import yfinance lazily, with a clear message if it is missing."""
    try:
        import yfinance as yf
    except ImportError:
        raise ImportError(
            "yfinance is required for data fetching. Install it with: pip install yfinance"
        ) from None
    return yf


def to_naive_index(df: pd.DataFrame) -> pd.DataFrame:
    """Drop timezone information from a DatetimeIndex, if any."""
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    return df


def standardize_ohlcv(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """
    Standardize a yfinance OHLCV frame: lowercase OHLCV columns only,
    timezone-naive sorted index named 'date', NaN rows dropped.
    """
    df = df.copy()
    df.columns = [str(c).lower().replace(" ", "_") for c in df.columns]
    df = df[[c for c in OHLCV_COLUMNS if c in df.columns]]
    df = to_naive_index(df).sort_index().dropna()
    df.index.name = "date"
    df.attrs["ticker"] = ticker
    return df


def resolve_dates(start: str | None, end: str | None) -> tuple[str, str]:
    """Validate 'YYYY-MM-DD' strings; default to the last five years ending today."""
    fmt = "%Y-%m-%d"
    end_dt = datetime.strptime(end, fmt) if end else datetime.today()
    start_dt = datetime.strptime(start, fmt) if start else end_dt - timedelta(days=365 * 5)
    if start_dt >= end_dt:
        raise ValueError(f"start ({start_dt.date()}) must be before end ({end_dt.date()}).")
    return start_dt.strftime(fmt), end_dt.strftime(fmt)
