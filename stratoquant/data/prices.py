"""Price and return histories."""

import pandas as pd

from ..core.timeseries import log_returns, simple_returns
from ._yahoo import import_yfinance, resolve_dates, standardize_ohlcv, to_naive_index


def fetch_prices(
    tickers: str | list[str],
    start: str | None = None,
    end: str | None = None,
    period: str | None = None,
    interval: str = "1d",
    price_col: str = "close",
    auto_adjust: bool = True,
) -> pd.DataFrame:
    """
    Fetch price history for one or several tickers.

    Parameters
    ----------
    tickers     : ticker symbol or list of symbols, e.g. 'AAPL' or ['AAPL', 'MSFT']
    start, end  : 'YYYY-MM-DD' (default: the last five years)
    period      : yfinance shorthand ('1y', '5y', 'max', ...); overrides start/end
    interval    : '1d', '1wk', '1mo'
    price_col   : column returned in multi-ticker mode: 'close', 'open', 'high', 'low'
    auto_adjust : adjust for splits and dividends

    Returns
    -------
    Single ticker    : OHLCV DataFrame (open, high, low, close, volume)
    Several tickers  : DataFrame of ``price_col``, one column per ticker, in the
                       order the tickers were given

    Examples
    --------
    spy = fetch_prices('SPY', start='2020-01-01')
    prices = fetch_prices(['AAPL', 'MSFT', 'GOOG'], period='2y')
    """
    yf = import_yfinance()

    single = isinstance(tickers, str)
    ticker_list = [tickers] if single else list(tickers)

    if period:
        date_kwargs = {"period": period}
    else:
        start, end = resolve_dates(start, end)
        date_kwargs = {"start": start, "end": end}

    if single:
        raw = yf.Ticker(ticker_list[0]).history(
            interval=interval, auto_adjust=auto_adjust, **date_kwargs
        )
        if raw.empty:
            raise ValueError(f"No data returned for '{ticker_list[0]}'. Check ticker and dates.")
        return standardize_ohlcv(raw, ticker_list[0])

    raw = yf.download(
        ticker_list, interval=interval, auto_adjust=auto_adjust, progress=False, **date_kwargs
    )
    if raw.empty:
        raise ValueError(f"No data returned for {ticker_list}. Check tickers and dates.")

    field = price_col.capitalize()
    if isinstance(raw.columns, pd.MultiIndex):
        if field not in raw.columns.get_level_values(0):
            raise ValueError(f"price_col '{price_col}' not available in downloaded data.")
        df = raw[field].copy()
    else:
        # Older yfinance versions return flat columns for a single resolved ticker.
        df = raw[[field]].copy()
        df.columns = ticker_list[:1]

    # Select by name rather than relabelling by position: yfinance does not
    # guarantee that its column order matches the request order.
    by_upper = {str(c).upper(): c for c in df.columns}
    missing = [t for t in ticker_list if t.upper() not in by_upper]
    if missing:
        raise ValueError(f"No data returned for tickers: {missing}")
    df = df[[by_upper[t.upper()] for t in ticker_list]]
    df.columns = ticker_list

    df = to_naive_index(df).sort_index().dropna(how="all")
    df.index.name = "date"
    return df


def fetch_returns(
    tickers: str | list[str],
    start: str | None = None,
    end: str | None = None,
    period: str | None = None,
    method: str = "log",
    interval: str = "1d",
) -> pd.DataFrame:
    """
    Fetch close prices and convert them to returns.

    Parameters
    ----------
    method : 'log' (default) or 'simple'

    Returns
    -------
    DataFrame of returns, one column per ticker (column 'close' for a single ticker).

    Example
    -------
    returns = fetch_returns(['SAN.PA', 'BNP.PA'], start='2021-01-01')
    """
    if method not in ("log", "simple"):
        raise ValueError(f"method must be 'log' or 'simple', got '{method}'.")

    prices = fetch_prices(
        tickers, start=start, end=end, period=period, interval=interval, price_col="close"
    )
    if isinstance(tickers, str):
        prices = prices[["close"]]

    returns = log_returns(prices) if method == "log" else simple_returns(prices)
    return returns.dropna(how="all")
