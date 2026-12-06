"""Reference / fundamental data."""

from ._yahoo import import_yfinance

_INFO_FIELDS = {
    "sector": "sector",
    "industry": "industry",
    "currency": "currency",
    "exchange": "exchange",
    "market_cap": "marketCap",
    "pe_ratio": "trailingPE",
    "beta": "beta",
    "52w_high": "fiftyTwoWeekHigh",
    "52w_low": "fiftyTwoWeekLow",
    "avg_volume": "averageVolume",
    "description": "longBusinessSummary",
}


def fetch_ticker_info(ticker: str) -> dict:
    """
    Key fundamental fields for ``ticker`` (missing fields are omitted).

    Keys: name, sector, industry, currency, exchange, market_cap, pe_ratio,
    beta, 52w_high, 52w_low, avg_volume, description.
    """
    yf = import_yfinance()
    raw = yf.Ticker(ticker).info
    fields = {"name": raw.get("longName") or raw.get("shortName")}
    fields.update({key: raw.get(src) for key, src in _INFO_FIELDS.items()})
    return {k: v for k, v in fields.items() if v is not None}
