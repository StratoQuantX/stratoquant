"""Data layer. Network fetchers are exercised against a fake yfinance module."""

import numpy as np
import pandas as pd
import pytest

from stratoquant.data import fetch_prices, fetch_returns, fetch_risk_free_rate, simulate_prices


def test_simulated_ohlc_is_consistent():
    df = simulate_prices(n_days=1000, seed=3)
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert (df["high"] >= df[["open", "close"]].max(axis=1)).all()
    assert (df["low"] <= df[["open", "close"]].min(axis=1)).all()


def test_simulated_multi_asset_and_seed():
    a = simulate_prices(n_assets=3, ticker_names=["A", "B", "C"], seed=1)
    b = simulate_prices(n_assets=3, ticker_names=["A", "B", "C"], seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert list(a.columns) == ["A", "B", "C"]
    with pytest.raises(ValueError):
        simulate_prices(n_assets=2, ticker_names=["A"])


class _FakeYF:
    """Minimal stand-in for yfinance returning columns in a different order."""

    dates = pd.date_range("2024-01-01", periods=5, tz="America/New_York")

    def download(self, tickers, **kwargs):
        reordered = sorted(tickers, reverse=True)
        fields = ["Close", "Open"]
        cols = pd.MultiIndex.from_product([fields, [t.upper() for t in reordered]])
        data = np.column_stack([
            np.full(5, 100.0 + i) for i in range(len(cols))
        ])
        self.expected = {t: 100.0 + reordered.index(t) for t in tickers}  # Close block
        return pd.DataFrame(data, index=self.dates, columns=cols)

    class Ticker:
        def __init__(self, symbol):
            self.symbol = symbol

        def history(self, **kwargs):
            idx = _FakeYF.dates
            if self.symbol == "^IRX":
                return pd.DataFrame({"Close": [5.0, 5.1, 5.2, 5.25, 5.3]}, index=idx)
            return pd.DataFrame({
                "Open": 1.0, "High": 2.0, "Low": 0.5, "Close": np.arange(1.0, 6.0),
                "Volume": 10.0, "Dividends": 0.0,
            }, index=idx)


class _FakeOptionTicker:
    fast_info = {"lastPrice": 100.0}
    options = ("2025-01-17", "2025-02-21")

    def option_chain(self, expiry):
        def side(strikes):
            return pd.DataFrame({
                "strike": strikes, "bid": 1.0, "ask": 1.2, "lastPrice": 1.1,
                "volume": [5.0, 50.0, 500.0], "openInterest": 100.0,
                "impliedVolatility": 0.2, "inTheMoney": False,
            })

        chain = type("Chain", (), {})()
        chain.calls = side([80.0, 100.0, 130.0])
        chain.puts = side([80.0, 100.0, 130.0])
        return chain


class _FakeYFOptions:
    def Ticker(self, symbol):  # noqa: N802 (mirrors yfinance API)
        return _FakeOptionTicker()


@pytest.fixture
def fake_yf(monkeypatch):
    fake = _FakeYF()
    for module in ("prices", "rates"):
        monkeypatch.setattr(f"stratoquant.data.{module}.import_yfinance", lambda: fake)
    return fake


@pytest.fixture
def fake_options(monkeypatch):
    monkeypatch.setattr("stratoquant.data.options.import_yfinance", _FakeYFOptions)


def test_option_chain_standardized_and_filtered(fake_options):
    from stratoquant.data import fetch_option_chain

    chain = fetch_option_chain("SPY", option_type="call", min_volume=10,
                               moneyness_range=(0.9, 1.5))
    assert chain["strike"].tolist() == [100.0, 130.0]
    assert set(chain["type"]) == {"call"}
    assert chain["mid"].iloc[0] == pytest.approx(1.1)
    assert chain.attrs["spot"] == 100.0
    assert {"implied_volatility", "open_interest", "moneyness"} <= set(chain.columns)


def test_option_chain_uses_nearest_expiry(fake_options):
    from stratoquant.data import fetch_option_chain

    with pytest.warns(UserWarning, match="Using nearest"):
        chain = fetch_option_chain("SPY", expiry="2025-02-20")
    assert chain.attrs["expiry"] == "2025-02-21"
    assert set(chain["type"]) == {"call", "put"}


def test_option_chain_rejects_bad_type(fake_options):
    from stratoquant.data import fetch_option_chain

    with pytest.raises(ValueError):
        fetch_option_chain("SPY", option_type="straddle")


def test_multi_ticker_columns_follow_request_order(fake_yf):
    tickers = ["aapl", "MSFT", "goog"]
    df = fetch_prices(tickers, period="5d")
    assert list(df.columns) == tickers
    for t in tickers:
        assert df[t].iloc[0] == fake_yf.expected[t]
    assert df.index.tz is None


def test_single_ticker_is_standardized(fake_yf):
    df = fetch_prices("SPY", period="5d")
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df.index.name == "date"


def test_fetch_returns_log(fake_yf):
    rets = fetch_returns("SPY", period="5d")
    assert rets["close"].iloc[0] == pytest.approx(np.log(2.0))
    assert len(rets) == 4


def test_risk_free_rate(fake_yf):
    assert fetch_risk_free_rate("3m") == pytest.approx(0.053)
    with pytest.raises(ValueError):
        fetch_risk_free_rate("2y")


def test_bad_dates():
    with pytest.raises(ValueError):
        fetch_prices("SPY", start="2024-02-01", end="2024-01-01")
