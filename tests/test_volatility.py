import numpy as np
import pandas as pd
import pytest

import stratoquant as sq
from stratoquant.pricing import black_scholes_price
from stratoquant.volatility import (
    compute_iv_dataframe,
    historical_volatility,
    implied_volatility,
    realized_vol_estimators,
    realized_volatility,
    rolling_iv_dataframe,
)


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("vol", [0.05, 0.2, 0.8])
def test_implied_vol_round_trip(option_type, vol):
    p = black_scholes_price(100, 105, 0.5, 0.02, vol, option_type)
    assert implied_volatility(p, 100, 105, 0.5, 0.02, option_type) == pytest.approx(vol, abs=1e-8)


def test_implied_vol_rejects_arbitrage_prices():
    with pytest.raises(ValueError):
        implied_volatility(0.01, 100, 50, 1.0, 0.0, "call")  # below intrinsic
    with pytest.raises(ValueError):
        implied_volatility(150, 100, 100, 1.0, 0.0, "call")  # above spot


def test_compute_iv_dataframe_handles_calls_and_puts_via_type_column():
    """fetch_option_chain names the column 'type'; puts must not be priced as calls."""
    S, r, T = 100.0, 0.01, 0.5
    rows = [(k, kind) for k in (90.0, 100.0, 110.0) for kind in ("call", "put")]
    df = pd.DataFrame({
        "strike": [k for k, _ in rows],
        "type": [kind for _, kind in rows],
        "maturity": T,
    })
    df["price"] = [black_scholes_price(S, k, T, r, 0.3, kind) for k, kind in rows]
    out = compute_iv_dataframe(df, S=S, r=r)
    assert out["implied_vol"].to_numpy() == pytest.approx(np.full(6, 0.3), abs=1e-7)
    assert "log_moneyness" in out.columns


def test_compute_iv_dataframe_reports_failures():
    df = pd.DataFrame({"strike": [100.0, 100.0], "maturity": [0.0, 1.0], "price": [5.0, 0.001]})
    out = compute_iv_dataframe(df, S=100, r=0.0)
    assert out["implied_vol"].isna().all()
    assert out["iv_error"].notna().all()


def test_rolling_iv_keeps_fractional_strikes_apart():
    dates = pd.bdate_range("2024-01-01", periods=3)
    S, r, T = 100.0, 0.0, 0.25
    frames = []
    for strike, vol in ((97.5, 0.20), (98.0, 0.30)):
        price = black_scholes_price(S, strike, T, r, vol, "call")
        frames.append(pd.DataFrame({"strike": strike, "maturity": T, "price": price},
                                   index=dates))
    prices = pd.concat(frames)
    spot = pd.Series(S, index=dates)
    out = rolling_iv_dataframe(prices, spot, r)
    assert list(out.columns) == ["IV_K97.5_call", "IV_K98_call"]
    assert out["IV_K97.5_call"].to_numpy() == pytest.approx([0.2] * 3, abs=1e-7)
    assert out["IV_K98_call"].to_numpy() == pytest.approx([0.3] * 3, abs=1e-7)


def test_rolling_iv_annualize_is_deprecated():
    dates = pd.bdate_range("2024-01-01", periods=2)
    prices = pd.DataFrame({"strike": 100.0, "maturity": 0.5, "price": 6.0}, index=dates)
    with pytest.warns(DeprecationWarning):
        rolling_iv_dataframe(prices, pd.Series(100.0, index=dates), 0.0, annualize=True)


def test_historical_and_realized_vol_recover_simulated_sigma():
    prices = sq.simulate_prices(sigma=0.3, mu=0.0, n_days=5000, seed=1)["close"]
    assert historical_volatility(prices, window=4000) == pytest.approx(0.3, rel=0.05)
    assert realized_volatility(prices, window=4000) == pytest.approx(0.3, rel=0.05)


def test_realized_vol_is_not_demeaned():
    prices = pd.Series(100 * np.exp(0.01 * np.arange(300)))  # constant 1% return
    assert historical_volatility(prices, window=252) == pytest.approx(0.0, abs=1e-12)
    assert realized_volatility(prices, window=252) == pytest.approx(0.01 * np.sqrt(252))


def test_volatility_needs_enough_data():
    with pytest.raises(ValueError):
        historical_volatility(pd.Series([100.0, 101.0, 102.0]), window=10)


def test_realized_vol_estimators(ohlcv):
    vols = realized_vol_estimators(ohlcv, window=21)
    assert list(vols.columns) == ["close_to_close", "parkinson", "garman_klass", "yang_zhang"]
    assert (vols.dropna() > 0).all().all()
