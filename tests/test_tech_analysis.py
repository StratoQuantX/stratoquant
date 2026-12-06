import numpy as np
import pandas as pd
import pytest

from stratoquant.tech_analysis import (
    ADX,
    ATR,
    CCI,
    KAMA,
    MACD,
    RSI,
    SMA,
    VWAP,
    BBands,
    Ichimoku,
    Parabolic_SAR,
    VWAP_intraday,
    stoch_oscillator,
    true_range,
)

# Each entry maps a name to a function producing a list of output Series.
INDICATORS = {
    "SMA": lambda d: [SMA(d["close"], 20)],
    "RSI": lambda d: [RSI(d["close"])],
    "MACD": lambda d: list(MACD(d["close"])),
    "BBands": lambda d: list(BBands(d["close"])),
    "ATR": lambda d: [ATR(d)],
    "KAMA": lambda d: [KAMA(d["close"])],
    "ADX": lambda d: list(ADX(d)),
    "PSAR": lambda d: [Parabolic_SAR(d)],
    "stoch": lambda d: list(stoch_oscillator(d)),
    "CCI": lambda d: [CCI(d)],
    "VWAP": lambda d: [VWAP(d)],
    "Ichimoku": lambda d: list(Ichimoku(d)),
}


@pytest.mark.parametrize("name", sorted(INDICATORS))
def test_indicators_are_causal(name, ohlcv):
    """Changing the future must not change any past value (no look-ahead)."""
    cut = 300
    base = INDICATORS[name](ohlcv)
    shocked = ohlcv.copy()
    shocked.iloc[cut:, :4] *= 1.5
    shocked.iloc[cut:, 4] *= 3
    after = INDICATORS[name](shocked)
    for b, a in zip(base, after):
        pd.testing.assert_series_equal(b.iloc[:cut], a.iloc[:cut], check_names=False)


def test_adx_runs_and_is_bounded(ohlcv):
    adx, plus_di, minus_di = ADX(ohlcv)
    for s in (adx, plus_di, minus_di):
        valid = s.dropna()
        assert len(valid) > 300
        assert valid.between(0, 100).all()


def test_adx_detects_trend():
    idx = pd.bdate_range("2024-01-01", periods=200)
    close = pd.Series(np.linspace(100, 200, 200), index=idx)
    trend = pd.DataFrame({"high": close + 1, "low": close - 1, "close": close})
    adx, plus_di, minus_di = ADX(trend)
    assert adx.iloc[-1] > 50
    assert plus_di.iloc[-1] > minus_di.iloc[-1]


def test_kama_has_values_after_warmup_and_tracks_price(ohlcv):
    kama = KAMA(ohlcv["close"], n=14)
    assert kama.iloc[:14].isna().all()
    assert kama.iloc[14:].notna().all()
    assert (kama.iloc[14:] / ohlcv["close"].iloc[14:] - 1).abs().max() < 0.25


def test_rsi_bounds_and_extremes(ohlcv):
    rsi = RSI(ohlcv["close"])
    assert rsi.iloc[:14].isna().all()
    assert rsi.dropna().between(0, 100).all()
    rising = pd.Series(np.arange(1.0, 50.0))
    assert RSI(rising).iloc[-1] == 100.0


def test_true_range_and_atr(ohlcv):
    tr = true_range(ohlcv)
    assert tr.notna().all()
    assert (tr >= ohlcv["high"] - ohlcv["low"] - 1e-12).all()
    assert (ATR(ohlcv) > 0).all()


def test_ichimoku_spans_lag_by_n2(ohlcv):
    tenkan, kijun, span_a, span_b, chikou = Ichimoku(ohlcv)
    expected = ((tenkan + kijun) / 2).shift(26)
    pd.testing.assert_series_equal(span_a, expected, check_names=False)
    pd.testing.assert_series_equal(chikou, ohlcv["close"].shift(26), check_names=False)


def test_sma_legacy_mode_warns(ohlcv):
    with pytest.warns(DeprecationWarning):
        out = SMA(ohlcv["close"], 10, mode="upper")
    pd.testing.assert_series_equal(out, ohlcv["close"].rolling(10).max())


def test_vwap_intraday_resets_daily():
    idx = pd.date_range("2024-01-02 09:30", periods=4, freq="h").append(
        pd.date_range("2024-01-03 09:30", periods=2, freq="h"))
    df = pd.DataFrame({"high": 10.0, "low": 10.0, "close": 10.0, "volume": 1.0}, index=idx)
    df.loc[idx[4], ["high", "low", "close"]] = 20.0
    out = VWAP_intraday(df)
    assert out.iloc[4] == 20.0  # first bar of day two ignores day one
