import numpy as np
import pandas as pd
import pytest

from stratoquant.backtesting import (
    Backtest,
    BollingerBreakout,
    MACrossStrategy,
    MomentumStrategy,
    RSIMeanReversion,
)
from stratoquant.backtesting.engine import simulate


def test_signal_is_applied_on_the_next_bar():
    close = pd.Series([100.0, 110.0, 121.0, 108.9])
    signals = pd.Series([1.0, 1.0, 0.0, 0.0])
    df = simulate(close, signals, cost_rate=0.0)
    assert df["position"].tolist() == [0.0, 1.0, 1.0, 0.0]
    assert df["net_return"].to_numpy() == pytest.approx([0.0, 0.10, 0.10, 0.0])


def test_costs_charged_per_unit_of_position_change():
    close = pd.Series([100.0] * 4)
    signals = pd.Series([1.0, -1.0, -1.0, 0.0])
    df = simulate(close, signals, cost_rate=0.001)
    assert df["trade"].tolist() == [0.0, 1.0, 2.0, 0.0]
    assert df["cost"].sum() == pytest.approx(0.003)


@pytest.mark.parametrize("strategy,params", [
    (MACrossStrategy, {"fast": 10, "slow": 30}),
    (RSIMeanReversion, {}),
    (BollingerBreakout, {"mode": "breakout"}),
    (BollingerBreakout, {"mode": "reversion"}),
    (MomentumStrategy, {"lookback": 60, "skip": 5}),
])
def test_builtin_strategies_run(ohlcv, strategy, params):
    bt = Backtest(ohlcv, strategy, params=params)
    results = bt.run()
    assert set(results["position"].unique()) <= {-1.0, 0.0, 1.0}
    assert "sharpe_ratio" in bt.metrics
    assert len(bt.summary(verbose=False)) == len(bt.metrics)


def test_long_only_clips_shorts(ohlcv):
    bt = Backtest(ohlcv, MACrossStrategy, allow_short=False)
    assert bt.run()["position"].min() >= 0


def test_strategy_must_return_series(ohlcv):
    bt = Backtest(ohlcv, lambda data, params: np.zeros(len(data)))
    with pytest.raises(TypeError):
        bt.run()


def test_metrics_before_run_raise(ohlcv):
    with pytest.raises(RuntimeError):
        Backtest(ohlcv, MACrossStrategy).metrics  # noqa: B018


def test_walk_forward_matches_full_run_once_warmed_up(ohlcv):
    """Test windows see training history, so OOS returns equal the full-history run."""
    params = {"fast": 10, "slow": 30}
    bt = Backtest(ohlcv, MACrossStrategy, params=params)
    full = bt.run()["net_return"]
    oos = bt.walk_forward(train_periods=100, test_periods=50)
    assert oos["fold"].nunique() == 6
    pd.testing.assert_series_equal(oos["net_return"], full.loc[oos.index], check_names=False)


def test_walk_forward_optimizes_on_training_window(ohlcv):
    bt = Backtest(ohlcv, MACrossStrategy)
    oos = bt.walk_forward(100, 100, param_grid={"fast": [5, 10], "slow": [20, 40]})
    assert len(oos.attrs["params"]) == oos["fold"].nunique()
    assert all(p["fast"] in (5, 10) and p["slow"] in (20, 40) for p in oos.attrs["params"])


def test_walk_forward_too_short_warns(ohlcv):
    with pytest.warns(RuntimeWarning):
        out = Backtest(ohlcv, MACrossStrategy).walk_forward(1000, 100)
    assert out.empty
