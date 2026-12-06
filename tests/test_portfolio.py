import numpy as np
import pandas as pd
import pytest

import stratoquant as sq
from stratoquant.portfolio import (
    drawdown,
    max_drawdown,
    performance_metrics,
    portfolio_analysis,
    sharpe_ratio,
    sortino_ratio,
)


def test_drawdown_known_path():
    returns = pd.Series([0.10, -0.50, 0.20])  # wealth 1.1, 0.55, 0.66
    assert drawdown(returns).to_numpy() == pytest.approx([0.0, -0.5, -0.4])
    assert max_drawdown(returns) == pytest.approx(-0.5)


def test_sharpe_matches_definition(rng):
    r = pd.Series(rng.normal(0.001, 0.01, 1000))
    expected = (r.mean() - 0.02 / 252) / r.std() * np.sqrt(252)
    assert sharpe_ratio(r, 0.02) == pytest.approx(expected)


def test_sortino_uses_full_sample_downside_deviation():
    r = pd.Series([0.02, -0.01, 0.03, -0.02])
    downside = np.sqrt(np.mean(np.minimum(r, 0) ** 2))
    assert sortino_ratio(r) == pytest.approx(r.mean() / downside * np.sqrt(252))


def test_ratios_are_nan_without_dispersion():
    flat = pd.Series([0.0] * 10)
    assert np.isnan(sharpe_ratio(flat))
    assert np.isnan(sortino_ratio(flat))


def test_performance_metrics_keys(rng):
    m = performance_metrics(pd.Series(rng.normal(0, 0.01, 500)))
    assert {"sharpe_ratio", "max_drawdown", "var_95", "cvar_95", "n_periods"} <= set(m)
    assert m["cvar_95"] <= m["var_95"]
    assert performance_metrics(pd.Series(dtype=float)) == {}


def test_invalid_frequency():
    with pytest.raises(ValueError):
        sharpe_ratio(pd.Series([0.01, 0.02]), freq="hourly")


def test_portfolio_analysis_equal_weights():
    prices = sq.simulate_prices(n_assets=3, seed=2)
    returns = prices.pct_change().dropna()
    result = portfolio_analysis(returns)
    pd.testing.assert_series_equal(result["returns"], returns.mean(axis=1), check_names=False)
    assert result["max_drawdown"] <= 0


def test_portfolio_analysis_weight_length():
    returns = pd.DataFrame(np.zeros((5, 2)))
    with pytest.raises(ValueError):
        portfolio_analysis(returns, weights=[1.0])
