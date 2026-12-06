"""Every plotting entry point returns a Figure and never blocks."""

import numpy as np
import pytest
from matplotlib.figure import Figure

import stratoquant as sq

K_GRID = np.linspace(80, 120, 9)
T_GRID = np.array([0.25, 0.5, 1.0])


def test_plot_price(ohlcv):
    assert isinstance(sq.plot_price(ohlcv, ticker="SIM"), Figure)


def test_plot_returns(ohlcv):
    assert isinstance(sq.plot_returns(ohlcv["close"].pct_change().dropna()), Figure)


@pytest.mark.parametrize("greek", ["delta", "gamma", "charm"])
def test_plot_greeks_profile(greek):
    assert isinstance(sq.plot_greeks_profile(100, 1.0, 0.05, 0.2, greek=greek), Figure)


def test_plot_greeks_profile_rejects_unknown_greek():
    with pytest.raises(ValueError):
        sq.plot_greeks_profile(100, 1.0, 0.05, 0.2, greek="lambda")


def test_plot_surfaces():
    assert isinstance(sq.plot_greeks_surface(100, K_GRID, T_GRID, 0.05, 0.2, "vega"), Figure)
    assert isinstance(sq.plot_bs_surface(100, K_GRID, T_GRID, 0.05, 0.2), Figure)


def test_plot_vol_smile_with_svi():
    k = np.log(K_GRID / 100)
    ivs = np.sqrt(0.04 + 0.1 * (-0.4 * k + np.sqrt(k**2 + 0.04)))
    assert isinstance(sq.plot_vol_smile(K_GRID, ivs, spot=100, fit_svi=True), Figure)


def test_plot_payoff():
    legs = [{"K": 95, "type": "call", "premium": 7.0},
            {"K": 105, "type": "call", "position": "short", "premium": 3.0}]
    assert isinstance(sq.plot_payoff(legs), Figure)


def test_plot_portfolio():
    returns = sq.simulate_prices(n_assets=2, seed=4).pct_change().dropna()
    assert isinstance(sq.plot_portfolio(returns), Figure)


@pytest.mark.parametrize("kind", ["surface", "smile"])
def test_vol_surface_plot(kind):
    vs = sq.VolSurface(K_GRID, T_GRID, np.full((9, 3), 0.2), spot=100, r=0.0)
    assert isinstance(vs.plot(kind=kind), Figure)


def test_backtest_plot(ohlcv):
    bt = sq.Backtest(ohlcv, sq.MACrossStrategy)
    bt.run()
    assert isinstance(bt.plot(), Figure)
