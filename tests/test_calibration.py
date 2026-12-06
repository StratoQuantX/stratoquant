import numpy as np
import pandas as pd
import pytest

from stratoquant.calibration import calibrate_heston, fit_garch
from stratoquant.pricing import heston_price


@pytest.fixture
def garch_returns():
    """Simulated GARCH(1,1) returns in decimal units."""
    rng = np.random.default_rng(5)
    omega, alpha, beta = 2e-6, 0.08, 0.9
    n = 3000
    r = np.empty(n)
    var = omega / (1 - alpha - beta)
    for t in range(n):
        r[t] = np.sqrt(var) * rng.standard_normal()
        var = omega + alpha * r[t] ** 2 + beta * var
    return pd.Series(r, index=pd.bdate_range("2010-01-01", periods=n))


def test_garch_recovers_persistence(garch_returns):
    result = fit_garch(garch_returns, model="garch")
    assert result["persistence"] == pytest.approx(0.98, abs=0.03)
    assert np.isfinite(result["half_life"])
    assert result["cond_vol"].mean() == pytest.approx(
        garch_returns.std() * np.sqrt(252), rel=0.25
    )


def test_returns_unit_does_not_change_the_fit(garch_returns):
    decimal = fit_garch(garch_returns, returns_unit="decimal")
    percent = fit_garch(garch_returns * 100, returns_unit="percent")
    assert decimal["persistence"] == pytest.approx(percent["persistence"], abs=1e-6)
    pd.testing.assert_series_equal(decimal["cond_vol"], percent["cond_vol"], atol=1e-8)


def test_egarch_persistence_is_beta(garch_returns):
    result = fit_garch(garch_returns, model="egarch")
    betas = sum(v for k, v in result["params"].items() if k.startswith("beta"))
    assert result["persistence"] == pytest.approx(betas)
    assert any(k.startswith("gamma") for k in result["params"])  # asymmetric term present


def test_gjr_has_asymmetry_term(garch_returns):
    result = fit_garch(garch_returns, model="gjr")
    assert any(k.startswith("gamma") for k in result["params"])
    assert set(result["diagnostics"]) >= {"lb_pvalue_lag5", "lb_pvalue_lag20"}


def test_garch_rejects_unknown_model(garch_returns):
    with pytest.raises(ValueError):
        fit_garch(garch_returns, model="figarch")


@pytest.mark.slow
def test_heston_calibration_recovers_synthetic_prices():
    true = dict(v0=0.04, kappa=2.0, theta=0.05, sigma=0.4, rho=-0.6)
    K = np.array([90.0, 100.0, 110.0])
    T = np.array([0.5, 1.0])
    market = np.array([[heston_price(100, k, t, 0.02, option_type="call", **true) for t in T]
                       for k in K])
    result = calibrate_heston(market, S=100, K_grid=K, T_grid=T, r=0.02,
                              popsize=6, maxiter=25, seed=1)
    assert result["rmse_rel"] < 0.01
    assert result["model_prices"].shape == (3, 2)
    assert set(result["params"]) == {"v0", "kappa", "theta", "sigma", "rho"}
