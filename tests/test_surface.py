import warnings

import numpy as np
import pandas as pd
import pytest

from stratoquant.volatility import (
    VolSurface,
    check_butterfly_arbitrage,
    check_calendar_arbitrage,
    fit_svi_slice,
    svi_raw,
)

STRIKES = np.linspace(80, 120, 9)
MATURITIES = np.array([0.25, 0.5, 1.0, 2.0])
SVI_PARAMS = {"a": 0.02, "b": 0.1, "rho": -0.4, "m": 0.0, "sigma": 0.2}


def svi_surface(spot=100.0, r=0.0, forward=None, method="svi"):
    """
    IV grid with IV^2 = SVI(ln K/F) on every slice, so total variance T * SVI
    is itself SVI per slice and grows with T (no calendar arbitrage).
    """
    fwd = spot * np.exp(r * MATURITIES) if forward is None else np.asarray(forward)
    ivs = np.sqrt(np.stack([svi_raw(np.log(STRIKES / fwd[j]), **SVI_PARAMS)
                            for j in range(len(MATURITIES))], axis=1))
    return VolSurface(STRIKES, MATURITIES, ivs, spot=spot, r=r, method=method, forward=forward)


def test_flat_surface_interpolates_flat():
    vs = VolSurface(STRIKES, MATURITIES, np.full((9, 4), 0.2), spot=100, r=0.01)
    assert vs.get_iv(97.3, 0.7) == pytest.approx(0.2, abs=1e-8)
    assert vs.check_arbitrage()["is_clean"]


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        VolSurface(STRIKES, MATURITIES, np.full((4, 9), 0.2), spot=100, r=0.0)


def test_svi_fit_recovers_parameters():
    k = np.linspace(-0.4, 0.4, 15)
    fit = fit_svi_slice(k, svi_raw(k, **SVI_PARAMS))
    assert fit["success"]
    assert fit["rmse"] < 1e-6


def test_svi_surface_reproduces_quotes():
    vs = svi_surface()
    for i in (1, 4, 7):
        for j in (0, 2):
            assert vs.get_iv(STRIKES[i], MATURITIES[j]) == pytest.approx(vs.ivs[i, j], abs=1e-4)


def test_svi_uses_the_supplied_forward_curve():
    forward = 100 * np.exp(0.08 * MATURITIES)  # carry differs from r=0
    vs = svi_surface(r=0.0, forward=forward)
    assert vs.forward_price(1.0) == pytest.approx(forward[2])
    assert vs.get_iv(STRIKES[3], 1.0) == pytest.approx(vs.ivs[3, 2], abs=1e-4)


def test_svi_falls_back_to_spline_with_warning():
    few_strikes = STRIKES[:3]
    ivs = np.full((3, 4), 0.2)
    with pytest.warns(RuntimeWarning, match="SVI fit unavailable"):
        vs = VolSurface(few_strikes, MATURITIES, ivs, spot=100, r=0.0, method="svi")
    assert vs.get_iv(90, 0.5) == pytest.approx(0.2, abs=1e-8)


def test_extrapolation_warns():
    vs = VolSurface(STRIKES, MATURITIES, np.full((9, 4), 0.2), spot=100, r=0.0)
    with pytest.warns(UserWarning, match="outside the surface range"):
        vs.get_iv(200, 0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        vs.get_surface(n_K=5, n_T=3)  # in-range grid must not warn


def test_calendar_arbitrage_detected():
    w = np.array([[0.04, 0.03]])  # total variance decreasing in T
    report = check_calendar_arbitrage(np.array([0.5, 1.0]), w)
    assert not report["is_clean"]
    assert report["violations"][0]["excess"] == pytest.approx(0.01)


def test_butterfly_clean_on_svi_slice():
    k = np.linspace(-0.4, 0.4, 15)
    assert check_butterfly_arbitrage(k, svi_raw(k, **SVI_PARAMS))["is_clean"]


def test_from_chain_with_maturity_column():
    rows = [{"strike": k, "maturity": t, "implied_vol": 0.25}
            for k in STRIKES for t in MATURITIES]
    vs = VolSurface.from_chain(pd.DataFrame(rows), spot=100, r=0.0)
    assert vs.ivs.shape == (9, 4)
    assert vs.get_iv(100, 1.0) == pytest.approx(0.25)


def test_check_arbitrage_report_prints(capsys):
    VolSurface(STRIKES, MATURITIES, np.full((9, 4), 0.2), spot=100, r=0.0).check_arbitrage(
        verbose=True
    )
    assert "Overall" in capsys.readouterr().out
