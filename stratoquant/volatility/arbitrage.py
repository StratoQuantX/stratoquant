"""Static-arbitrage checks for implied-volatility surfaces."""

import numpy as np
from scipy.interpolate import CubicSpline

_CALENDAR_TOL = 1e-8
_DENSITY_TOL = 1e-6


def check_calendar_arbitrage(maturities, total_var_matrix) -> dict:
    """
    Calendar-spread check: total variance w(K, T) must not decrease in T.

    Parameters
    ----------
    maturities       : sorted 1D array of maturities (years)
    total_var_matrix : array of shape (n_K, n_T) holding IV^2 * T

    Returns
    -------
    dict with 'violations' (list of dicts with K_idx, T_from, T_to, excess) and
    'is_clean' (bool).
    """
    maturities = np.asarray(maturities, dtype=float)
    w = np.asarray(total_var_matrix, dtype=float)
    drops = w[:, :-1] - w[:, 1:]  # positive where variance decreases
    bad_k, bad_t = np.nonzero(drops > _CALENDAR_TOL)
    violations = [
        {
            "K_idx": int(i),
            "T_from": float(maturities[j]),
            "T_to": float(maturities[j + 1]),
            "excess": float(drops[i, j]),
        }
        for i, j in zip(bad_k, bad_t)
    ]
    return {"violations": violations, "is_clean": not violations}


def check_butterfly_arbitrage(log_moneyness, total_var, n_points: int = 200) -> dict:
    """
    Butterfly check on one maturity slice: Gatheral's density proxy

        g(k) = (1 - k w'/(2w))^2 - (w'^2 / 4) (1/w + 1/4) + w''/2

    must be non-negative. Derivatives come from a cubic spline through the points.

    Returns
    -------
    dict with 'min_density' (float, NaN if fewer than 4 points), 'violations'
    (k values where g < 0) and 'is_clean' (bool).
    """
    k = np.asarray(log_moneyness, dtype=float)
    w = np.asarray(total_var, dtype=float)
    order = np.argsort(k)
    k, w = k[order], w[order]

    if len(k) < 4:
        return {"min_density": np.nan, "violations": [], "is_clean": True}

    spline = CubicSpline(k, w)
    k_fine = np.linspace(k[0], k[-1], n_points)
    w_f = np.maximum(spline(k_fine), 1e-10)
    w1 = spline(k_fine, 1)
    w2 = spline(k_fine, 2)

    g = (1 - k_fine * w1 / (2 * w_f)) ** 2 - (w1**2 / 4) * (1 / w_f + 0.25) + w2 / 2
    violations = k_fine[g < -_DENSITY_TOL].tolist()
    return {"min_density": float(g.min()), "violations": violations, "is_clean": not violations}
