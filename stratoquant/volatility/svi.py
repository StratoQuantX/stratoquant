"""Gatheral's raw SVI parametrization of a single implied-variance smile."""

import numpy as np
from scipy.optimize import minimize

_PENALTY = 1e10


def svi_raw(k, a: float, b: float, rho: float, m: float, sigma: float) -> np.ndarray:
    """
    Raw SVI total implied variance.

        w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + sigma^2))

    Parameters
    ----------
    k     : log-moneyness ln(K / F)
    a     : variance level
    b     : wing slope (>= 0)
    rho   : rotation (-1 < rho < 1)
    m     : horizontal shift
    sigma : ATM curvature (> 0)
    """
    k = np.asarray(k, dtype=float)
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sigma**2))


def fit_svi_slice(
    log_moneyness,
    total_var,
    weights=None,
    n_restarts: int = 5,
    seed: int = 42,
) -> dict:
    """
    Fit raw SVI to one maturity slice by weighted least squares (L-BFGS-B with
    random restarts).

    Parameters
    ----------
    log_moneyness : k = ln(K / F) per strike
    total_var     : market total variance IV^2 * T per strike (any variance
                    measure works as long as it is used consistently)
    weights       : optional per-strike weights
    n_restarts    : number of starting points; the first is a heuristic guess
    seed          : seed for the random restarts

    Returns
    -------
    dict with:
        params    : {'a', 'b', 'rho', 'm', 'sigma'} or None if every start failed
        rmse      : unweighted RMSE of the fit in total-variance units
        success   : True when a finite fit was found. The optimizer's own
                    convergence flag is reported separately because L-BFGS-B
                    often flags good fits as not converged (line-search stops).
        converged : the optimizer's convergence flag for the best start
    """
    k = np.asarray(log_moneyness, dtype=float)
    w = np.asarray(total_var, dtype=float)
    wt = np.ones_like(k) if weights is None else np.asarray(weights, dtype=float)
    if len(k) < 5:
        raise ValueError("SVI has 5 parameters; at least 5 points are required.")

    def loss(params):
        a, b, rho, m, sigma = params
        if b < 0 or abs(rho) >= 1 or sigma <= 0:
            return _PENALTY
        model = svi_raw(k, a, b, rho, m, sigma)
        if np.any(model < 0):
            return _PENALTY
        return float(np.sum(wt * (w - model) ** 2))

    bounds = [
        (-w.max(), w.max() * 2),          # a may be negative as long as w(k) >= 0
        (0.0, 2.0),
        (-0.999, 0.999),
        (k.min() - 0.5, k.max() + 0.5),
        (1e-4, 1.0),
    ]
    rng = np.random.default_rng(seed)
    best = None

    for i in range(n_restarts):
        if i == 0:
            x0 = [w.min(), 0.1, -0.3, float(k[np.argmin(w)]), 0.1]
        else:
            x0 = [
                rng.uniform(0.0, w.max()),
                rng.uniform(0.01, 0.5),
                rng.uniform(-0.9, 0.5),
                rng.uniform(k.min(), k.max()),
                rng.uniform(0.05, 0.5),
            ]
        res = minimize(loss, x0, method="L-BFGS-B", bounds=bounds,
                       options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 2000})
        if res.fun < _PENALTY and (best is None or res.fun < best.fun):
            best = res

    if best is None:
        return {"params": None, "rmse": np.inf, "success": False, "converged": False}

    a, b, rho, m, sigma = (float(v) for v in best.x)
    rmse = float(np.sqrt(np.mean((w - svi_raw(k, a, b, rho, m, sigma)) ** 2)))
    return {
        "params": {"a": a, "b": b, "rho": rho, "m": m, "sigma": sigma},
        "rmse": rmse,
        "success": bool(np.isfinite(rmse)),
        "converged": bool(best.success),
    }
