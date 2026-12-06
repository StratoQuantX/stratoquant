"""Heston model calibration to option prices."""

import logging
import warnings

import numpy as np
from scipy.optimize import differential_evolution, minimize

from ..core.validation import check_option_type
from ..pricing.greeks import vega
from ..pricing.heston import heston_price
from ..volatility.implied import implied_volatility

logger = logging.getLogger(__name__)

#: (v0, kappa, theta, sigma, rho)
PARAM_NAMES = ("v0", "kappa", "theta", "sigma", "rho")
DEFAULT_BOUNDS = (
    (1e-4, 1.0),    # v0
    (0.1, 20.0),    # kappa
    (1e-4, 1.0),    # theta
    (1e-3, 2.0),    # sigma (vol of vol)
    (-0.99, 0.0),   # rho
)
_FAILED_PRICE_PENALTY = 1e6
_FALLBACK_VOL = 0.20


def _model_prices(params, S, K_flat, T_flat, r, option_type) -> np.ndarray:
    v0, kappa, theta, sigma, rho = params
    return np.array([
        heston_price(S, K, T, r, v0, kappa, theta, sigma, rho, option_type, warn_feller=False)
        for K, T in zip(K_flat, T_flat)
    ])


def _vega_weights(S, K_flat, T_flat, r, prices, option_type) -> np.ndarray:
    """Black-Scholes vega of each quote at its own implied vol, normalized to mean 1."""
    vols = np.empty(len(prices))
    for i, (K, T, p) in enumerate(zip(K_flat, T_flat, prices)):
        try:
            vols[i] = implied_volatility(p, S, K, T, r, option_type)
        except (ValueError, RuntimeError):
            vols[i] = _FALLBACK_VOL
    w = np.asarray(vega(S, K_flat, T_flat, r, vols), dtype=float)
    return w / w.mean()


def calibrate_heston(
    market_prices,
    S: float,
    K_grid,
    T_grid,
    r: float,
    option_type: str = "call",
    weights=None,
    use_vega_weights: bool = True,
    bounds=DEFAULT_BOUNDS,
    popsize: int = 12,
    maxiter: int = 300,
    seed: int | None = 42,
    verbose: bool = False,
) -> dict:
    """
    Calibrate Heston parameters to a strike x maturity grid of option prices.

    Minimizes the (optionally vega-weighted) RMSE between model and market
    prices: differential evolution for the global search, then an L-BFGS-B
    polish.

    Parameters
    ----------
    market_prices    : prices of shape (n_K, n_T), or flat in the same order
    S, r             : spot and risk-free rate
    K_grid, T_grid   : 1D strikes and maturities (years)
    option_type      : 'call' or 'put'
    weights          : custom per-option weights (override vega weights)
    use_vega_weights : weight each quote by its Black-Scholes vega at its own
                       implied vol, which emphasizes near-the-money options
    bounds           : parameter bounds in (v0, kappa, theta, sigma, rho) order
    popsize, maxiter : differential-evolution settings
    seed             : random seed
    verbose          : print a summary

    Returns
    -------
    dict with params, rmse, rmse_rel, model_prices, residuals, feller_ok,
    success (polish converged), de_success, n_evaluations.

    Notes
    -----
    Each objective evaluation prices every quote by numerical integration, so
    calibration takes from seconds to minutes. Reduce popsize/maxiter for a quick
    look. The Feller condition 2*kappa*theta > sigma^2 is not enforced; check
    ``feller_ok``.
    """
    check_option_type(option_type)
    K_grid = np.asarray(K_grid, dtype=float)
    T_grid = np.asarray(T_grid, dtype=float)
    prices = np.asarray(market_prices, dtype=float).reshape(len(K_grid), len(T_grid))

    K_flat = np.repeat(K_grid, len(T_grid))
    T_flat = np.tile(T_grid, len(K_grid))
    P_flat = prices.ravel()

    if weights is not None:
        w = np.asarray(weights, dtype=float).ravel()
        if w.shape != P_flat.shape:
            raise ValueError("weights must have one value per option.")
    elif use_vega_weights:
        w = _vega_weights(S, K_flat, T_flat, r, P_flat, option_type)
    else:
        w = np.ones_like(P_flat)

    n_evals = 0

    def objective(params) -> float:
        nonlocal n_evals
        n_evals += 1
        try:
            model = _model_prices(params, S, K_flat, T_flat, r, option_type)
        except RuntimeError:
            return _FAILED_PRICE_PENALTY
        return float(np.sqrt(np.mean(w * (P_flat - model) ** 2)))

    logger.info("Calibrating Heston on %d options (popsize=%d, maxiter=%d)",
                len(P_flat), popsize, maxiter)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # quad accuracy warnings in extreme regions
        de = differential_evolution(objective, bounds, seed=seed, popsize=popsize,
                                    maxiter=maxiter, tol=1e-6, polish=False)
        local = minimize(objective, de.x, method="L-BFGS-B", bounds=bounds,
                         options={"ftol": 1e-10, "gtol": 1e-8, "maxiter": 500})

    best = local.x if local.fun < de.fun else de.x
    model = _model_prices(best, S, K_flat, T_flat, r, option_type)
    residuals = P_flat - model
    rmse = float(np.sqrt(np.mean(residuals**2)))
    mean_price = float(P_flat.mean())
    params = dict(zip(PARAM_NAMES, (float(v) for v in best)))
    feller_ok = bool(2 * params["kappa"] * params["theta"] > params["sigma"] ** 2)

    result = {
        "params": params,
        "rmse": rmse,
        "rmse_rel": rmse / mean_price if mean_price > 0 else np.nan,
        "model_prices": model.reshape(prices.shape),
        "residuals": residuals.reshape(prices.shape),
        "feller_ok": feller_ok,
        "success": bool(local.success),
        "de_success": bool(de.success),
        "n_evaluations": n_evals,
    }
    if verbose:
        print(f"Heston calibration ({n_evals} evaluations)")
        for name, value in params.items():
            print(f"  {name:5s} = {value:.6f}")
        print(f"  RMSE = {rmse:.6f}  (relative {result['rmse_rel']:.2%})")
        print(f"  Feller condition: {'satisfied' if feller_ok else 'violated'}")
    return result
