"""
Heston (1993) stochastic volatility model: semi-closed-form European prices.

The characteristic function uses the "little Heston trap" formulation
(Albrecher et al., 2007), which avoids the branch-cut discontinuity of the
original formula at long maturities. This module is the library's only Heston
implementation; calibration reuses it.
"""

import warnings

import numpy as np
import pandas as pd
from scipy.integrate import quad

from ..core.validation import check_option_type, check_positive

_INTEGRATION_UPPER = 200.0


def _probability(j: int, S, K, T, r, v0, kappa, theta, sigma, rho) -> float:
    """Risk-neutral probability P_j (j = 1, 2) by Fourier inversion."""
    u = 0.5 if j == 1 else -0.5
    b = kappa - rho * sigma if j == 1 else kappa
    a = kappa * theta
    x = np.log(S)
    log_K = np.log(K)

    def integrand(phi: float) -> float:
        iphi = 1j * phi
        beta = b - rho * sigma * iphi
        d = np.sqrt(beta**2 - sigma**2 * (2 * u * iphi - phi**2))
        g = (beta - d) / (beta + d)
        exp_neg_dT = np.exp(-d * T)
        C = r * iphi * T + a / sigma**2 * (
            (beta - d) * T - 2 * np.log((1 - g * exp_neg_dT) / (1 - g))
        )
        D = (beta - d) / sigma**2 * (1 - exp_neg_dT) / (1 - g * exp_neg_dT)
        return float((np.exp(C + D * v0 + iphi * (x - log_K)) / iphi).real)

    integral, _ = quad(integrand, 1e-8, _INTEGRATION_UPPER, limit=200)
    return 0.5 + integral / np.pi


def heston_price(
    S, K, T, r, v0, kappa, theta, sigma, rho,
    option_type: str,
    warn_feller: bool = True,
) -> float:
    """
    European option price under the Heston model.

    Parameters
    ----------
    S, K, T, r  : spot, strike, maturity (years), risk-free rate
    v0          : initial variance (0.04 = 20% vol)
    kappa       : mean-reversion speed
    theta       : long-run variance
    sigma       : volatility of variance
    rho         : spot/variance correlation, in (-1, 1)
    option_type : 'call' or 'put' (puts via put-call parity)
    warn_feller : warn when 2*kappa*theta <= sigma**2 (default: True)

    Returns
    -------
    float

    Raises
    ------
    RuntimeError if the numerical integration does not produce a finite price.
    """
    check_option_type(option_type)
    check_positive(S=S, K=K, T=T, v0=v0, kappa=kappa, theta=theta, sigma=sigma)
    if not -1 < rho < 1:
        raise ValueError(f"rho must be in (-1, 1), got {rho}.")

    if warn_feller and 2 * kappa * theta <= sigma**2:
        warnings.warn(
            f"Feller condition violated: 2*kappa*theta={2 * kappa * theta:.4f} <= "
            f"sigma^2={sigma**2:.4f}. Variance can reach zero.",
            RuntimeWarning,
            stacklevel=2,
        )

    params = (S, K, T, r, v0, kappa, theta, sigma, rho)
    p1 = _probability(1, *params)
    p2 = _probability(2, *params)

    discounted_K = K * np.exp(-r * T)
    call = S * p1 - discounted_K * p2
    if not np.isfinite(call):
        raise RuntimeError(
            f"Heston integration failed (S={S}, K={K}, T={T}, v0={v0}, kappa={kappa}, "
            f"theta={theta}, sigma={sigma}, rho={rho})."
        )
    return float(call if option_type == "call" else call - S + discounted_K)


def heston_price_surface(
    S, K_grid, T_grid, r, v0, kappa, theta, sigma, rho, option_type: str
) -> pd.DataFrame:
    """
    Heston prices over a strike x maturity grid.

    Returns
    -------
    DataFrame with index = K_grid and columns = T_grid.
    """
    K_grid = np.asarray(K_grid, dtype=float)
    T_grid = np.asarray(T_grid, dtype=float)
    if 2 * kappa * theta <= sigma**2:
        warnings.warn(
            "Feller condition violated (2*kappa*theta <= sigma^2). Variance can reach zero.",
            RuntimeWarning,
            stacklevel=2,
        )
    prices = np.array([
        [heston_price(S, K, T, r, v0, kappa, theta, sigma, rho, option_type, warn_feller=False)
         for T in T_grid]
        for K in K_grid
    ])
    return pd.DataFrame(prices, index=K_grid, columns=T_grid)
