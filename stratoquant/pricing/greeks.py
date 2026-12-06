"""
Black-Scholes Greeks (no dividends), fully vectorized.

Conventions
-----------
- vega, rho, volga, vanna, zomma are divided by 100 (per 1 percentage-point move).
- theta and charm are per calendar day (divided by 365) and measure the change
  as calendar time passes, i.e. ``-d/dT``.
- Scalar inputs return a float; any array input returns an ndarray.
- At expiry (T <= 0) every Greek is 0 except delta, which is the ITM indicator.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..core.constants import CALENDAR_DAYS_PER_YEAR
from ..core.validation import broadcast_inputs, check_option_type, check_positive, scalar_or_array
from .black_scholes import d1_d2


class _Inputs:
    """Broadcast inputs plus the quantities every Greek needs."""

    def __init__(self, S, K, T, r, sigma):
        check_positive(S=S, K=K, sigma=sigma)
        self.originals = (S, K, T, r, sigma)
        self.S, self.K, self.T, self.r, self.sigma = broadcast_inputs(S, K, T, r, sigma)
        self.d1, self.d2 = d1_d2(self.S, self.K, self.T, self.r, self.sigma)
        self.expired = self.T <= 0
        self.sqrt_T = np.sqrt(np.where(self.expired, np.nan, self.T))
        self.pdf_d1 = norm.pdf(self.d1)

    def finish(self, live, at_expiry=0.0):
        return scalar_or_array(np.where(self.expired, at_expiry, live), *self.originals)


# ── First order ─────────────────────────────────────────────────────────────────

def delta(S, K, T, r, sigma, option_type: str):
    """Delta, dV/dS. In [0, 1] for calls and [-1, 0] for puts."""
    check_option_type(option_type)
    x = _Inputs(S, K, T, r, sigma)
    if option_type == "call":
        return x.finish(norm.cdf(x.d1), np.where(x.S > x.K, 1.0, 0.0))
    return x.finish(norm.cdf(x.d1) - 1.0, np.where(x.S < x.K, -1.0, 0.0))


def gamma(S, K, T, r, sigma):
    """Gamma, d2V/dS2. Same for calls and puts."""
    x = _Inputs(S, K, T, r, sigma)
    return x.finish(x.pdf_d1 / (x.S * x.sigma * x.sqrt_T))


def vega(S, K, T, r, sigma):
    """Vega, dV/dsigma / 100 (per 1 vol point). Same for calls and puts."""
    x = _Inputs(S, K, T, r, sigma)
    return x.finish(x.S * x.pdf_d1 * x.sqrt_T / 100)


def theta(S, K, T, r, sigma, option_type: str):
    """Theta, value change per calendar day (-dV/dT / 365). Usually negative."""
    check_option_type(option_type)
    x = _Inputs(S, K, T, r, sigma)
    decay = -x.S * x.pdf_d1 * x.sigma / (2 * x.sqrt_T)
    carry = x.r * x.K * np.exp(-x.r * x.T)
    if option_type == "call":
        live = decay - carry * norm.cdf(x.d2)
    else:
        live = decay + carry * norm.cdf(-x.d2)
    return x.finish(live / CALENDAR_DAYS_PER_YEAR)


def rho(S, K, T, r, sigma, option_type: str):
    """Rho, dV/dr / 100 (per 1 percentage point of rate)."""
    check_option_type(option_type)
    x = _Inputs(S, K, T, r, sigma)
    discounted = x.K * x.T * np.exp(-x.r * x.T)
    if option_type == "call":
        live = discounted * norm.cdf(x.d2)
    else:
        live = -discounted * norm.cdf(-x.d2)
    return x.finish(live / 100)


# ── Second order ────────────────────────────────────────────────────────────────

def volga(S, K, T, r, sigma):
    """Volga (vomma), d2V/dsigma2 / 100. Same for calls and puts."""
    x = _Inputs(S, K, T, r, sigma)
    raw_vega = x.S * x.pdf_d1 * x.sqrt_T
    return x.finish(raw_vega * x.d1 * x.d2 / x.sigma / 100)


def vanna(S, K, T, r, sigma):
    """Vanna, d2V/dS dsigma / 100. Same for calls and puts."""
    x = _Inputs(S, K, T, r, sigma)
    return x.finish(-x.pdf_d1 * x.d2 / x.sigma / 100)


def charm(S, K, T, r, sigma, option_type: str):
    """
    Charm (delta decay): change in delta per calendar day (-dDelta/dT / 365).

    Without dividends call and put charm are identical, because put delta is
    call delta minus one. ``option_type`` is validated for API symmetry.
    """
    check_option_type(option_type)
    x = _Inputs(S, K, T, r, sigma)
    d_delta_dT = x.pdf_d1 * (2 * x.r * x.T - x.d2 * x.sigma * x.sqrt_T) / (
        2 * x.T * x.sigma * x.sqrt_T
    )
    return x.finish(-d_delta_dT / CALENDAR_DAYS_PER_YEAR)


# ── Third order ─────────────────────────────────────────────────────────────────

def speed(S, K, T, r, sigma):
    """Speed, d3V/dS3 (rate of change of gamma with spot)."""
    x = _Inputs(S, K, T, r, sigma)
    gam = x.pdf_d1 / (x.S * x.sigma * x.sqrt_T)
    return x.finish(-gam / x.S * (x.d1 / (x.sigma * x.sqrt_T) + 1))


def zomma(S, K, T, r, sigma):
    """Zomma, d3V/dS2 dsigma / 100 (sensitivity of gamma to vol)."""
    x = _Inputs(S, K, T, r, sigma)
    gam = x.pdf_d1 / (x.S * x.sigma * x.sqrt_T)
    return x.finish(gam * (x.d1 * x.d2 - 1) / x.sigma / 100)


# ── Convenience ─────────────────────────────────────────────────────────────────

GREEK_NAMES = (
    "delta", "gamma", "vega", "theta", "rho",
    "volga", "charm", "vanna", "speed", "zomma",
)

#: Greeks whose value depends on the option type.
TYPE_DEPENDENT_GREEKS = ("delta", "theta", "rho")


def all_greeks(S, K, T, r, sigma, option_type: str) -> dict:
    """All ten Greeks as a dict of floats or arrays."""
    check_option_type(option_type)
    return {
        "delta": delta(S, K, T, r, sigma, option_type),
        "gamma": gamma(S, K, T, r, sigma),
        "vega": vega(S, K, T, r, sigma),
        "theta": theta(S, K, T, r, sigma, option_type),
        "rho": rho(S, K, T, r, sigma, option_type),
        "volga": volga(S, K, T, r, sigma),
        "charm": charm(S, K, T, r, sigma, option_type),
        "vanna": vanna(S, K, T, r, sigma),
        "speed": speed(S, K, T, r, sigma),
        "zomma": zomma(S, K, T, r, sigma),
    }


def greeks_surface(S, K_grid, T_grid, r, sigma, option_type: str) -> pd.DataFrame:
    """
    All Greeks over a strike x maturity grid.

    Returns
    -------
    DataFrame with a (K, T) MultiIndex and one column per Greek.

    Example
    -------
    df = greeks_surface(100, np.linspace(80, 120, 9), [0.25, 0.5, 1.0], 0.05, 0.2, 'call')
    df['vega'].unstack('T')
    """
    K_grid = np.asarray(K_grid, dtype=float)
    T_grid = np.asarray(T_grid, dtype=float)
    K_mesh, T_mesh = np.meshgrid(K_grid, T_grid, indexing="ij")
    g = all_greeks(S, K_mesh, T_mesh, r, sigma, option_type)
    index = pd.MultiIndex.from_product([K_grid, T_grid], names=["K", "T"])
    return pd.DataFrame({name: vals.ravel() for name, vals in g.items()}, index=index)
