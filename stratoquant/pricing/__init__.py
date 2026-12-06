"""
stratoquant.pricing
===================
European option pricing models and Black-Scholes sensitivities.

- ``black_scholes`` : closed-form price, vectorized, plus the shared d1/d2
- ``greeks``        : ten Black-Scholes Greeks, vectorized
- ``binomial``      : Cox-Ross-Rubinstein tree
- ``monte_carlo``   : GBM terminal-value Monte Carlo with antithetic variates
- ``heston``        : Heston (1993) stochastic volatility, semi-closed form
"""

from .binomial import binomial_tree_pricing
from .black_scholes import black_scholes_price, bs_price_surface, d1_d2
from .greeks import (
    all_greeks,
    charm,
    delta,
    gamma,
    greeks_surface,
    rho,
    speed,
    theta,
    vanna,
    vega,
    volga,
    zomma,
)
from .heston import heston_price, heston_price_surface
from .monte_carlo import monte_carlo_pricing

__all__ = [
    "black_scholes_price",
    "bs_price_surface",
    "d1_d2",
    "binomial_tree_pricing",
    "monte_carlo_pricing",
    "heston_price",
    "heston_price_surface",
    "delta",
    "gamma",
    "vega",
    "theta",
    "rho",
    "volga",
    "charm",
    "vanna",
    "speed",
    "zomma",
    "all_greeks",
    "greeks_surface",
]
