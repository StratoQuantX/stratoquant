"""
stratoquant.plots
=================
Matplotlib visualizations. This is the top layer: it may import any other
subpackage, and nothing imports it at module level.

Every function returns a ``matplotlib.figure.Figure`` and never calls
``plt.show()``, so the caller decides whether to display, save or test it:

    fig = sq.plot_payoff(legs)
    fig.savefig('payoff.png', dpi=150)
"""

from .market import plot_price, plot_returns
from .options import plot_bs_surface, plot_greeks_profile, plot_greeks_surface, plot_payoff
from .portfolio import plot_portfolio
from .volatility import plot_vol_smile, plot_vol_surface

__all__ = [
    "plot_price",
    "plot_returns",
    "plot_greeks_profile",
    "plot_greeks_surface",
    "plot_payoff",
    "plot_bs_surface",
    "plot_vol_smile",
    "plot_vol_surface",
    "plot_portfolio",
]
