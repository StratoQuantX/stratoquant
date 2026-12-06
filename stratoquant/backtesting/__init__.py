"""
stratoquant.backtesting
=======================
Vectorized signal backtesting.

A strategy is any callable ``strategy(data, params) -> pd.Series`` returning a
target position per bar (1 long, -1 short, 0 flat; fractional values are
allowed). ``Backtest`` turns the positions into net returns, metrics and plots.
"""

from .engine import Backtest
from .strategies import BollingerBreakout, MACrossStrategy, MomentumStrategy, RSIMeanReversion

__all__ = [
    "Backtest",
    "MACrossStrategy",
    "RSIMeanReversion",
    "BollingerBreakout",
    "MomentumStrategy",
]
