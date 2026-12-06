"""
stratoquant.portfolio
=====================
Performance metrics and portfolio analysis.

``metrics`` holds the return-series statistics (Sharpe, Sortino, drawdown, VaR,
...) used by both ``portfolio_analysis`` and the backtesting engine.
"""

from .analysis import portfolio_analysis
from .metrics import (
    drawdown,
    max_drawdown,
    performance_metrics,
    sharpe_ratio,
    sortino_ratio,
)

__all__ = [
    "portfolio_analysis",
    "performance_metrics",
    "sharpe_ratio",
    "sortino_ratio",
    "drawdown",
    "max_drawdown",
]
