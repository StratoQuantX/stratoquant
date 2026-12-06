"""Portfolio performance dashboard."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

from ..core.constants import DEFAULT_RISK_FREE_RATE, periods_per_year
from ..portfolio.analysis import portfolio_analysis
from .style import BLUE, DARK, GRAY, GREEN, RED, apply_style, new_figure, percent_axis, stats_box


def drawdown_panel(ax, drawdown: pd.Series, max_dd: float) -> None:
    """Shaded drawdown series with the maximum drawdown marked."""
    ax.fill_between(drawdown.index, drawdown.to_numpy(), 0, color=RED, alpha=0.4)
    ax.plot(drawdown.index, drawdown.to_numpy(), color=RED, linewidth=0.8)
    ax.axhline(max_dd, color=DARK, linewidth=0.8, linestyle="--", alpha=0.5,
               label=f"Max DD = {max_dd:.1%}")
    ax.legend(fontsize=8)
    percent_axis(ax.yaxis, decimals=0, scale=100)
    apply_style(ax, ylabel="Drawdown")


def plot_portfolio(
    returns: pd.DataFrame,
    weights=None,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
    freq: str = "daily",
    benchmark: pd.Series | None = None,
    label: str = "Portfolio",
):
    """
    Portfolio dashboard: wealth index, drawdown and rolling one-year Sharpe ratio.

    Example
    -------
    fig = plot_portfolio(fetch_returns(['AAPL', 'MSFT', 'GOOG'], period='2y'))
    """
    periods = periods_per_year(freq)
    res = portfolio_analysis(returns, weights=weights, risk_free_rate=risk_free_rate, freq=freq)
    port, wealth = res["returns"], res["cumulative_index"]

    fig = new_figure(14, 9)
    gs = GridSpec(3, 1, figure=fig, hspace=0.12, height_ratios=[3, 1.5, 1.5])

    ax1 = fig.add_subplot(gs[0])
    ax1.plot(wealth.index, wealth.to_numpy(), color=BLUE, linewidth=1.8, label=label, zorder=3)
    if benchmark is not None:
        bench = (1 + benchmark.reindex(port.index).fillna(0)).cumprod()
        ax1.plot(bench.index, bench.to_numpy(), color=GRAY, linewidth=1.2, linestyle="--",
                 label="Benchmark", zorder=2, alpha=0.8)
    ax1.axhline(1.0, color=DARK, linewidth=0.5, alpha=0.3)
    ax1.fill_between(wealth.index, 1.0, wealth.to_numpy(), where=wealth.to_numpy() >= 1.0,
                     alpha=0.08, color=BLUE)
    ax1.fill_between(wealth.index, 1.0, wealth.to_numpy(), where=wealth.to_numpy() < 1.0,
                     alpha=0.08, color=RED)
    stats_box(ax1, f"Total return : {wealth.iloc[-1] - 1:+.1%}\n"
                   f"Ann. vol     : {res['volatility']:.1%}\n"
                   f"Sharpe       : {res['sharpe_ratio']:.2f}\n"
                   f"Max drawdown : {res['max_drawdown']:.1%}")
    ax1.legend(fontsize=9)
    apply_style(ax1, title=f"{label}: performance", ylabel="Wealth index")

    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    drawdown_panel(ax2, res["drawdown"], res["max_drawdown"])

    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    window = max(2, min(periods, len(port) // 2))
    excess = port - risk_free_rate / periods
    rolling = (excess.rolling(window).mean() / port.rolling(window).std()
               * np.sqrt(periods)).dropna()
    ax3.plot(rolling.index, rolling.to_numpy(), color=GREEN, linewidth=1.2)
    ax3.axhline(0, color=DARK, linewidth=0.5, alpha=0.3)
    ax3.axhline(1, color=GREEN, linewidth=0.5, linestyle=":", alpha=0.5)
    ax3.fill_between(rolling.index, rolling.to_numpy(), 0, where=rolling.to_numpy() >= 0,
                     alpha=0.12, color=GREEN)
    ax3.fill_between(rolling.index, rolling.to_numpy(), 0, where=rolling.to_numpy() < 0,
                     alpha=0.12, color=RED)
    apply_style(ax3, ylabel=f"Rolling Sharpe ({window} periods)")

    plt.setp(ax1.get_xticklabels(), visible=False)
    plt.setp(ax2.get_xticklabels(), visible=False)
    return fig
