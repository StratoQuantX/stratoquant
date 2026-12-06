"""Backtest results chart."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

from .portfolio import drawdown_panel
from .style import (
    AMBER,
    BLUE,
    DARK,
    GRAY,
    GREEN,
    RED,
    apply_style,
    new_figure,
    percent_axis,
    stats_box,
)


def plot_backtest(backtest, benchmark: pd.Series | None = None):
    """
    Four-panel chart of a ``Backtest`` that has been run: equity versus buy and
    hold, drawdown, position, and per-bar net returns.
    """
    df, m = backtest.results, backtest.metrics
    capital = backtest.initial_capital
    name = getattr(backtest.strategy, "__name__", str(backtest.strategy))

    fig = new_figure(14, 11)
    gs = GridSpec(4, 1, figure=fig, hspace=0.10, height_ratios=[3, 1.2, 1.2, 1.2])

    ax1 = fig.add_subplot(gs[0])
    ax1.plot(df.index, df["equity"], color=BLUE, linewidth=1.8, label="Strategy", zorder=3)
    buy_hold = capital * (1 + df["price_return"]).cumprod()
    ax1.plot(df.index, buy_hold, color=GRAY, linewidth=1.2, linestyle="--",
             label="Buy & hold", zorder=2, alpha=0.7)
    if benchmark is not None:
        bench = capital * (1 + benchmark.reindex(df.index).fillna(0)).cumprod()
        ax1.plot(df.index, bench, color=AMBER, linewidth=1.2, linestyle=":",
                 label="Benchmark", zorder=2, alpha=0.8)
    ax1.axhline(capital, color=DARK, linewidth=0.5, alpha=0.3)
    ax1.fill_between(df.index, capital, df["equity"], where=df["equity"] >= capital,
                     alpha=0.07, color=BLUE)
    ax1.fill_between(df.index, capital, df["equity"], where=df["equity"] < capital,
                     alpha=0.07, color=RED)

    def fmt(key, spec):
        value = m.get(key, np.nan)
        return "n/a" if value is None or np.isnan(value) else format(value, spec)

    stats_box(ax1, f"Total return : {fmt('total_return', '+.1%')}\n"
                   f"Ann. return  : {fmt('ann_return', '+.1%')}\n"
                   f"Sharpe       : {fmt('sharpe_ratio', '.2f')}\n"
                   f"Sortino      : {fmt('sortino_ratio', '.2f')}\n"
                   f"Max DD       : {fmt('max_drawdown', '.1%')}\n"
                   f"Win rate     : {fmt('win_rate', '.1%')}")
    ax1.legend(fontsize=8, loc="upper right")
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    apply_style(ax1, title=f"Backtest: {name} | cost={backtest.cost_bps}bps "
                           f"slippage={backtest.slippage_bps}bps", ylabel="Equity")

    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    drawdown_panel(ax2, df["drawdown"], m["max_drawdown"])

    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    pos = df["position"]
    ax3.fill_between(df.index, pos, 0, where=pos > 0, color=BLUE, alpha=0.5, label="Long")
    ax3.fill_between(df.index, pos, 0, where=pos < 0, color=RED, alpha=0.5, label="Short")
    ax3.axhline(0, color=DARK, linewidth=0.5, alpha=0.4)
    limit = max(1.0, float(pos.abs().max())) * 1.5
    ax3.set_ylim(-limit, limit)
    ax3.legend(fontsize=8, loc="upper right")
    apply_style(ax3, ylabel="Position")

    ax4 = fig.add_subplot(gs[3], sharex=ax1)
    colors = np.where(df["net_return"] >= 0, GREEN, RED)
    ax4.bar(df.index, df["net_return"], color=colors, alpha=0.6, width=1.0)
    ax4.axhline(0, color=DARK, linewidth=0.5, alpha=0.4)
    percent_axis(ax4.yaxis, decimals=1, scale=100)
    apply_style(ax4, ylabel="Net return")

    for ax in (ax1, ax2, ax3):
        plt.setp(ax.get_xticklabels(), visible=False)
    return fig
