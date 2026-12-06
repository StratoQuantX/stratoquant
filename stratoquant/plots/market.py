"""Price and return-distribution charts."""

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from scipy.stats import gaussian_kde, norm, probplot

from ..core.constants import TRADING_DAYS_PER_YEAR
from ..core.validation import require_columns
from ..tech_analysis.trend import SMA
from .style import AMBER, BLUE, GRAY, GREEN, RED, apply_style, new_figure, stats_box


def plot_price(
    ohlcv: pd.DataFrame,
    ticker: str = "",
    ma_periods: tuple[int, ...] = (20, 50),
    show_volume: bool = True,
):
    """
    Candlestick chart with moving averages and an optional volume panel.

    Example
    -------
    fig = plot_price(fetch_prices('AAPL', period='1y'), ticker='AAPL')
    """
    require_columns(ohlcv, ["open", "high", "low", "close"], "ohlcv")
    show_volume = show_volume and "volume" in ohlcv.columns

    fig = new_figure(14, 7 if show_volume else 5)
    gs = GridSpec(2 if show_volume else 1, 1, figure=fig, hspace=0.06,
                  height_ratios=[3, 1] if show_volume else [1])
    ax = fig.add_subplot(gs[0])

    x = np.arange(len(ohlcv))
    up = (ohlcv["close"] >= ohlcv["open"]).to_numpy()
    for mask, color in ((up, GREEN), (~up, RED)):
        rows = ohlcv[mask]
        ax.bar(x[mask], rows["close"] - rows["open"], bottom=rows["open"], width=0.6,
               color=color, alpha=0.85, zorder=3)
        ax.vlines(x[mask], rows["low"], rows["high"], color=color, linewidth=0.8, zorder=2)

    ma_colors = [BLUE, AMBER, GRAY]
    for i, period in enumerate(ma_periods):
        if len(ohlcv) > period:
            ax.plot(x, SMA(ohlcv["close"], period).to_numpy(), linewidth=1.2,
                    color=ma_colors[i % len(ma_colors)], label=f"SMA {period}", zorder=4)

    step = max(1, len(ohlcv) // 8)
    ticks = list(range(0, len(ohlcv), step))
    ax.set_xticks(ticks)
    ax.set_xticklabels([ohlcv.index[i].strftime("%Y-%m-%d") for i in ticks],
                       rotation=30, ha="right", fontsize=7)
    apply_style(ax, title=f"{ticker} price" if ticker else "Price", ylabel="Price")
    if ma_periods:
        ax.legend(fontsize=8, framealpha=0.8)

    if show_volume:
        ax_vol = fig.add_subplot(gs[1], sharex=ax)
        for mask, color in ((up, GREEN), (~up, RED)):
            ax_vol.bar(x[mask], ohlcv["volume"][mask], width=0.6, color=color, alpha=0.6)
        ax_vol.yaxis.set_major_formatter(mticker.FuncFormatter(
            lambda v, _: f"{v / 1e6:.1f}M" if v >= 1e6 else f"{v / 1e3:.0f}K"))
        plt.setp(ax.get_xticklabels(), visible=False)
        apply_style(ax_vol, ylabel="Volume")

    return fig


def plot_returns(returns: pd.Series, label: str = "", bins: int = 60):
    """
    Return distribution: histogram, KDE and fitted normal, plus a normal QQ plot.

    Example
    -------
    fig = plot_returns(ohlcv['close'].pct_change().dropna(), label='SPY')
    """
    r = pd.Series(returns).dropna().to_numpy(dtype=float)
    fig = new_figure(13, 5)
    gs = GridSpec(1, 2, figure=fig, wspace=0.3)

    ax1 = fig.add_subplot(gs[0])
    ax1.hist(r, bins=bins, density=True, color=BLUE, alpha=0.35, edgecolor="white",
             linewidth=0.3, zorder=2)
    grid = np.linspace(r.min(), r.max(), 300)
    ax1.plot(grid, gaussian_kde(r)(grid), color=BLUE, linewidth=1.8, label="KDE", zorder=3)
    mu, std = r.mean(), r.std()
    ax1.plot(grid, norm.pdf(grid, mu, std), color=RED, linewidth=1.5, linestyle="--",
             label="Normal", zorder=3)
    series = pd.Series(r)
    stats_box(ax1, f"mu = {mu:.4f}\nsigma = {std:.4f}\n"
                   f"Ann. vol = {std * np.sqrt(TRADING_DAYS_PER_YEAR):.2%}\n"
                   f"Skew = {series.skew():.3f}\nKurt = {series.kurt():.3f}")
    ax1.legend(fontsize=8)
    apply_style(ax1, title=f"Return distribution: {label}" if label else "Return distribution",
                xlabel="Return", ylabel="Density")

    ax2 = fig.add_subplot(gs[1])
    (osm, osr), (slope, intercept, _) = probplot(r, dist="norm")
    ax2.scatter(osm, osr, s=8, color=BLUE, alpha=0.5, zorder=3)
    line = np.array([osm[0], osm[-1]])
    ax2.plot(line, slope * line + intercept, color=RED, linewidth=1.5, linestyle="--",
             label="Normal line")
    ax2.legend(fontsize=8)
    apply_style(ax2, title="QQ plot vs normal", xlabel="Theoretical quantiles",
                ylabel="Sample quantiles")

    return fig
