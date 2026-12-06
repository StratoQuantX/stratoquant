"""Implied-volatility smile and surface charts."""

import matplotlib.pyplot as plt
import numpy as np

from ..volatility.svi import fit_svi_slice, svi_raw
from .style import (
    AMBER,
    BLUE,
    DARK,
    GRAY,
    RED,
    SERIES_COLORS,
    apply_style,
    percent_axis,
    style_3d,
)

# Display range for vol surfaces, in percent. Values outside are clipped only
# in the picture, never in the data.
_SURFACE_DISPLAY_RANGE = (0.5, 150.0)


def plot_vol_smile(strikes, ivs, spot: float | None = None, expiry: str = "", ticker: str = "",
                   option_type: str = "call", fit_svi: bool = False):
    """
    Implied-volatility smile for one expiry, with an optional raw-SVI overlay.

    Example
    -------
    chain = fetch_option_chain('SPY', option_type='call')
    fig = plot_vol_smile(chain['strike'], chain['implied_volatility'],
                         spot=chain.attrs['spot'], ticker='SPY')
    """
    strikes = np.asarray(strikes, dtype=float)
    ivs = np.asarray(ivs, dtype=float)
    keep = np.isfinite(ivs) & (ivs > 0.001)
    order = np.argsort(strikes[keep])
    strikes, ivs = strikes[keep][order], ivs[keep][order]

    fig, ax = plt.subplots(figsize=(10, 5), facecolor="white")
    ax.scatter(strikes, ivs * 100, color=BLUE, s=28, zorder=4, alpha=0.8, label="Market IV")
    ax.plot(strikes, ivs * 100, color=BLUE, linewidth=1.2, alpha=0.5, zorder=3)
    if spot is not None:
        ax.axvline(spot, color=RED, linewidth=1.2, linestyle="--", alpha=0.7,
                   label=f"Spot = {spot:.2f}")

    if fit_svi and len(strikes) >= 5:
        anchor = spot if spot else float(strikes.mean())
        k = np.log(strikes / anchor)
        fit = fit_svi_slice(k, ivs**2)  # implied variance; no maturity needed for the shape
        if fit["success"]:
            k_fine = np.linspace(k.min(), k.max(), 300)
            iv_fit = np.sqrt(np.maximum(svi_raw(k_fine, **fit["params"]), 0)) * 100
            ax.plot(anchor * np.exp(k_fine), iv_fit, color=AMBER, linewidth=2.0,
                    label="SVI fit", zorder=5)

    percent_axis(ax.yaxis, decimals=1)
    ax.legend(fontsize=9)
    title = f"Vol smile: {ticker} {option_type}" if ticker else "Vol smile"
    if expiry:
        title += f" | expiry {expiry}"
    apply_style(ax, title=title, xlabel="Strike", ylabel="Implied vol (%)")
    fig.tight_layout()
    return fig


def plot_vol_surface(surface, kind: str = "surface", T_list=None, cmap: str = "RdYlBu_r"):
    """
    Plot a ``VolSurface``: 3D surface (``kind='surface'``) or smiles per maturity
    with the quoted points overlaid (``kind='smile'``).
    """
    if kind == "surface":
        grid = surface.get_surface(n_K=60, n_T=25)
        K, T = grid.index.to_numpy(), grid.columns.to_numpy()
        Z = np.clip(grid.to_numpy() * 100, *_SURFACE_DISPLAY_RANGE)
        K_mesh, T_mesh = np.meshgrid(K, T, indexing="ij")

        fig = plt.figure(figsize=(13, 7), facecolor="white")
        ax = fig.add_subplot(111, projection="3d")
        surf = ax.plot_surface(K_mesh, T_mesh, Z, cmap=cmap, alpha=0.90, linewidth=0,
                               antialiased=True)
        atm = int(np.argmin(np.abs(K - surface.spot)))
        ax.plot(np.full(len(T), K[atm]), T, Z[atm, :], color=DARK, linewidth=1.8,
                linestyle="--", alpha=0.8, label="ATM")
        fig.colorbar(surf, ax=ax, shrink=0.45, pad=0.08).set_label("Implied vol (%)", fontsize=9)
        style_3d(ax, f"Implied volatility surface | S={surface.spot:.2f}, r={surface.r:.1%}",
                 "Strike K", "Maturity T (y)", "IV (%)")
        ax.legend(fontsize=8)

    elif kind == "smile":
        maturities = list(surface.maturities) if T_list is None else list(T_list)
        fig, ax = plt.subplots(figsize=(11, 6), facecolor="white")
        for i, T_j in enumerate(maturities):
            color = SERIES_COLORS[i % len(SERIES_COLORS)]
            smile = surface.get_smile(T_j) * 100
            ax.plot(smile.index, smile.to_numpy(), linewidth=1.8, color=color,
                    label=f"T = {T_j:.2f}y", zorder=3)
            j = int(np.argmin(np.abs(surface.maturities - T_j)))
            ax.scatter(surface.strikes, surface.ivs[:, j] * 100, color=color, s=22,
                       alpha=0.75, zorder=4)
        ax.axvline(surface.spot, color=GRAY, linewidth=1.0, linestyle=":", alpha=0.6,
                   label=f"Spot = {surface.spot:.2f}")
        percent_axis(ax.yaxis, decimals=1)
        apply_style(ax, title=f"Vol smiles | S={surface.spot:.2f}, r={surface.r:.1%}",
                    xlabel="Strike K", ylabel="Implied vol (%)")
        ax.legend(fontsize=9)

    else:
        raise ValueError(f"kind must be 'surface' or 'smile', got '{kind}'.")

    fig.tight_layout()
    return fig
