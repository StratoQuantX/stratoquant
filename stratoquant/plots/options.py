"""Option payoff, price and Greek charts."""

import matplotlib.pyplot as plt
import numpy as np

from ..pricing.black_scholes import bs_price_surface
from ..pricing.greeks import GREEK_NAMES, TYPE_DEPENDENT_GREEKS, all_greeks, greeks_surface
from .style import BLUE, DARK, GRAY, GREEN, RED, SERIES_COLORS, apply_style, style_3d


def _check_greek(greek: str) -> None:
    if greek not in GREEK_NAMES:
        raise ValueError(f"greek must be one of {GREEK_NAMES}, got '{greek}'.")


def _surface_3d(K, T, Z, cmap, color_label, atm_strike, atm_color):
    """3D surface over a (K, T) grid with an at-the-money line."""
    K_mesh, T_mesh = np.meshgrid(K, T, indexing="ij")
    fig = plt.figure(figsize=(12, 7), facecolor="white")
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(K_mesh, T_mesh, Z, cmap=cmap, alpha=0.88, linewidth=0,
                           antialiased=True)
    fig.colorbar(surf, ax=ax, shrink=0.5, pad=0.08, label=color_label)
    atm = int(np.argmin(np.abs(K - atm_strike)))
    ax.plot(np.full(len(T), K[atm]), T, Z[atm, :], color=atm_color, linewidth=1.5,
            linestyle="--", alpha=0.8, label="ATM")
    ax.legend(fontsize=8)
    return fig, ax


def plot_greeks_profile(K: float, T: float, r: float, sigma: float, greek: str = "delta",
                        S_range: tuple | None = None, n_points: int = 200):
    """
    A Greek as a function of spot, for the call and (when different) the put.

    Example
    -------
    fig = plot_greeks_profile(K=100, T=1.0, r=0.05, sigma=0.2, greek='gamma')
    """
    _check_greek(greek)
    if S_range is None:
        S_range = (K * 0.5, K * 1.5)
    S = np.linspace(S_range[0], S_range[1], n_points)
    call = all_greeks(S, K, T, r, sigma, "call")[greek]

    fig, ax = plt.subplots(figsize=(10, 5), facecolor="white")
    ax.plot(S, call, color=BLUE, linewidth=2.0, label="Call", zorder=3)
    if greek in TYPE_DEPENDENT_GREEKS:
        put = all_greeks(S, K, T, r, sigma, "put")[greek]
        ax.plot(S, put, color=RED, linewidth=2.0, linestyle="--", label="Put", zorder=3)

    ax.axvline(K, color=GRAY, linewidth=1.0, linestyle=":", alpha=0.7, label=f"K = {K}")
    ax.axhline(0, color=DARK, linewidth=0.5, alpha=0.3)
    atm = int(np.argmin(np.abs(S - K)))
    ax.scatter([S[atm]], [call[atm]], color=BLUE, s=60, zorder=5)
    ax.annotate(f"{call[atm]:.4f}", xy=(S[atm], call[atm]), xytext=(8, 8),
                textcoords="offset points", fontsize=8, color=BLUE)
    ax.legend(fontsize=9)
    apply_style(ax, title=f"{greek.capitalize()} profile | K={K}, T={T}y, "
                          f"sigma={sigma:.0%}, r={r:.1%}",
                xlabel="Spot price (S)", ylabel=greek.capitalize())
    fig.tight_layout()
    return fig


def plot_greeks_surface(S: float, K_grid, T_grid, r: float, sigma: float, greek: str = "delta",
                        option_type: str = "call", cmap: str = "RdYlBu_r"):
    """
    3D surface of a Greek over a strike x maturity grid.

    Example
    -------
    fig = plot_greeks_surface(100, np.linspace(80, 120, 30), np.linspace(0.1, 2, 20),
                              0.05, 0.2, greek='vega')
    """
    _check_greek(greek)
    df = greeks_surface(S, K_grid, T_grid, r, sigma, option_type)
    K = df.index.get_level_values("K").unique().to_numpy()
    T = df.index.get_level_values("T").unique().to_numpy()
    Z = df[greek].to_numpy().reshape(len(K), len(T))

    fig, ax = _surface_3d(K, T, Z, cmap, greek.capitalize(), S, DARK)
    style_3d(ax, f"{greek.capitalize()} surface, {option_type} | S={S}, sigma={sigma:.0%}, "
                 f"r={r:.1%}", "Strike K", "Maturity T (y)", greek.capitalize())
    fig.tight_layout()
    return fig


def plot_bs_surface(S: float, K_grid, T_grid, r: float, sigma: float,
                    option_type: str = "call", cmap: str = "viridis"):
    """3D Black-Scholes price surface over a strike x maturity grid."""
    df = bs_price_surface(S, K_grid, T_grid, r, sigma, option_type)
    K, T, Z = df.index.to_numpy(), df.columns.to_numpy(), df.to_numpy()

    fig, ax = _surface_3d(K, T, Z, cmap, "Option price", S, RED)
    style_3d(ax, f"Black-Scholes {option_type} price | S={S}, sigma={sigma:.0%}, r={r:.1%}",
             "Strike K", "Maturity T (y)", "Price")
    fig.tight_layout()
    return fig


def plot_payoff(legs: list[dict], S_range: tuple | None = None, n_points: int = 300):
    """
    Profit and loss at expiry of a single- or multi-leg option position.

    Each leg is a dict with keys: K, type ('call'/'put'), position ('long'/'short',
    default long), premium (paid per contract, default 0), quantity (default 1),
    label (optional).

    Example
    -------
    fig = plot_payoff([
        {'K': 100, 'type': 'call', 'position': 'long', 'premium': 5.0},
        {'K': 100, 'type': 'put',  'position': 'long', 'premium': 4.0},
    ])
    """
    if not legs:
        raise ValueError("legs must contain at least one option.")
    strikes = [leg["K"] for leg in legs]
    K_mid = float(np.mean(strikes))
    if S_range is None:
        span = max(abs(k - K_mid) for k in strikes) + K_mid * 0.3
        S_range = (K_mid - span, K_mid + span)

    S = np.linspace(S_range[0], S_range[1], n_points)
    total = np.zeros(n_points)
    fig, ax = plt.subplots(figsize=(10, 5), facecolor="white")

    for i, leg in enumerate(legs):
        K, kind = leg["K"], leg["type"].lower()
        if kind not in ("call", "put"):
            raise ValueError(f"leg type must be 'call' or 'put', got {leg['type']!r}.")
        position = leg.get("position", "long").lower()
        payoff = np.maximum(S - K, 0) if kind == "call" else np.maximum(K - S, 0)
        sign = 1 if position == "long" else -1
        pnl = sign * leg.get("quantity", 1.0) * (payoff - leg.get("premium", 0.0))
        total += pnl
        label = leg.get("label", f"{position.capitalize()} {kind.capitalize()} K={K}")
        ax.plot(S, pnl, linewidth=1.2, color=SERIES_COLORS[i % len(SERIES_COLORS)],
                alpha=0.5, linestyle="--", label=label)

    ax.plot(S, total, linewidth=2.2, color=DARK, label="Total P&L", zorder=5)
    ax.fill_between(S, total, 0, where=total >= 0, alpha=0.10, color=GREEN)
    ax.fill_between(S, total, 0, where=total < 0, alpha=0.10, color=RED)

    for idx in np.where(np.diff(np.sign(total)))[0]:
        be = np.interp(0, [total[idx], total[idx + 1]], [S[idx], S[idx + 1]])
        ax.axvline(be, color=GRAY, linewidth=0.8, linestyle=":", alpha=0.7)
        ax.text(be, ax.get_ylim()[0] * 0.9, f"BE\n{be:.1f}", ha="center", fontsize=7, color=GRAY)

    ax.axhline(0, color=DARK, linewidth=0.8, alpha=0.4)
    for K in strikes:
        ax.axvline(K, color=GRAY, linewidth=0.6, linestyle=":", alpha=0.4)
    ax.legend(fontsize=8, loc="upper left")
    apply_style(ax, title="Payoff at expiry", xlabel="Spot price at expiry", ylabel="P&L")
    fig.tight_layout()
    return fig
