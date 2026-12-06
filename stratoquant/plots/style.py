"""Shared palette and axes styling for every StratoQuant figure."""

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

BLUE = "#2563EB"
RED = "#DC2626"
GREEN = "#16A34A"
AMBER = "#D97706"
GRAY = "#6B7280"
LIGHT = "#F3F4F6"
DARK = "#111827"
GRID = "#E5E7EB"

SERIES_COLORS = [BLUE, RED, GREEN, AMBER, "#7C3AED", "#0891B2", "#BE185D", "#B45309"]


def apply_style(ax, title: str = "", xlabel: str = "", ylabel: str = "", grid: bool = True):
    """Consistent title, label, tick, spine and grid styling for a 2D Axes."""
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8, color=DARK)
    ax.set_xlabel(xlabel, fontsize=9, color=GRAY)
    ax.set_ylabel(ylabel, fontsize=9, color=GRAY)
    ax.tick_params(labelsize=8, colors=GRAY)
    for spine in ax.spines.values():
        spine.set_color(GRID)
        spine.set_linewidth(0.8)
    if grid:
        ax.grid(True, color=GRID, linewidth=0.5, linestyle="--", alpha=0.7)
        ax.set_axisbelow(True)
    ax.set_facecolor("white")
    return ax


def style_3d(ax, title: str, xlabel: str, ylabel: str, zlabel: str):
    """Labels and title for a 3D Axes."""
    ax.set_facecolor("white")
    ax.set_xlabel(xlabel, fontsize=9, color=GRAY)
    ax.set_ylabel(ylabel, fontsize=9, color=GRAY)
    ax.set_zlabel(zlabel, fontsize=9, color=GRAY)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=12, color=DARK)
    ax.tick_params(labelsize=7)
    return ax


def new_figure(width: float = 12, height: float = 6):
    """White-background figure using constrained layout (works with GridSpec panels)."""
    return plt.figure(figsize=(width, height), facecolor="white", layout="constrained")


def stats_box(ax, text: str) -> None:
    """Monospace annotation box in the top-left corner of ``ax``."""
    ax.text(0.02, 0.97, text, transform=ax.transAxes, fontsize=8, va="top",
            fontfamily="monospace",
            bbox={"boxstyle": "round,pad=0.4", "facecolor": LIGHT, "alpha": 0.9})


def percent_axis(axis, decimals: int = 0, scale: float = 1.0) -> None:
    """Format an axis (``ax.yaxis``) as percentages of ``value * scale``."""
    axis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v * scale:.{decimals}f}%"))
