"""Normality tests."""

import numpy as np
from scipy.stats import jarque_bera, shapiro


def _clean(y) -> np.ndarray:
    arr = np.asarray(y, dtype=float)
    return arr[np.isfinite(arr)]


def jarque_bera_test(y, alpha: float = 0.05, verbose: bool = False, plot: bool = False,
                     title_prefix: str = "") -> dict:
    """
    Jarque-Bera test. H0: the sample is normally distributed.

    Parameters
    ----------
    plot : also draw the distribution and QQ plot (via ``plots.plot_returns``);
           the figure is returned under the 'figure' key

    Returns
    -------
    dict with jb_stat, jb_p_value, is_normal (and figure when plot=True).
    """
    arr = _clean(y)
    stat, p_value = jarque_bera(arr)
    result = {"jb_stat": float(stat), "jb_p_value": float(p_value),
              "is_normal": bool(p_value > alpha)}

    if verbose:
        verdict = "normal" if result["is_normal"] else "not normal"
        print(f"Jarque-Bera: statistic={stat:.4f}  p-value={p_value:.4f}  -> {verdict}")
    if plot:
        import pandas as pd

        from ..plots.market import plot_returns

        result["figure"] = plot_returns(pd.Series(arr), label=title_prefix.strip())
    return result


def shapiro_wilk_test(y, alpha: float = 0.05, verbose: bool = False) -> dict:
    """
    Shapiro-Wilk test. H0: the sample is normally distributed.
    Most reliable for samples up to about 5000 observations.

    Returns
    -------
    dict with sw_stat, sw_p_value, is_normal.
    """
    stat, p_value = shapiro(_clean(y))
    result = {"sw_stat": float(stat), "sw_p_value": float(p_value),
              "is_normal": bool(p_value > alpha)}
    if verbose:
        verdict = "normal" if result["is_normal"] else "not normal"
        print(f"Shapiro-Wilk: statistic={stat:.4f}  p-value={p_value:.4f}  -> {verdict}")
    return result
