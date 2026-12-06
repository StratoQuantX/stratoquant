"""Unit-root and stationarity tests."""

import inspect
import warnings

import numpy as np

from ._report import print_table, result_table


def _clean(y) -> np.ndarray:
    arr = np.asarray(y, dtype=float)
    return arr[np.isfinite(arr)]


def _tuple_result(func, *args, **kwargs):
    """
    Call a statsmodels test asking for its classic tuple result.

    statsmodels 0.15 added ``result_object`` (and warns unless it is given);
    0.14 does not accept it.
    """
    if "result_object" in inspect.signature(func).parameters:
        kwargs["result_object"] = False
    return func(*args, **kwargs)


def _crit_rows(crit_vals: dict) -> dict:
    return {f"critical {level}": f"{value:.4f}" for level, value in crit_vals.items()}


def adf_test(y, alpha: float = 0.05, verbose: bool = False) -> dict:
    """
    Augmented Dickey-Fuller test. H0: unit root (non-stationary).

    Returns
    -------
    dict with test_statistic, p_value, lags, n_obs, critical_values,
    is_stationary and table (a printable DataFrame).
    """
    from statsmodels.tsa.stattools import adfuller

    stat, p_value, lags, n_obs, crit_vals, *_ = _tuple_result(adfuller, _clean(y))
    is_stationary = bool(p_value < alpha)
    table = result_table({
        "ADF statistic": f"{stat:.4f}",
        "p-value": f"{p_value:.4f}",
        "lags used": lags,
        "observations": n_obs,
        **_crit_rows(crit_vals),
        "conclusion": "stationary" if is_stationary else "non-stationary",
    })
    if verbose:
        print_table("Augmented Dickey-Fuller test", table)
    return {
        "test_statistic": float(stat),
        "p_value": float(p_value),
        "lags": int(lags),
        "n_obs": int(n_obs),
        "critical_values": dict(crit_vals),
        "is_stationary": is_stationary,
        "table": table,
    }


def kpss_test(y, alpha: float = 0.05, regression: str = "c", verbose: bool = False) -> dict:
    """
    KPSS test. H0: stationary (the opposite of ADF).

    ``regression`` is 'c' (level stationarity) or 'ct' (trend stationarity).
    statsmodels interpolates p-values from a table bounded to [0.01, 0.10]; the
    returned p-value is clipped to that range when the statistic falls outside.

    Returns
    -------
    dict with test_statistic, p_value, lags, critical_values, is_stationary, table.
    """
    from statsmodels.tools.sm_exceptions import InterpolationWarning
    from statsmodels.tsa.stattools import kpss

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InterpolationWarning)
        stat, p_value, lags, crit_vals = _tuple_result(
            kpss, _clean(y), regression=regression, nlags="auto"
        )

    is_stationary = bool(p_value > alpha)
    table = result_table({
        "KPSS statistic": f"{stat:.4f}",
        "p-value": f"{p_value:.4f}",
        "lags used": lags,
        **_crit_rows(crit_vals),
        "conclusion": "stationary" if is_stationary else "non-stationary",
    })
    if verbose:
        print_table("KPSS test", table)
    return {
        "test_statistic": float(stat),
        "p_value": float(p_value),
        "lags": int(lags),
        "critical_values": dict(crit_vals),
        "is_stationary": is_stationary,
        "table": table,
    }


def pp_test(y, alpha: float = 0.05, verbose: bool = False) -> dict:
    """
    Phillips-Perron test. H0: unit root (non-stationary).

    Returns
    -------
    dict with test_statistic, p_value, lags, critical_values, is_stationary, table.
    """
    from arch.unitroot import PhillipsPerron

    pp = PhillipsPerron(_clean(y))
    is_stationary = bool(pp.pvalue < alpha)
    table = result_table({
        "PP statistic": f"{pp.stat:.4f}",
        "p-value": f"{pp.pvalue:.4f}",
        "lags used": pp.lags,
        **_crit_rows(pp.critical_values),
        "conclusion": "stationary" if is_stationary else "non-stationary",
    })
    if verbose:
        print_table("Phillips-Perron test", table)
    return {
        "test_statistic": float(pp.stat),
        "p_value": float(pp.pvalue),
        "lags": int(pp.lags),
        "critical_values": dict(pp.critical_values),
        "is_stationary": is_stationary,
        "table": table,
    }
