"""Granger causality."""

import numpy as np
import pandas as pd


def granger_causality_test(data, max_lags: int = 10, alpha: float = 0.05,
                           verbose: bool = False) -> dict:
    """
    Granger causality test: does the second column help predict the first?

    Parameters
    ----------
    data     : DataFrame or 2D array with two columns ``[y, x]``; H0 is that
               ``x`` does not Granger-cause ``y``
    max_lags : test every lag from 1 to max_lags
    alpha    : significance level

    Returns
    -------
    dict with:
        all_pvalues : {lag: SSR F-test p-value} for every lag tested
        best_lag    : lag with the smallest p-value
        p_value     : p-value at best_lag
        is_causal   : p_value < alpha

    Notes
    -----
    Picking the minimum p-value over several lags inflates the false-positive
    rate. Prefer choosing the lag beforehand (e.g. by information criterion) and
    reading ``all_pvalues[lag]``.
    """
    from statsmodels.tsa.stattools import grangercausalitytests

    values = data.to_numpy() if isinstance(data, pd.DataFrame) else np.asarray(data)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("data must have exactly two columns: [y, x].")

    results = grangercausalitytests(values, maxlag=max_lags)
    all_pvalues = {lag: float(res[0]["ssr_ftest"][1]) for lag, res in results.items()}
    best_lag = min(all_pvalues, key=all_pvalues.get)
    p_value = all_pvalues[best_lag]
    is_causal = bool(p_value < alpha)

    if verbose:
        verdict = "Granger-causal" if is_causal else "not Granger-causal"
        print(f"Granger causality: best lag={best_lag}  p-value={p_value:.4f}  -> {verdict}")
    return {"all_pvalues": all_pvalues, "best_lag": best_lag, "p_value": p_value,
            "is_causal": is_causal}
