"""Cointegration tests."""


def cointegration_test(y1, y2, alpha: float = 0.05, verbose: bool = False) -> dict:
    """
    Engle-Granger two-step cointegration test. H0: no cointegration.

    Returns
    -------
    dict with test_statistic, p_value, critical_values ({'1%', '5%', '10%'})
    and cointegrated (bool).
    """
    from statsmodels.tsa.stattools import coint

    stat, p_value, crit = coint(y1, y2)
    result = {
        "test_statistic": float(stat),
        "p_value": float(p_value),
        "critical_values": {"1%": float(crit[0]), "5%": float(crit[1]), "10%": float(crit[2])},
        "cointegrated": bool(p_value < alpha),
    }
    if verbose:
        verdict = "cointegrated" if result["cointegrated"] else "not cointegrated"
        print(f"Engle-Granger: statistic={stat:.4f}  p-value={p_value:.4f}  -> {verdict} "
              f"at the {alpha:.0%} level")
    return result
