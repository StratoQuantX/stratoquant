"""GARCH-family volatility models via the ``arch`` package."""

import warnings

import numpy as np
import pandas as pd

from ..core.constants import TRADING_DAYS_PER_YEAR

MODELS = {"garch": "GARCH", "egarch": "EGARCH", "gjr": "GJR-GARCH"}
RETURN_UNITS = ("auto", "decimal", "percent")

# Below this standard deviation a return series is taken to be in decimals.
# A daily std of 0.1 in decimal terms is 10%, which real assets never show,
# while a std of 0.1 in percent terms is 0.1%, far below any traded asset.
_AUTO_DECIMAL_STD = 0.1


def _persistence(model: str, params: dict) -> float:
    def total(prefix):
        return sum(v for k, v in params.items() if k.startswith(prefix))

    if model == "egarch":
        # EGARCH models log-variance; its persistence is the sum of the betas.
        return total("beta")
    if model == "gjr":
        # With a symmetric innovation distribution the asymmetric term
        # contributes gamma/2 on average.
        return total("alpha") + total("beta") + 0.5 * total("gamma")
    return total("alpha") + total("beta")


def fit_garch(
    returns,
    model: str = "garch",
    p: int = 1,
    q: int = 1,
    dist: str = "normal",
    mean: str = "constant",
    returns_unit: str = "auto",
    verbose: bool = False,
) -> dict:
    """
    Fit a GARCH-family model to a return series by maximum likelihood.

    Parameters
    ----------
    returns      : pd.Series or np.ndarray of returns
    model        : 'garch', 'egarch' or 'gjr'
    p, q         : ARCH and GARCH lag orders
    dist         : 'normal', 'studentst' or 'skewt'
    mean         : 'constant', 'zero' or 'ar'
    returns_unit : 'decimal' (0.015 = 1.5%), 'percent' (1.5 = 1.5%) or 'auto'.
                   ``arch`` optimizes best on percent returns, so decimal input
                   is scaled by 100 internally; outputs are reported in the
                   input's units. 'auto' treats a series with std < 0.1 as decimal.
    verbose      : print a summary

    Returns
    -------
    dict with:
        params         : fitted parameters (in arch's percent units)
        cond_vol       : annualized conditional volatility (decimal)
        cond_vol_raw   : conditional volatility in arch's units (percent)
        residuals      : standardized residuals
        log_likelihood, aic, bic
        persistence    : alpha+beta (GARCH), alpha+beta+gamma/2 (GJR), beta (EGARCH)
        half_life      : periods for a variance shock to halve (inf if persistence >= 1)
        model_summary  : arch summary text
        diagnostics    : Ljung-Box statistics on squared standardized residuals
        fit_object     : the arch result object
    """
    try:
        from arch import arch_model
    except ImportError:
        raise ImportError("fit_garch requires the 'arch' package: pip install arch") from None

    if model not in MODELS:
        raise ValueError(f"model must be one of {list(MODELS)}, got '{model}'.")
    if returns_unit not in RETURN_UNITS:
        raise ValueError(f"returns_unit must be one of {RETURN_UNITS}, got '{returns_unit}'.")

    if isinstance(returns, np.ndarray):
        returns = pd.Series(returns.ravel(), name="returns")
    returns = returns.dropna()

    if returns_unit == "auto":
        returns_unit = "decimal" if returns.std() < _AUTO_DECIMAL_STD else "percent"
    to_percent = 100.0 if returns_unit == "decimal" else 1.0
    scaled = returns * to_percent

    am = arch_model(
        scaled,
        mean=mean,
        vol="EGARCH" if model == "egarch" else "GARCH",
        p=p,
        o=1 if model in ("gjr", "egarch") else 0,
        q=q,
        dist=dist,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = am.fit(disp="off", show_warning=False)

    params = dict(fit.params)
    persistence = _persistence(model, params)
    half_life = np.log(0.5) / np.log(persistence) if 0 < persistence < 1 else np.inf

    cond_vol_raw = fit.conditional_volatility
    cond_vol = cond_vol_raw / 100.0 * np.sqrt(TRADING_DAYS_PER_YEAR)
    std_resid = pd.Series(fit.std_resid, index=scaled.index, name="std_resid")

    diagnostics = {}
    try:
        from statsmodels.stats.diagnostic import acorr_ljungbox

        lags = [5, 10, 20]
        lb = acorr_ljungbox(std_resid.dropna() ** 2, lags=lags, return_df=True)
        for lag in lags:
            diagnostics[f"lb_stat_lag{lag}"] = float(lb.loc[lag, "lb_stat"])
            diagnostics[f"lb_pvalue_lag{lag}"] = float(lb.loc[lag, "lb_pvalue"])
    except ImportError:
        pass

    if verbose:
        print(f"{MODELS[model]}({p},{q})  dist={dist}  mean={mean}")
        print(f"  log-likelihood {fit.loglikelihood:.4f}   AIC {fit.aic:.4f}   BIC {fit.bic:.4f}")
        print(f"  persistence {persistence:.6f}   half-life {half_life:.1f} periods")
        for name, value in params.items():
            print(f"  {name:20s} {value:.6f}")

    return {
        "params": params,
        "cond_vol": cond_vol,
        "cond_vol_raw": cond_vol_raw,
        "residuals": std_resid,
        "log_likelihood": fit.loglikelihood,
        "aic": fit.aic,
        "bic": fit.bic,
        "persistence": persistence,
        "half_life": half_life,
        "model_summary": str(fit.summary()),
        "diagnostics": diagnostics,
        "fit_object": fit,
    }
