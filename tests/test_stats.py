import numpy as np
import pandas as pd
import pytest

from stratoquant.stats import (
    adf_test,
    cointegration_test,
    granger_causality_test,
    jarque_bera_test,
    kpss_test,
    pp_test,
    shapiro_wilk_test,
)


@pytest.fixture
def white_noise(rng):
    return pd.Series(rng.standard_normal(500))


@pytest.fixture
def random_walk(rng):
    return pd.Series(np.cumsum(rng.standard_normal(500)))


@pytest.mark.parametrize("test", [adf_test, pp_test])
def test_unit_root_tests(test, white_noise, random_walk):
    assert test(white_noise)["is_stationary"]
    assert not test(random_walk)["is_stationary"]


def test_kpss(white_noise, random_walk):
    assert kpss_test(white_noise)["is_stationary"]
    result = kpss_test(random_walk)
    assert not result["is_stationary"]
    assert "conclusion" in result["table"].index


def test_tests_return_tables_and_print(white_noise, capsys):
    for test in (adf_test, kpss_test, pp_test):
        assert {"test_statistic", "p_value", "table"} <= set(test(white_noise, verbose=True))
    assert "stationary" in capsys.readouterr().out


def test_cointegration(rng):
    x = np.cumsum(rng.standard_normal(500))
    y = 2 * x + rng.standard_normal(500)
    assert cointegration_test(y, x)["cointegrated"]
    assert not cointegration_test(np.cumsum(rng.standard_normal(500)), x)["cointegrated"]


def test_granger_causality(rng):
    x = rng.standard_normal(600)
    y = np.zeros(600)
    y[1:] = 0.8 * x[:-1] + 0.1 * rng.standard_normal(599)
    result = granger_causality_test(pd.DataFrame({"y": y, "x": x}), max_lags=3)
    assert result["is_causal"]
    assert set(result["all_pvalues"]) == {1, 2, 3}


def test_granger_requires_two_columns(rng):
    with pytest.raises(ValueError):
        granger_causality_test(rng.standard_normal((50, 3)))


def test_normality_tests(rng):
    from scipy.stats import norm

    normal = norm.ppf(np.linspace(0.001, 0.999, 500))  # exactly normal quantiles
    assert jarque_bera_test(normal)["is_normal"]
    assert shapiro_wilk_test(normal)["is_normal"]
    skewed = rng.exponential(size=500)
    assert not jarque_bera_test(skewed)["is_normal"]
    assert not shapiro_wilk_test(skewed)["is_normal"]


def test_jarque_bera_plot_returns_figure(white_noise):
    from matplotlib.figure import Figure

    assert isinstance(jarque_bera_test(white_noise, plot=True)["figure"], Figure)
