import matplotlib

matplotlib.use("Agg")  # headless backend for plot tests; must precede pyplot import

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import stratoquant as sq  # noqa: E402


@pytest.fixture
def ohlcv() -> pd.DataFrame:
    return sq.simulate_prices(S0=100, sigma=0.25, n_days=400, seed=7)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    import matplotlib.pyplot as plt

    plt.close("all")
