"""
Backtest engine.

Execution model
---------------
The signal computed from bar t's close becomes the position held over bar t+1,
so each bar earns ``position_t * (close_t / close_{t-1} - 1)``. Signals are
never applied to the bar they were computed on, which prevents look-ahead.
Costs of ``cost_bps + slippage_bps`` are charged on every unit of position
change (a flip from -1 to +1 pays twice).
"""

import itertools
import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd

from ..core.constants import DEFAULT_RISK_FREE_RATE
from ..core.validation import require_columns
from ..portfolio.metrics import performance_metrics


def simulate(close: pd.Series, signals: pd.Series, cost_rate: float,
             initial_capital: float = 1.0) -> pd.DataFrame:
    """
    Turn target positions into per-bar returns and an equity curve.

    Parameters
    ----------
    close     : close prices
    signals   : target position computed at each bar's close (aligned to close)
    cost_rate : cost per unit of position change, as a fraction (10 bps = 0.001)

    Returns
    -------
    DataFrame with close, signal, position, trade, price_return, gross_return,
    cost, net_return, equity, drawdown.
    """
    df = pd.DataFrame({"close": close, "signal": signals})
    df["position"] = df["signal"].shift(1).fillna(0.0)
    df["trade"] = df["position"].diff().abs().fillna(df["position"].abs())
    df["price_return"] = df["close"].pct_change().fillna(0.0)
    df["gross_return"] = df["position"] * df["price_return"]
    df["cost"] = df["trade"] * cost_rate
    df["net_return"] = df["gross_return"] - df["cost"]
    df["equity"] = initial_capital * (1 + df["net_return"]).cumprod()
    peak = df["equity"].cummax()
    df["drawdown"] = (df["equity"] - peak) / peak
    return df


class Backtest:
    """
    Backtest of a signal-generating strategy on OHLCV data.

    Parameters
    ----------
    data            : OHLCV DataFrame (needs a 'close' column)
    strategy        : callable ``(data, params) -> pd.Series`` of target positions
    params          : parameters passed to the strategy
    initial_capital : starting equity
    cost_bps        : commission per unit of position change, in basis points
    slippage_bps    : slippage per unit of position change, in basis points
    risk_free_rate  : annualized rate used in Sharpe/Sortino
    freq            : bar frequency: 'daily', 'weekly', 'monthly'
    allow_short     : if False, negative signals are clipped to 0

    Example
    -------
    bt = Backtest(ohlcv, MACrossStrategy, params={'fast': 20, 'slow': 50})
    bt.run()
    bt.summary()
    fig = bt.plot()
    """

    def __init__(
        self,
        data: pd.DataFrame,
        strategy: Callable[[pd.DataFrame, dict], pd.Series],
        params: dict | None = None,
        initial_capital: float = 10_000.0,
        cost_bps: float = 10.0,
        slippage_bps: float = 5.0,
        risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
        freq: str = "daily",
        allow_short: bool = True,
    ):
        require_columns(data, ["close"], "data")
        self.data = data.copy()
        self.strategy = strategy
        self.params = dict(params or {})
        self.initial_capital = initial_capital
        self.cost_bps = cost_bps
        self.slippage_bps = slippage_bps
        self.risk_free_rate = risk_free_rate
        self.freq = freq
        self.allow_short = allow_short

        self._results: pd.DataFrame | None = None
        self._metrics: dict | None = None

    @property
    def cost_rate(self) -> float:
        """Total cost per unit of position change, as a fraction."""
        return (self.cost_bps + self.slippage_bps) / 10_000

    def _signals(self, data: pd.DataFrame, params: dict) -> pd.Series:
        signals = self.strategy(data, params)
        if not isinstance(signals, pd.Series):
            raise TypeError("Strategy must return a pd.Series of target positions.")
        signals = signals.reindex(data.index).fillna(0.0).astype(float)
        return signals.clip(lower=0.0) if not self.allow_short else signals

    def _simulate(self, data: pd.DataFrame, params: dict) -> pd.DataFrame:
        return simulate(data["close"], self._signals(data, params), self.cost_rate,
                        self.initial_capital)

    # ── Run ─────────────────────────────────────────────────────────────────────

    def run(self) -> pd.DataFrame:
        """Run the backtest over the full history and return the per-bar results."""
        self._results = self._simulate(self.data, self.params)
        self._metrics = performance_metrics(
            self._results["net_return"], self.risk_free_rate, self.freq
        )
        return self._results

    def summary(self, verbose: bool = True) -> pd.DataFrame:
        """Formatted metrics table (printed when ``verbose``)."""
        table = _format_metrics(self.metrics)
        if verbose:
            print(table.to_string())
        return table

    def plot(self, benchmark: pd.Series | None = None):
        """Equity curve, drawdown, positions and returns (matplotlib Figure)."""
        from ..plots.backtest import plot_backtest

        return plot_backtest(self, benchmark=benchmark)

    # ── Walk-forward ────────────────────────────────────────────────────────────

    def walk_forward(
        self,
        train_periods: int,
        test_periods: int,
        param_grid: dict[str, list] | None = None,
        objective: str = "sharpe_ratio",
    ) -> pd.DataFrame:
        """
        Rolling out-of-sample evaluation.

        For each fold the data is split into a training window followed by a test
        window, and the window advances by ``test_periods``.

        - With ``param_grid`` the parameters maximizing ``objective`` (a key of
          ``performance_metrics``) on the training window are chosen per fold.
          Otherwise ``self.params`` is used throughout.
        - Signals for the test window are computed with the training window as
          history, so indicators are warmed up and the first test bar holds the
          position decided at the last training bar.

        Returns
        -------
        DataFrame of out-of-sample bars with columns net_return, position, fold.
        ``attrs['params']`` lists the parameters used in each fold.
        """
        if train_periods < 1 or test_periods < 1:
            raise ValueError("train_periods and test_periods must be positive.")

        data = self.data
        folds, fold_params = [], []
        start, fold = 0, 0
        while start + train_periods + test_periods <= len(data):
            train = data.iloc[start:start + train_periods]
            window = data.iloc[start:start + train_periods + test_periods]

            params = self._optimize(train, param_grid, objective) if param_grid else self.params
            sim = self._simulate(window, params).iloc[train_periods:]
            folds.append(pd.DataFrame({
                "net_return": sim["net_return"],
                "position": sim["position"],
                "fold": fold,
            }))
            fold_params.append(params)
            start += test_periods
            fold += 1

        if not folds:
            warnings.warn("walk_forward produced no folds: data is shorter than "
                          "train_periods + test_periods.", RuntimeWarning, stacklevel=2)
            return pd.DataFrame(columns=["net_return", "position", "fold"])

        oos = pd.concat(folds)
        oos.attrs["params"] = fold_params
        return oos

    def _optimize(self, train: pd.DataFrame, param_grid: dict, objective: str) -> dict:
        names = list(param_grid)
        best_params, best_score = None, -np.inf
        for values in itertools.product(*(param_grid[n] for n in names)):
            params = {**self.params, **dict(zip(names, values))}
            sim = self._simulate(train, params)
            metrics = performance_metrics(sim["net_return"], self.risk_free_rate, self.freq)
            if objective not in metrics:
                raise ValueError(f"Unknown objective '{objective}'.")
            score = metrics[objective]
            if np.isfinite(score) and score > best_score:
                best_params, best_score = params, score
        return best_params if best_params is not None else dict(self.params)

    # ── Accessors ───────────────────────────────────────────────────────────────

    @property
    def metrics(self) -> dict:
        if self._metrics is None:
            raise RuntimeError("Call run() first.")
        return self._metrics

    @property
    def results(self) -> pd.DataFrame:
        if self._results is None:
            raise RuntimeError("Call run() first.")
        return self._results


_METRIC_FORMATS = {
    "total_return": ("Total Return", "{:.2%}"),
    "ann_return": ("Ann. Return", "{:.2%}"),
    "ann_volatility": ("Ann. Volatility", "{:.2%}"),
    "sharpe_ratio": ("Sharpe Ratio", "{:.3f}"),
    "sortino_ratio": ("Sortino Ratio", "{:.3f}"),
    "calmar_ratio": ("Calmar Ratio", "{:.3f}"),
    "max_drawdown": ("Max Drawdown", "{:.2%}"),
    "win_rate": ("Win Rate", "{:.2%}"),
    "avg_win": ("Avg Win (per bar)", "{:.4f}"),
    "avg_loss": ("Avg Loss (per bar)", "{:.4f}"),
    "profit_factor": ("Profit Factor", "{:.3f}"),
    "var_95": ("VaR 95%", "{:.4f}"),
    "cvar_95": ("CVaR 95%", "{:.4f}"),
    "n_periods": ("N Periods", "{:.0f}"),
}


def _format_metrics(metrics: dict) -> pd.DataFrame:
    rows = []
    for key, value in metrics.items():
        label, fmt = _METRIC_FORMATS.get(key, (key, "{:.4f}"))
        ok = value is not None and not (isinstance(value, float) and np.isnan(value))
        rows.append({"Metric": label, "Value": fmt.format(value) if ok else "N/A"})
    return pd.DataFrame(rows).set_index("Metric")
