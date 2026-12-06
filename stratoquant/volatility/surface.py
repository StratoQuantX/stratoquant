"""
Implied volatility surface: construction, interpolation and arbitrage checks.

Interpolation methods
---------------------
- 'spline' : RectBivariateSpline on total variance w(K, T) = IV^2 * T, with the
             spline order reduced automatically on sparse grids.
- 'svi'    : raw SVI fitted per maturity slice, total variance interpolated
             linearly in T. Falls back to the spline if no slice can be fitted.

Example
-------
    vs = VolSurface(K, T, IV, spot=100, r=0.05)
    vs.get_iv(K=100, T=0.5)
    vs.get_smile(T=0.5)
    vs.get_surface()
    vs.check_arbitrage()
    vs.plot(kind='surface')
"""

import warnings

import numpy as np
import pandas as pd
from scipy.interpolate import RectBivariateSpline

from ..core.constants import CALENDAR_DAYS_PER_YEAR
from .arbitrage import check_butterfly_arbitrage, check_calendar_arbitrage
from .svi import fit_svi_slice, svi_raw

METHODS = ("spline", "svi")
_MIN_SVI_POINTS = 5


def _build_iv_matrix(df: pd.DataFrame, iv_col: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pivot a flat (strike, T, iv) table into a strikes x maturities matrix.

    Gaps are filled per strike by linear interpolation across maturities
    (constant fill when a strike has a single quote).
    """
    pivot = df.pivot_table(index="strike", columns="T", values=iv_col, aggfunc="mean")
    pivot = pivot.dropna(how="all")
    strikes = pivot.index.to_numpy(dtype=float)
    maturities = pivot.columns.to_numpy(dtype=float)
    ivs = pivot.to_numpy(dtype=float, copy=True)

    for i, row in enumerate(ivs):
        mask = np.isfinite(row)
        if mask.sum() == 1:
            ivs[i] = row[mask][0]
        elif mask.sum() >= 2:
            ivs[i] = np.interp(maturities, maturities[mask], row[mask])
    return strikes, maturities, ivs


class VolSurface:
    """
    Implied volatility surface with interpolation and static-arbitrage checks.

    Parameters
    ----------
    strikes    : 1D array of strikes (sorted ascending)
    maturities : 1D array of maturities in years (sorted ascending)
    ivs        : implied vols, shape (n_strikes, n_maturities), decimals
    spot       : spot price
    r          : risk-free rate, used for forwards when ``forward`` is None
    method     : 'spline' (default) or 'svi'
    forward    : optional forward price per maturity. Between and beyond the
                 given maturities the implied carry rate ln(F/S)/T is
                 interpolated linearly (held flat outside the range).

    Example
    -------
    K = np.linspace(90, 110, 5)
    T = np.array([0.25, 0.5, 1.0])
    IV = np.full((5, 3), 0.2)
    vs = VolSurface(K, T, IV, spot=100, r=0.05)
    vs.get_iv(K=100, T=0.5)
    """

    def __init__(
        self,
        strikes,
        maturities,
        ivs,
        spot: float,
        r: float,
        method: str = "spline",
        forward=None,
    ):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got '{method}'.")
        self.strikes = np.asarray(strikes, dtype=float)
        self.maturities = np.asarray(maturities, dtype=float)
        self.ivs = np.asarray(ivs, dtype=float)
        self.spot = float(spot)
        self.r = float(r)
        self.method = method

        expected = (len(self.strikes), len(self.maturities))
        if self.ivs.shape != expected:
            raise ValueError(f"ivs must have shape {expected}, got {self.ivs.shape}.")
        if np.any(self.maturities <= 0):
            raise ValueError("maturities must be positive.")

        if forward is None:
            self._carry_rates = np.full(len(self.maturities), self.r)
        else:
            forward = np.asarray(forward, dtype=float)
            if forward.shape != self.maturities.shape:
                raise ValueError("forward must have one value per maturity.")
            self._carry_rates = np.log(forward / self.spot) / self.maturities

        self.forward = self.forward_price(self.maturities)
        self.log_moneyness = np.log(self.strikes[:, None] / self.forward[None, :])
        self.total_var = self.ivs**2 * self.maturities[None, :]

        self._spline = None
        self._svi_fits: dict[float, dict] = {}
        self._build_interpolators()

    # ── Constructors ────────────────────────────────────────────────────────────

    @classmethod
    def from_chain(
        cls,
        chain: pd.DataFrame,
        spot: float,
        r: float,
        method: str = "spline",
        min_iv: float = 0.001,
        min_volume: int = 0,
    ) -> "VolSurface":
        """
        Build a surface from a flat option table.

        Accepted IV columns: 'implied_volatility' (fetch_option_chain) or
        'implied_vol' (compute_iv_dataframe). Accepted maturity columns:
        'maturity' (years) or 'expiry' (dates, converted with an ACT/365 count
        from today).
        """
        if "implied_volatility" in chain.columns:
            iv_col = "implied_volatility"
        elif "implied_vol" in chain.columns:
            iv_col = "implied_vol"
        else:
            raise ValueError(
                "chain needs an 'implied_volatility' or 'implied_vol' column. "
                "Run compute_iv_dataframe() first when starting from prices."
            )

        df = chain[chain[iv_col] > min_iv].copy()
        if min_volume > 0 and "volume" in df.columns:
            df = df[df["volume"].fillna(0) >= min_volume]

        if "maturity" in df.columns:
            df["T"] = df["maturity"].astype(float)
        elif "expiry" in df.columns:
            today = pd.Timestamp.today().normalize()
            days = (pd.to_datetime(df["expiry"]) - today).dt.days
            df["T"] = days / CALENDAR_DAYS_PER_YEAR
        else:
            raise ValueError("chain needs a 'maturity' or 'expiry' column.")

        df = df[df["T"] > 0]
        if df.empty:
            raise ValueError("No valid options after filtering (check min_iv and maturities).")

        strikes, maturities, ivs = _build_iv_matrix(df, iv_col)
        return cls(strikes, maturities, ivs, spot, r, method=method)

    # ── Forwards ────────────────────────────────────────────────────────────────

    def forward_price(self, T):
        """Forward price for maturity ``T`` (scalar or array), consistent with ``forward``."""
        T = np.asarray(T, dtype=float)
        rate = np.interp(T, self.maturities, self._carry_rates)
        result = self.spot * np.exp(rate * T)
        return float(result) if result.ndim == 0 else result

    # ── Interpolation ───────────────────────────────────────────────────────────

    def _build_interpolators(self) -> None:
        K, T, w = self.strikes, self.maturities, self.total_var

        kx = 3 if len(K) >= 5 else 1
        ky = 3 if len(T) >= 4 else 1
        for orders in ((kx, ky), (1, 1)):
            try:
                self._spline = RectBivariateSpline(K, T, w, kx=orders[0], ky=orders[1])
                break
            except (ValueError, TypeError):
                continue

        if self.method != "svi":
            return

        failed = []
        for j, T_j in enumerate(T):
            k_j = self.log_moneyness[:, j]
            w_j = w[:, j]
            valid = np.isfinite(w_j) & (w_j > 0)
            if valid.sum() < _MIN_SVI_POINTS:
                failed.append(T_j)
                continue
            fit = fit_svi_slice(k_j[valid], w_j[valid])
            if fit["success"]:
                self._svi_fits[float(T_j)] = fit["params"]
            else:
                failed.append(T_j)

        if failed:
            listed = ", ".join(f"{t:.3f}" for t in failed)
            fallback = "" if self._svi_fits else " No slice fitted: using the spline instead."
            warnings.warn(
                f"SVI fit unavailable for maturities [{listed}].{fallback}",
                RuntimeWarning,
                stacklevel=3,
            )

    def _svi_total_variance(self, K: float, T: float) -> float:
        k = np.log(K / self.forward_price(T))
        T_fits = sorted(self._svi_fits)
        if T <= T_fits[0]:
            return float(svi_raw(k, **self._svi_fits[T_fits[0]]))
        if T >= T_fits[-1]:
            return float(svi_raw(k, **self._svi_fits[T_fits[-1]]))
        j = int(np.searchsorted(T_fits, T)) - 1
        T0, T1 = T_fits[j], T_fits[j + 1]
        alpha = (T - T0) / (T1 - T0)
        w0 = float(svi_raw(k, **self._svi_fits[T0]))
        w1 = float(svi_raw(k, **self._svi_fits[T1]))
        return (1 - alpha) * w0 + alpha * w1

    def get_iv(self, K: float, T: float) -> float:
        """
        Interpolated implied volatility at (K, T).

        Outside the quoted strike/maturity range the query is clamped to the
        boundary (flat extrapolation) and a UserWarning is emitted.
        """
        K_lo, K_hi = self.strikes.min(), self.strikes.max()
        T_lo, T_hi = self.maturities.min(), self.maturities.max()
        if not (K_lo <= K <= K_hi and T_lo <= T <= T_hi):
            warnings.warn(
                f"(K={K}, T={T}) is outside the surface range K=[{K_lo}, {K_hi}], "
                f"T=[{T_lo:.4f}, {T_hi:.4f}]; using flat extrapolation from the boundary.",
                UserWarning,
                stacklevel=2,
            )
        K = float(np.clip(K, K_lo, K_hi))
        T = float(np.clip(T, T_lo, T_hi))

        if self.method == "svi" and self._svi_fits:
            w = self._svi_total_variance(K, T)
        elif self._spline is not None:
            w = float(self._spline(K, T)[0, 0])
        else:
            i = int(np.argmin(np.abs(self.strikes - K)))
            j = int(np.argmin(np.abs(self.maturities - T)))
            return float(self.ivs[i, j])
        return float(np.sqrt(max(w, 1e-10) / T))

    def get_smile(self, T: float, K_range: tuple | None = None, n_points: int = 100) -> pd.Series:
        """Interpolated smile at maturity ``T``, indexed by strike."""
        if K_range is None:
            K_range = (self.strikes.min(), self.strikes.max())
        K_arr = np.linspace(K_range[0], K_range[1], n_points)
        ivs = [self.get_iv(K, T) for K in K_arr]
        return pd.Series(ivs, index=K_arr, name=f"T={T:.2f}")

    def get_surface(self, K_grid=None, T_grid=None, n_K: int = 50, n_T: int = 20) -> pd.DataFrame:
        """Interpolated IV grid: index = strikes, columns = maturities."""
        if K_grid is None:
            K_grid = np.linspace(self.strikes.min(), self.strikes.max(), n_K)
        if T_grid is None:
            T_grid = np.linspace(self.maturities.min(), self.maturities.max(), n_T)
        K_grid = np.asarray(K_grid, dtype=float)
        T_grid = np.asarray(T_grid, dtype=float)
        values = np.array([[self.get_iv(K, T) for T in T_grid] for K in K_grid])
        return pd.DataFrame(values, index=K_grid, columns=T_grid)

    # ── Arbitrage ───────────────────────────────────────────────────────────────

    def check_arbitrage(self, verbose: bool = False) -> dict:
        """
        Calendar-spread, butterfly and IV-positivity checks on the quoted grid.

        Returns
        -------
        dict with 'calendar', 'butterfly' (per maturity), 'iv_ok', 'is_clean'.
        """
        calendar = check_calendar_arbitrage(self.maturities, self.total_var)

        butterfly = {}
        for j, T_j in enumerate(self.maturities):
            w_j = self.total_var[:, j]
            valid = np.isfinite(w_j) & (w_j > 0)
            butterfly[float(T_j)] = check_butterfly_arbitrage(
                self.log_moneyness[valid, j], w_j[valid]
            )

        finite = self.ivs[np.isfinite(self.ivs)]
        iv_ok = bool(np.all(finite > 0))
        is_clean = calendar["is_clean"] and iv_ok and all(
            b["is_clean"] for b in butterfly.values()
        )
        report = {"calendar": calendar, "butterfly": butterfly, "iv_ok": iv_ok,
                  "is_clean": is_clean}
        if verbose:
            print(_format_arbitrage_report(report))
        return report

    # ── Plotting (delegates to the plots layer) ─────────────────────────────────

    def plot(self, kind: str = "surface", T_list=None, cmap: str = "RdYlBu_r"):
        """3D surface (``kind='surface'``) or smile slices (``kind='smile'``)."""
        from ..plots.volatility import plot_vol_surface

        return plot_vol_surface(self, kind=kind, T_list=T_list, cmap=cmap)

    def __repr__(self) -> str:
        return (
            f"VolSurface(strikes=[{self.strikes.min():.1f}, {self.strikes.max():.1f}], "
            f"maturities=[{self.maturities.min():.3f}, {self.maturities.max():.3f}], "
            f"spot={self.spot:.2f}, method='{self.method}', shape={self.ivs.shape})"
        )


def _format_arbitrage_report(report: dict) -> str:
    def flag(ok: bool, n: int = 0) -> str:
        return "OK" if ok else f"FAIL ({n} violations)"

    cal = report["calendar"]
    lines = ["=" * 52, "  Arbitrage check", "=" * 52,
             f"  Calendar spread : {flag(cal['is_clean'], len(cal['violations']))}"]
    for T_j, res in report["butterfly"].items():
        if not np.isnan(res["min_density"]):
            lines.append(
                f"  Butterfly T={T_j:.2f} : {flag(res['is_clean'], len(res['violations']))}"
                f"  (min density={res['min_density']:.4f})"
            )
    lines += [
        f"  IV positive     : {'OK' if report['iv_ok'] else 'FAIL'}",
        "=" * 52,
        f"  Overall         : {'clean' if report['is_clean'] else 'arbitrage detected'}",
        "=" * 52,
    ]
    return "\n".join(lines)
