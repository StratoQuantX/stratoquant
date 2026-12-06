"""Greeks checked against finite differences of the Black-Scholes price."""

import numpy as np
import pytest

from stratoquant.pricing import (
    all_greeks,
    black_scholes_price,
    charm,
    delta,
    gamma,
    greeks_surface,
    rho,
    speed,
    theta,
    vanna,
    vega,
    volga,
    zomma,
)

S, T, R, SIGMA = 100.0, 0.75, 0.03, 0.25
STRIKES = [80.0, 100.0, 120.0]
H = 1e-3


def price(option_type, S=S, K=100.0, T=T, r=R, sigma=SIGMA):
    return black_scholes_price(S, K, T, r, sigma, option_type)


def d_dx(f, x, h=H):
    return (f(x + h) - f(x - h)) / (2 * h)


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("K", STRIKES)
class TestAgainstFiniteDifferences:
    def test_delta(self, option_type, K):
        fd = d_dx(lambda s: price(option_type, S=s, K=K), S)
        assert delta(S, K, T, R, SIGMA, option_type) == pytest.approx(fd, rel=1e-5)

    def test_gamma(self, option_type, K):
        fd = d_dx(lambda s: delta(s, K, T, R, SIGMA, option_type), S)
        assert gamma(S, K, T, R, SIGMA) == pytest.approx(fd, rel=1e-5)

    def test_vega(self, option_type, K):
        fd = d_dx(lambda v: price(option_type, K=K, sigma=v), SIGMA) / 100
        assert vega(S, K, T, R, SIGMA) == pytest.approx(fd, rel=1e-5)

    def test_theta(self, option_type, K):
        fd = -d_dx(lambda t: price(option_type, K=K, T=t), T) / 365
        assert theta(S, K, T, R, SIGMA, option_type) == pytest.approx(fd, rel=1e-5)

    def test_rho(self, option_type, K):
        fd = d_dx(lambda r: price(option_type, K=K, r=r), R) / 100
        assert rho(S, K, T, R, SIGMA, option_type) == pytest.approx(fd, rel=1e-5)

    def test_charm(self, option_type, K):
        fd = -d_dx(lambda t: delta(S, K, t, R, SIGMA, option_type), T) / 365
        assert charm(S, K, T, R, SIGMA, option_type) == pytest.approx(fd, rel=1e-4, abs=1e-7)

    def test_vanna(self, option_type, K):
        fd = d_dx(lambda v: delta(S, K, T, R, v, option_type), SIGMA) / 100
        assert vanna(S, K, T, R, SIGMA) == pytest.approx(fd, rel=1e-4, abs=1e-7)

    def test_volga(self, option_type, K):
        # vega is already per 1%; ATM volga is ~0 so allow for finite-difference noise
        fd = d_dx(lambda v: vega(S, K, T, R, v), SIGMA)
        assert volga(S, K, T, R, SIGMA) == pytest.approx(fd, rel=1e-4, abs=1e-6)

    def test_speed(self, option_type, K):
        fd = d_dx(lambda s: gamma(s, K, T, R, SIGMA), S)
        assert speed(S, K, T, R, SIGMA) == pytest.approx(fd, rel=1e-4, abs=1e-7)

    def test_zomma(self, option_type, K):
        fd = d_dx(lambda v: gamma(S, K, T, R, v), SIGMA) / 100
        assert zomma(S, K, T, R, SIGMA) == pytest.approx(fd, rel=1e-4, abs=1e-7)


def test_call_and_put_charm_are_equal_without_dividends():
    assert charm(S, 90, T, R, SIGMA, "call") == pytest.approx(charm(S, 90, T, R, SIGMA, "put"))


def test_expiry_values():
    assert delta(110, 100, 0.0, R, SIGMA, "call") == 1.0
    assert delta(90, 100, 0.0, R, SIGMA, "put") == -1.0
    assert gamma(100, 100, 0.0, R, SIGMA) == 0.0


def test_vectorized_shapes():
    g = all_greeks(S, np.linspace(80, 120, 41), T, R, SIGMA, "call")
    assert all(np.shape(v) == (41,) for v in g.values())
    assert 0 <= g["delta"].min() and g["delta"].max() <= 1


def test_greeks_surface_index():
    df = greeks_surface(S, [90.0, 100.0], [0.5, 1.0], R, SIGMA, "call")
    assert df.loc[(100.0, 1.0), "delta"] == pytest.approx(delta(S, 100, 1.0, R, SIGMA, "call"))
    assert list(df.index.names) == ["K", "T"]
