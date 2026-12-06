import numpy as np
import pytest

from stratoquant.pricing import (
    binomial_tree_pricing,
    black_scholes_price,
    bs_price_surface,
    heston_price,
    heston_price_surface,
    monte_carlo_pricing,
)

S, K, T, R, SIGMA = 100.0, 100.0, 1.0, 0.05, 0.2
BS_CALL = 10.450583572185565  # textbook value


def test_black_scholes_reference_value():
    assert black_scholes_price(S, K, T, R, SIGMA, "call") == pytest.approx(BS_CALL, abs=1e-10)


def test_black_scholes_scalar_returns_float():
    assert isinstance(black_scholes_price(S, K, T, R, SIGMA, "call"), float)


@pytest.mark.parametrize("strike", [80.0, 100.0, 125.0])
def test_put_call_parity(strike):
    call = black_scholes_price(S, strike, T, R, SIGMA, "call")
    put = black_scholes_price(S, strike, T, R, SIGMA, "put")
    assert call - put == pytest.approx(S - strike * np.exp(-R * T), abs=1e-10)


def test_vectorized_over_strikes():
    strikes = np.linspace(80, 120, 41)
    prices = black_scholes_price(S, strikes, T, R, SIGMA, "call")
    assert prices.shape == (41,)
    assert np.all(np.diff(prices) < 0)  # call price decreases in strike


def test_expired_option_is_intrinsic():
    assert black_scholes_price(110, 100, 0.0, R, SIGMA, "call") == 10.0
    assert black_scholes_price(90, 100, 0.0, R, SIGMA, "put") == 10.0


@pytest.mark.parametrize("bad", [{"option_type": "c"}, {"sigma": -0.1}, {"S": 0.0}])
def test_invalid_inputs_raise(bad):
    args = {"S": S, "K": K, "T": T, "r": R, "sigma": SIGMA, "option_type": "call", **bad}
    with pytest.raises(ValueError):
        black_scholes_price(**args)


def test_price_surface_layout():
    df = bs_price_surface(S, [90, 100, 110], [0.5, 1.0], R, SIGMA, "call")
    assert df.shape == (3, 2)
    assert df.loc[100.0, 1.0] == pytest.approx(BS_CALL)


def test_binomial_converges_to_black_scholes():
    assert binomial_tree_pricing(S, K, T, R, SIGMA, 1000, "call") == pytest.approx(BS_CALL, abs=0.01)


def test_binomial_rejects_bad_steps():
    with pytest.raises(ValueError):
        binomial_tree_pricing(S, K, T, R, SIGMA, 0, "call")


def test_monte_carlo_ci_covers_black_scholes():
    price, lo, hi = monte_carlo_pricing(S, K, T, R, SIGMA, 200_000, "call",
                                        return_ci=True, seed=3)
    assert lo < BS_CALL < hi
    assert all(isinstance(x, float) for x in (price, lo, hi))


def test_monte_carlo_is_reproducible():
    a = monte_carlo_pricing(S, K, T, R, SIGMA, 10_001, "put", seed=11)
    b = monte_carlo_pricing(S, K, T, R, SIGMA, 10_001, "put", seed=11)
    assert a == b


def test_antithetic_ci_is_tighter_than_plain():
    _, lo_a, hi_a = monte_carlo_pricing(S, K, T, R, SIGMA, 50_000, "call", antithetic=True,
                                        return_ci=True, seed=1)
    _, lo_p, hi_p = monte_carlo_pricing(S, K, T, R, SIGMA, 50_000, "call", antithetic=False,
                                        return_ci=True, seed=1)
    assert hi_a - lo_a < hi_p - lo_p


def test_heston_reduces_to_black_scholes_with_tiny_vol_of_vol():
    price = heston_price(S, K, T, R, v0=0.04, kappa=2.0, theta=0.04, sigma=1e-3, rho=-0.7,
                         option_type="call")
    assert price == pytest.approx(BS_CALL, abs=2e-3)


@pytest.mark.parametrize("strike,maturity", [(90, 0.25), (100, 1.0), (120, 5.0), (100, 10.0)])
def test_heston_put_call_parity(strike, maturity):
    params = dict(v0=0.04, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7)
    call = heston_price(S, strike, maturity, R, option_type="call", **params)
    put = heston_price(S, strike, maturity, R, option_type="put", **params)
    assert call - put == pytest.approx(S - strike * np.exp(-R * maturity), abs=1e-8)
    assert call > max(S - strike * np.exp(-R * maturity), 0)


def test_heston_negative_rho_creates_skew():
    """With rho < 0 low strikes carry higher implied vol than high strikes."""
    from stratoquant.volatility import implied_volatility

    params = dict(v0=0.04, kappa=3.0, theta=0.05, sigma=0.5, rho=-0.8)  # Feller holds
    ivs = [
        implied_volatility(heston_price(S, k, T, R, option_type="call", **params), S, k, T, R)
        for k in (85, 100, 115)
    ]
    assert ivs[0] > ivs[1] > ivs[2]


def test_heston_feller_warning():
    with pytest.warns(RuntimeWarning, match="Feller"):
        heston_price(S, K, T, R, 0.04, 0.5, 0.04, 1.0, -0.5, "call")


def test_heston_surface_shape():
    df = heston_price_surface(S, [95, 105], [0.5, 1.0], R, 0.04, 2.0, 0.04, 0.3, -0.7, "call")
    assert df.shape == (2, 2)
