"""Monte Carlo pricing under geometric Brownian motion."""

import numpy as np

from ..core.validation import check_option_type, check_positive


def monte_carlo_pricing(
    S,
    K,
    T,
    r,
    sigma,
    n_simulations: int,
    option_type: str,
    antithetic: bool = True,
    return_ci: bool = False,
    seed: int | None = None,
):
    """
    European option price by Monte Carlo simulation of the terminal GBM price.

    Parameters
    ----------
    S, K, T, r, sigma : scalar market and contract inputs
    n_simulations     : number of simulated paths. With ``antithetic=True`` the
                        paths come in (Z, -Z) pairs, so an odd count is rounded
                        up to the next even number.
    option_type       : 'call' or 'put'
    antithetic        : use antithetic variates (default: True)
    return_ci         : also return a 95% confidence interval
    seed              : random seed

    Returns
    -------
    float, or (price, ci_lower, ci_upper) if ``return_ci``.

    Notes
    -----
    With antithetic variates the two payoffs of a pair are not independent, so
    the standard error is computed from the pair averages, which are i.i.d.
    """
    check_option_type(option_type)
    check_positive(S=S, K=K, T=T, sigma=sigma)
    if n_simulations < 2:
        raise ValueError("n_simulations must be at least 2.")

    rng = np.random.default_rng(seed)
    drift = (r - 0.5 * sigma**2) * T
    diffusion = sigma * np.sqrt(T)

    def payoff(z):
        terminal = S * np.exp(drift + diffusion * z)
        if option_type == "call":
            return np.maximum(terminal - K, 0.0)
        return np.maximum(K - terminal, 0.0)

    if antithetic:
        z = rng.standard_normal(-(-n_simulations // 2))  # ceil(n / 2) pairs
        samples = 0.5 * (payoff(z) + payoff(-z))
    else:
        samples = payoff(rng.standard_normal(n_simulations))

    discount = np.exp(-r * T)
    price = float(discount * samples.mean())

    if not return_ci:
        return price

    half_width = float(1.96 * discount * samples.std(ddof=1) / np.sqrt(len(samples)))
    return price, price - half_width, price + half_width
