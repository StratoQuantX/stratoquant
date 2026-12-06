"""Cox-Ross-Rubinstein binomial tree."""

import numpy as np

from ..core.validation import check_option_type, check_positive


def binomial_tree_pricing(S, K, T, r, sigma, n: int, option_type: str) -> float:
    """
    European option price on a Cox-Ross-Rubinstein tree with ``n`` steps.

    Scalar inputs only. Error versus Black-Scholes shrinks roughly as 1/n.

    Example
    -------
    binomial_tree_pricing(100, 100, 1.0, 0.05, 0.2, n=500, option_type='call')
    """
    check_option_type(option_type)
    check_positive(S=S, K=K, T=T, sigma=sigma)
    if int(n) != n or n < 1:
        raise ValueError(f"n must be a positive integer, got {n}.")
    n = int(n)

    dt = T / n
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    p = (np.exp(r * dt) - d) / (u - d)
    if not 0 < p < 1:
        raise ValueError("Risk-neutral probability outside (0, 1); increase n.")
    discount = np.exp(-r * dt)

    i = np.arange(n + 1)
    terminal = S * u**i * d ** (n - i)
    values = np.maximum(terminal - K, 0) if option_type == "call" else np.maximum(K - terminal, 0)

    for _ in range(n):
        values = discount * (p * values[1:] + (1 - p) * values[:-1])

    return float(values[0])
