"""Input validation and array-shape helpers shared across the library."""

from collections.abc import Iterable

import numpy as np
import pandas as pd

OPTION_TYPES = ("call", "put")


def check_option_type(option_type: str) -> None:
    """Raise ValueError unless ``option_type`` is 'call' or 'put'."""
    if option_type not in OPTION_TYPES:
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}.")


def check_positive(**values) -> None:
    """
    Raise ValueError if any named value (scalar or array) is not strictly positive.

    NaNs are ignored so that partially-missing inputs can flow through.

    Example:
        check_positive(S=S, K=K, sigma=sigma)
    """
    for name, value in values.items():
        arr = np.asarray(value, dtype=float)
        if np.any(arr <= 0):
            raise ValueError(f"{name} must be strictly positive.")


def broadcast_inputs(*args) -> list[np.ndarray]:
    """Convert inputs to float arrays and broadcast them to a common shape."""
    return np.broadcast_arrays(*[np.asarray(a, dtype=float) for a in args])


def scalar_or_array(result: np.ndarray, *original_inputs):
    """Return a Python float if every original input was a scalar, else the array."""
    if all(np.ndim(x) == 0 for x in original_inputs):
        return float(np.squeeze(result))
    return result


def require_columns(df: pd.DataFrame, columns: Iterable[str], name: str = "data") -> None:
    """Raise ValueError listing any of ``columns`` missing from ``df``."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")
