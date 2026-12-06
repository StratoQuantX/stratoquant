"""
stratoquant.calibration
=======================
Fitting models to market data.

- ``heston`` : Heston parameters from a grid of option prices
- ``garch``  : GARCH / EGARCH / GJR-GARCH by maximum likelihood (requires ``arch``)
"""

from .garch import fit_garch
from .heston import calibrate_heston

__all__ = ["calibrate_heston", "fit_garch"]
