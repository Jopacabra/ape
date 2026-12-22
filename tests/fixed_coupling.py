"""
A constant coupling, for the tests that compare with closed forms or with results at a fixed coupling. The model itself has no such option.
"""
import contextlib
import os
import sys
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
import coupling  # noqa: E402


@contextlib.contextmanager
def fixed_coupling(alpha):
    """Every vertex and the Debye mass have the coupling alpha, at all scales."""
    constant = lambda value: np.full(np.shape(value), alpha)[()]  # noqa: E731
    with mock.patch.multiple(coupling, emission=constant, exchange=constant, debye=constant, freezing_scale=lambda: np.inf,
                             exchange_squared=lambda q2: (constant(q2) ** 2, 0.0 * constant(q2))), \
            mock.patch.object(config.constants, "ALPHA_MAX", alpha):
        yield
