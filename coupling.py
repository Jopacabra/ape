r"""
The strong coupling. One running coupling, at one loop, for every process, with the scale of each vertex:

emission(k^2)    a gluon with k_perp is emitted: vacuum radiation N_0, and the emission vertex of the medium-induced radiation N_1.
                 Frozen below jet.tauf.N0_KT_MIN, the infrared cutoff of N_0, which has no gluons there. In N_1 a gluon that is then scattered
                 can have less.
exchange(q^2)    each of the two vertices of a gluon exchanged with a scattering centre, momentum transfer q^2 = -t: min(alpha_s(q^2), ALPHA_MAX).
                 The same in N_1 and in the elastic scattering, because it is the same scattering.
debye(T)         in the Debye mass: exchange at the scale (2 pi T)^2 of the thermal partons.

ALPHA_MAX is the free parameter of the medium (config.constants, fitted by coupling_fit/). The normalization is not free: it is that of Pythia's
final-state shower. There is no option for a fixed coupling; the tests that need one replace these functions (tests/fixed_coupling.py).
Why these scales: claude_docs/running_coupling.md.

config is read at every use, so that ALPHA_MAX can be changed between events.
"""
from functools import lru_cache

import numpy as np

import config

# One loop from alpha_s(M_Z), with thresholds at m_c and m_b: Pythia's final-state shower (TimeShower defaults)
ALPHAS_MZ, M_Z, M_C, M_B = 0.1365, 91.188, 1.5, 4.8
_B5, _B4, _B3 = ((33.0 - 2.0 * n) / (12.0 * np.pi) for n in (5, 4, 3))
_LOG_B, _LOG_C = 2.0 * np.log(M_B), 2.0 * np.log(M_C)
# 1 / alpha_s = c_n + b_n ln(Q^2). b_n falls with every threshold, so it is the lowest of the three lines everywhere.
_C5 = 1.0 / ALPHAS_MZ - _B5 * 2.0 * np.log(M_Z)
_C4 = _C5 + (_B5 - _B4) * _LOG_B
_C3 = _C4 + (_B4 - _B3) * _LOG_C
_Q_MIN = 0.35  # [GeV] Just above the pole at 0.33 GeV: alpha_s = 13 there. Only used where something else limits alpha_s


def _inverse(log_Q2):
    return np.minimum(np.minimum(_C5 + _B5 * log_Q2, _C4 + _B4 * log_Q2), _C3 + _B3 * log_Q2)


def alpha_s(Q2):
    """One-loop alpha_s(Q^2 [GeV^2]). It diverges at Q = 0.33 GeV."""
    return 1.0 / _inverse(np.log(np.asarray(Q2, dtype=float)))


def emission(k2):
    """alpha_s(k_perp^2) of the emission vertex, frozen below N0_KT_MIN."""
    return alpha_s(np.maximum(k2, config.jet.tauf.N0_KT_MIN ** 2))


def exchange(q2):
    """alpha_s(q^2) of one vertex of the exchanged gluon, frozen at ALPHA_MAX."""
    log_q2 = np.log(np.maximum(q2, _Q_MIN ** 2))
    return 1.0 / np.maximum(_inverse(log_q2), 1.0 / config.constants.ALPHA_MAX)


def exchange_squared(q2):
    """exchange(q^2)^2, and its logarithmic slope d ln(exchange^2) / d ln(q^2), which is zero where the coupling is frozen."""
    log_q2 = np.log(np.maximum(q2, _Q_MIN ** 2))
    inverse, inverse_min = _inverse(log_q2), 1.0 / config.constants.ALPHA_MAX
    b = _B5 + (_B4 - _B5) * (log_q2 < _LOG_B) + (_B3 - _B4) * (log_q2 < _LOG_C)
    alpha = 1.0 / np.maximum(inverse, inverse_min)
    return alpha * alpha, np.where(inverse > inverse_min, -2.0 * b * alpha, 0.0)


def freezing_scale():
    """Momentum transfer |q| [GeV] below which exchange is constant, equal to ALPHA_MAX."""
    inverse_min = 1.0 / config.constants.ALPHA_MAX
    return float(np.exp(0.5 * max((inverse_min - _C5) / _B5, (inverse_min - _C4) / _B4, (inverse_min - _C3) / _B3, 2.0 * np.log(_Q_MIN))))


def debye(T):
    """The coupling in the Debye mass at temperature T [GeV], a number. Remembered, because every step asks for it many times at the same T."""
    return _debye(float(T), config.constants.ALPHA_MAX)


@lru_cache(maxsize=256)
def _debye(T, alpha_max):  # alpha_max only identifies the result
    return float(exchange((2.0 * np.pi * T) ** 2))
