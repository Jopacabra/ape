r"""
The strong coupling. One running coupling for every process, with the scale of each vertex:

emission(k^2)    a gluon with k_perp is emitted: vacuum radiation N_0, and the emission vertex of the medium-induced radiation N_1.
                 Frozen below jet.tauf.N0_KT_MIN, the infrared cutoff of N_0, which has no gluons there. In N_1 a gluon that is then scattered
                 can have less.
exchange(q^2)    each of the two vertices of a gluon exchanged with a scattering centre, momentum transfer q^2 = -t: min(alpha_s(q^2), ALPHA_MAX).
                 The same in N_1 and in the elastic scattering, because it is the same scattering.
debye(T)         in the Debye mass: exchange at the scale (2 pi T)^2 of the thermal partons.

ALPHA_MAX is the free parameter of the medium (config.constants, fitted by coupling_fit/). The normalization is not free:
global_constants.ALPHA_S is "two_loop", alpha_s(M_Z) = 0.118, the world average, or "one_loop", 0.1365, the default of Pythia's final-state shower. Pythia's final-state
shower gets the same (pythia.make_hard_pythia). There is no option for a fixed coupling; the tests that need one replace these functions (tests/fixed_coupling.py).
Why these scales: claude_docs/running_coupling.md.

config is read at every use, so that ALPHA_MAX can be changed between events.
"""
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

import config

M_Z, M_C, M_B = 91.188, 1.5, 4.8  # [GeV] with thresholds at m_c and m_b, as in Pythia
_LOG_B, _LOG_C = 2.0 * np.log(M_B), 2.0 * np.log(M_C)


class OneLoop:
    """1 / alpha_s = c_n + b_n ln(Q^2). b_n falls with every threshold, so it is the lowest of the three lines everywhere. Pole at 0.33 GeV."""
    alpha_mz, loops = 0.1365, 1  # Pythia's final-state shower (TimeShower defaults), its tune to LEP
    q_min = 0.35  # [GeV] Just above the pole: alpha_s = 13 there. Only used where something else limits alpha_s

    def __init__(self):
        self.b5, self.b4, self.b3 = ((33.0 - 2.0 * n) / (12.0 * np.pi) for n in (5, 4, 3))
        self.c5 = 1.0 / self.alpha_mz - self.b5 * 2.0 * np.log(M_Z)
        self.c4 = self.c5 + (self.b5 - self.b4) * _LOG_B
        self.c3 = self.c4 + (self.b4 - self.b3) * _LOG_C

    def alpha(self, log_Q2):
        return 1.0 / np.minimum(np.minimum(self.c5 + self.b5 * log_Q2, self.c4 + self.b4 * log_Q2), self.c3 + self.b3 * log_Q2)

    def slope(self, log_Q2):
        """d ln(alpha_s) / d ln(Q^2)"""
        b = self.b5 + (self.b4 - self.b5) * (log_Q2 < _LOG_B) + (self.b3 - self.b4) * (log_Q2 < _LOG_C)
        return -b * self.alpha(log_Q2)


class TwoLoop:
    """
    alpha_s = A_n / x (1 - r_n ln(x) / x), x = ln(Q^2 / Lambda_n^2): the expansion that Pythia uses with alphaSorder = 2, so that the two are the same at the seam.
    Continuous at the thresholds. Pole at Lambda_3 = 0.38 GeV; the expansion is not reliable close to it.
    """
    alpha_mz, loops = 0.118, 2  # World average
    q_min = 0.45  # [GeV] alpha_s = 16 there. Only used where something else limits alpha_s

    def __init__(self):
        self.A = np.array([12.0 * np.pi / (33.0 - 2.0 * n) for n in (3, 4, 5)])
        self.r = np.array([6.0 * (153.0 - 19.0 * n) / (33.0 - 2.0 * n) ** 2 for n in (3, 4, 5)])
        self.log_L2 = np.zeros(3)
        log_z = 2.0 * np.log(M_Z)
        self.log_L2[2] = self._log_lambda2(log_z, 2, self.alpha_mz)
        self.log_L2[1] = self._log_lambda2(_LOG_B, 1, self._value(_LOG_B, 2))
        self.log_L2[0] = self._log_lambda2(_LOG_C, 0, self._value(_LOG_C, 1))

    def _value(self, log_Q2, i, log_L2=None):
        x = log_Q2 - (self.log_L2[i] if log_L2 is None else log_L2)
        return self.A[i] / x * (1.0 - self.r[i] * np.log(x) / x)

    def _log_lambda2(self, log_Q2, i, alpha):
        """ln(Lambda^2) that gives alpha at Q^2. alpha_s rises with Lambda."""
        return brentq(lambda log_L2: self._value(log_Q2, i, log_L2) - alpha, log_Q2 - 40.0, log_Q2 - 1.0, xtol=1e-14, rtol=1e-14)

    @staticmethod
    def _index(log_Q2):
        return (np.asarray(log_Q2) > _LOG_C).astype(int) + (np.asarray(log_Q2) > _LOG_B)

    def alpha(self, log_Q2):
        return self._value(log_Q2, self._index(log_Q2))

    def slope(self, log_Q2):
        """d ln(alpha_s) / d ln(Q^2)"""
        i = self._index(log_Q2)
        x = log_Q2 - self.log_L2[i]
        log_x = np.log(x)
        return -(1.0 + self.r[i] * (1.0 - 2.0 * log_x) / x) / (x - self.r[i] * log_x)


RUNNING = {"one_loop": OneLoop, "two_loop": TwoLoop}[config.constants.ALPHA_S]()  # Fixed at import: vacuum_shower.py tabulates it


def alpha_s(Q2):
    """alpha_s(Q^2 [GeV^2]). It diverges at Q = 0.33 GeV (one loop) or 0.38 GeV (two loops)."""
    return RUNNING.alpha(np.log(np.asarray(Q2, dtype=float)))


def emission(k2):
    """alpha_s(k_perp^2) of the emission vertex, frozen below N0_KT_MIN."""
    return alpha_s(np.maximum(k2, config.jet.tauf.N0_KT_MIN ** 2))


def exchange(q2):
    """alpha_s(q^2) of one vertex of the exchanged gluon, frozen at ALPHA_MAX."""
    return np.minimum(RUNNING.alpha(np.log(np.maximum(q2, RUNNING.q_min ** 2))), config.constants.ALPHA_MAX)


def exchange_squared(q2):
    """exchange(q^2)^2, and its logarithmic slope d ln(exchange^2) / d ln(q^2), which is zero where the coupling is frozen."""
    log_q2 = np.log(np.maximum(q2, RUNNING.q_min ** 2))
    alpha, alpha_max = RUNNING.alpha(log_q2), config.constants.ALPHA_MAX
    return np.minimum(alpha, alpha_max) ** 2, np.where(alpha < alpha_max, 2.0 * RUNNING.slope(log_q2), 0.0)


def freezing_scale():
    """Momentum transfer |q| [GeV] below which exchange is constant, equal to ALPHA_MAX."""
    return _freezing_scale(config.constants.ALPHA_MAX, RUNNING)


@lru_cache(maxsize=256)
def _freezing_scale(alpha_max, running):
    lo, hi = 2.0 * np.log(running.q_min), 100.0
    if running.alpha(lo) <= alpha_max:
        return running.q_min
    if running.alpha(hi) >= alpha_max:
        raise ValueError(f"ALPHA_MAX = {alpha_max} is below alpha_s at every scale.")
    return float(np.exp(0.5 * brentq(lambda log_q2: running.alpha(log_q2) - alpha_max, lo, hi, xtol=1e-14, rtol=1e-14)))


def debye(T):
    """The coupling in the Debye mass at temperature T [GeV], a number. Remembered, because every step asks for it many times at the same T."""
    return _debye(float(T), config.constants.ALPHA_MAX, RUNNING)


@lru_cache(maxsize=256)
def _debye(T, alpha_max, running):  # alpha_max and running only identify the result
    return float(exchange((2.0 * np.pi * T) ** 2))
