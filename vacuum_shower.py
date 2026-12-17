"""
Leading-order vacuum radiation (N_0) for the formation-time ordered shells. See claude_docs/tauf_vacuum_shower.md.

    dN_0 / (dx dk_perp^2) = alpha_s(k_perp^2) / (2 pi) * P(x) / k_perp^2,      x = omega / E

Channels:
  "g"   gluon emission. q -> q g over the full range of x. For g -> g g the emitted gluon is by definition the softer one
        (x < 1/2), so the two halves of the symmetric kernel are folded together.
  "qq"  g -> q qbar, per flavour. x belongs to one of the two quarks, over the full range.
"""
import numpy as np

CA, CF, TR = 3.0, 4.0 / 3.0, 0.5

# Match Pythia's final-state shower (TimeShower defaults): one-loop running from alpha_s(M_Z), with thresholds at m_c, m_b
ALPHAS_MZ, M_Z, M_C, M_B = 0.1365, 91.188, 1.5, 4.8
FLAVOURS = (1, 2, 3, 4, 5)  # TimeShower:nGluonToQuark = 5
MASSES = {1: 0.33, 2: 0.33, 3: 0.5, 4: 1.5, 5: 4.8, 21: 0.0}  # Pythia's m0


def alpha_s(k2):
    """One-loop alpha_s(k_perp^2 [GeV^2])."""
    k2 = np.asarray(k2, dtype=float)
    b5, b4, b3 = ((33.0 - 2.0 * n) / (12.0 * np.pi) for n in (5, 4, 3))
    inv_b = 1.0 / ALPHAS_MZ + b5 * np.log(M_B ** 2 / M_Z ** 2)
    inv_c = inv_b + b4 * np.log(M_C ** 2 / M_B ** 2)
    return 1.0 / np.where(k2 > M_B ** 2, 1.0 / ALPHAS_MZ + b5 * np.log(k2 / M_Z ** 2),
                          np.where(k2 > M_C ** 2, inv_b + b4 * np.log(k2 / M_B ** 2), inv_c + b3 * np.log(k2 / M_C ** 2)))


KT_FLOOR = 0.4  # [GeV] Lowest allowed infrared cutoff. The one-loop pole is at k_perp = 0.33 GeV.
_LNK2 = np.linspace(2.0 * np.log(KT_FLOOR), np.log(1e8), 6001)
_AS = alpha_s(np.exp(_LNK2))
_ASINT = np.concatenate([[0.0], np.cumsum(0.5 * (_AS[1:] + _AS[:-1]) * np.diff(_LNK2))])


def alpha_s_integral(k2):
    """int alpha_s(k^2) dln(k^2) up to k2, from an arbitrary fixed lower limit: only differences are meaningful."""
    return np.interp(np.log(np.maximum(k2, 1e-30)), _LNK2, _ASINT)


def x_kernel(x, is_gluon, channel="g"):
    """x * P(x): the splitting kernel per unit ln(x)."""
    if channel == "qq":
        return TR * x * (x ** 2 + (1.0 - x) ** 2)
    if is_gluon:
        return np.where(x < 0.5, 2.0 * CA * (1.0 - x * (1.0 - x)) ** 2 / np.maximum(1.0 - x, 0.5), 0.0)
    return CF * (1.0 + (1.0 - x) ** 2)


def x_kernel_bound(is_gluon, channel="g"):
    """Upper bound of x_kernel, for rejection sampling."""
    return TR if channel == "qq" else (2.0 * CA * 1.125 if is_gluon else 2.0 * CF)
