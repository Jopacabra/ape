"""
Leading-order vacuum radiation (N_0) for the formation-time ordered shells. See claude_docs/tauf_vacuum_shower.md.

    dN_0 / (dx dk_perp^2) = alpha_s(k_perp^2) / (2 pi) * P(x) / k_perp^2,      x = omega / E

Channels:
  "g"   gluon emission. q -> q g over the full range of x. For g -> g g the emitted gluon is by definition the softer one
        (x < 1/2), so the two halves of the symmetric kernel are folded together.
  "qq"  g -> q qbar, per flavour. x belongs to one of the two quarks, over the full range.

jet.tauf.N0_SOFT: P(x) = 2 C_R / x for gluon emission, the soft limit that N_1 has, over the same range of x as N_1. There is no g -> q qbar then
(config.py): its P(x) stays finite for x -> 0, so it vanishes at the order in x that the soft limit keeps.
"""
import numpy as np

import config
from coupling import alpha_s

CA, CF, TR = 3.0, 4.0 / 3.0, 0.5

FLAVOURS = (1, 2, 3)  # of g -> q qbar. Pythia's showers get the same ones (pythia.make_hard_pythia): one side alone would leave a gap or a double count at the seam
MASSES = {1: 0.33, 2: 0.33, 3: 0.5, 21: 0.0}  # Pythia's m0


KT_FLOOR = config.constants.N0_KT_FLOOR  # [GeV] Lowest allowed infrared cutoff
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
    if config.jet.tauf.N0_SOFT:
        return np.where(x < 0.5, 2.0 * CA, 0.0) if is_gluon else np.full(np.shape(x), 2.0 * CF)
    if is_gluon:
        return np.where(x < 0.5, 2.0 * CA * (1.0 - x * (1.0 - x)) ** 2 / np.maximum(1.0 - x, 0.5), 0.0)
    return CF * (1.0 + (1.0 - x) ** 2)


def x_kernel_bound(is_gluon, channel="g"):
    """Upper bound of x_kernel, for rejection sampling."""
    return TR if channel == "qq" else (2.0 * CA * 1.125 if is_gluon else 2.0 * CF)
