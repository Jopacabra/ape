"""
Formation-time bookkeeping shared by Pythia's FSR veto (pythia.ApeUserHooks) and the vacuum fill of the radiation shells
(plasma_interaction.ShellAccumulator). See claude_docs/tauf_vacuum_shower.md.

Both sides of the seam must use this IDENTICAL criterion (formation_point + proper_time against tau0, same birth points,
same c1), or the seam double-counts or leaves a gap.
"""
import math
from functools import lru_cache

import numpy as np

HBARC = 0.1973269804  # GeV fm, as in plasma_interaction


def formation_point(birth, p_b, p_c, c1=1.0):
    """
    Spacetime point where the branching a -> b c forms: x_birth^mu + 2 c1 hbar c p_a^mu / Q^2.

    p_a = p_b + p_c and Q^2 = p_a^2 come from the daughters' lab-frame four-momenta AFTER the branching, not from the
    shower's evolution variables. The time component is c1 tau_f with tau_f = 2 E / Q^2 = 2 E x (1 - x) / k_perp^2.

    birth: (t, x, y, z) [fm] of parton a. p_b, p_c: (E, px, py, pz) [GeV]. Returns (t, x, y, z) [fm].
    """
    E, px, py, pz = (b + c for b, c in zip(p_b, p_c))
    Q2 = max(E * E - px * px - py * py - pz * pz, 1e-12)
    a = 2.0 * c1 * HBARC / Q2
    return birth[0] + a * E, birth[1] + a * px, birth[2] + a * py, birth[3] + a * pz


def proper_time(point):
    """Longitudinal proper time sqrt(t^2 - z^2) [fm], the medium's clock, of a point (t, x, y, z)."""
    return math.sqrt(max((point[0] - point[3]) * (point[0] + point[3]), 0.0))


@lru_cache(maxsize=1024)
def _critical_excess(p_abs, pz_hat, birth, tau0, c1):
    """
    The energy excess d = E_pair - p_abs at which a branching forms exactly at tau0, for seam_kt2_max. It depends only on the
    parton, not on the daughters, so it is remembered for the many calls per parton.
    """
    t_b, z_b = birth[0], birth[3]
    lo, hi = math.log(1e-12 * p_abs), math.log(10.0 * p_abs)  # ln d: late at lo, early at hi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        d = math.exp(mid)
        a = 2.0 * c1 * HBARC / (d * (2.0 * p_abs + d))
        t, z = t_b + a * (p_abs + d), z_b + a * p_abs * pz_hat
        if (t - z) * (t + z) > tau0 * tau0:
            lo = mid
        else:
            hi = mid
    return math.exp(lo)


def seam_kt2_max(omega, p_abs, pz_hat, birth, tau0, c1=1.0, m_b=0.0, m_c=0.0):
    """
    The seam as an upper limit on k_perp^2: an emission forms after tau0, and so belongs to the shells, if k_perp^2 is
    below the returned value. Exact inverse of formation_point + proper_time for a branching of a parton with momentum
    p_abs * p_hat into daughters b (|p| = omega, mass m_b) and c (the rest, mass m_c). Vectorized over omega.
    Returns 0 where every emission is early, and inf where every emission is late.

    The formation point depends on the branching only through the pair's energy p_abs + d. It moves forward along p_hat,
    to larger proper time, as d falls. So there is one critical d per parton, found here by bisection, and then
    |p - k|^2 + m_c^2 = (p_abs + d - E_b)^2 gives the critical k_z and k_perp for any omega.
    """
    omega = np.asarray(omega, dtype=float)
    if proper_time(birth) > tau0:
        return np.full(omega.shape, np.inf)
    d = _critical_excess(p_abs, pz_hat, tuple(birth), tau0, c1)
    E_b = np.sqrt(omega ** 2 + m_b ** 2)
    kz = (E_b - d) + (omega ** 2 + m_c ** 2 - (d - E_b) ** 2) / (2.0 * p_abs)  # late if k_z is larger than this
    early = (kz >= omega) | (p_abs + d - E_b < m_c)  # second case: not even enough energy for the masses
    return np.where(early, 0.0, np.where(kz <= 0.0, np.inf, (omega - kz) * (omega + kz)))
