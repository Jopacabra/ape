"""
Formation-time bookkeeping shared by Pythia's FSR veto (pythia.ApeUserHooks) and the vacuum fill of the radiation shells
(plasma_interaction.ShellAccumulator). See claude_docs/tauf_vacuum_shower.md.

Both sides of the seam must use this IDENTICAL criterion (formation_point + proper_time against tau0, same birth points,
same c1), or the seam double-counts or leaves a gap. Pythia uses it with the four-momenta after its branching, the shells with those of
their own recoil (daughters).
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


def _boost(p, frame):
    """The four-vector p = (E, px, py, pz) in the frame that moves with velocity frame. Use -frame to go back."""
    frame = np.asarray(frame, dtype=float)
    gamma = 1.0 / math.sqrt(1.0 - frame @ frame)
    along = p[1:] @ frame
    return np.concatenate([[gamma * (p[0] - along)], p[1:] + (gamma ** 2 / (gamma + 1.0) * along - gamma * p[0]) * frame])


def daughters(p, k, frame, m_b=0.0, m_c=0.0):
    """
    Four-momenta of b and c after a massless parton with momentum p has emitted b, with momentum k and mass m_b. c, with mass m_c, gets
    the rest of the energy in the rest frame of what takes up the recoil (velocity frame), and the direction of p - k there. The same
    recoil as plasma_interaction.medium_recoil, with masses. p and k: (px, py, pz) [GeV].
    """
    p, k = np.asarray(p, dtype=float), np.asarray(k, dtype=float)
    b = np.append(math.sqrt(k @ k + m_b * m_b), k)
    p0, b0 = _boost(np.append(math.sqrt(p @ p), p), frame), _boost(b, frame)
    left, E_c = p0[1:] - b0[1:], max(p0[0] - b0[0], m_c)
    c0 = np.append(E_c, math.sqrt(E_c * E_c - m_c * m_c) / math.sqrt(left @ left) * left)
    return b, _boost(c0, -np.asarray(frame, dtype=float))


@lru_cache(maxsize=1024)
def _critical_deficit(p_abs, p_hat, birth, tau0, c1, frame):
    """
    A pair from a parton with momentum p_abs * p_hat has the energy E0 of the parton in the rest frame of what takes up the recoil,
    and the momentum E0 - d. Returns (d, E0) for the pair that forms exactly at tau0, for seam_kt2_max; d = E0 if all form later.
    It depends only on the parton, not on the daughters, so it is remembered for the many calls per parton.
    """
    gamma = 1.0 / math.sqrt(1.0 - sum(v * v for v in frame))
    E0 = gamma * p_abs * (1.0 - sum(v * n for v, n in zip(frame, p_hat)))
    t_b, z_b = birth[0], birth[3]

    def late(d):
        a = 2.0 * c1 * HBARC / (d * (2.0 * E0 - d))  # 2 c1 hbar c / Q^2
        t = t_b + a * (p_abs * (1.0 - d / E0) + d * gamma)
        z = z_b + a * (p_abs * p_hat[2] * (1.0 - d / E0) + d * gamma * frame[2])
        return (t - z) * (t + z) > tau0 * tau0
    if late(E0):
        return E0, E0
    lo, hi = math.log(1e-12 * E0), math.log(E0)  # ln d: late at lo, early at hi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if late(math.exp(mid)):
            lo = mid
        else:
            hi = mid
    return math.exp(lo), E0


_SPLIT = 1.0 / (1.0 + np.exp(-np.linspace(-14.0, 14.0, 801)))  # energy fractions, dense near 0 and 1


@lru_cache(maxsize=1024)
def _critical_branchings(p_abs, p_hat, birth, tau0, c1, m_b, m_c, frame):
    """
    The branchings that form exactly at tau0, in the frame that takes up the recoil: (ln x, ln k_perp^2) with rising x = |k| / E0,
    and the limit on k_perp^2 for smaller and for larger x, 0 or inf. No arrays, only the limit, if there are none. Remembered like
    _critical_deficit.
    """
    d, E0 = _critical_deficit(p_abs, p_hat, birth, tau0, c1, frame)
    if d == E0:
        return None, None, np.inf, np.inf
    if E0 <= m_b + m_c:
        return None, None, 0.0, 0.0
    Q2 = d * (2.0 * E0 - d)
    E_b = m_b + (E0 - m_b - m_c) * _SPLIT
    E_c = E0 - E_b
    k, c = np.sqrt(E_b ** 2 - m_b ** 2), np.sqrt(E_c ** 2 - m_c ** 2)
    v = (Q2 - m_b ** 2 - m_c ** 2 - 2.0 * (E_b * E_c - k * c)) / (2.0 * k * c)  # 1 - cos of the angle between b and c, in 0 ... 2
    in_range = np.clip(v, 0.0, 2.0)
    left = np.sqrt((k * (1.0 - in_range)) ** 2 + E0 ** 2 - k ** 2) - k * (1.0 - in_range)  # |p - k|, along c
    short = k * left * in_range * (left + E0 - k) / ((left + k + E0) * E0)  # k - k_z, without a difference of large numbers
    kz, kt2 = k - short, short * (2.0 * k - short)
    ok = np.nonzero((v > 0.0) & (v < 2.0) & (kz > 0.0) & (kt2 > 0.0))[0]
    state = lambda i: 0.0 if v[i] <= 0.0 else np.inf  # too massive even at k_perp = 0, or late up to 90 degrees
    if ok.size < 2:
        limit = state(_SPLIT.size // 2)
        return None, None, limit, limit
    return (np.log(k[ok] / E0), np.log(kt2[ok]), state(max(ok[0] - 1, 0)), state(min(ok[-1] + 1, v.size - 1)))


def seam_kt2_max(x, p_abs, p_hat, birth, tau0, c1=1.0, m_b=0.0, m_c=0.0, frame=(0.0, 0.0, 0.0)):
    """
    The seam as an upper limit on k_perp^2: an emission forms after tau0, and so belongs to the shells, if k_perp^2 is
    below the returned value. Inverse of formation_point + proper_time for a branching of a parton with momentum p_abs * p_hat
    into b (mass m_b) and c (the rest, mass m_c), with the recoil of the shells (daughters), taken up by something that moves with
    velocity frame. x = |p_b| / E and k_perp are those in that frame. Vectorized over x. Returns 0 where every emission is early, and
    inf where every emission is late.

    The pair moves along the parton, up to a small tilt by the recoil, which is neglected. Its formation point then depends on the
    branching only through its momentum deficit d, and moves forward to larger proper time as d falls. So there is one critical d
    per parton, found by bisection. It gives the mass of the pair, that the angle between b and c for any energy of b, and that k_perp.
    """
    x = np.asarray(x, dtype=float)
    if proper_time(birth) > tau0:
        return np.full(x.shape, np.inf)
    ln_x, ln_kt2, below, above = _critical_branchings(
        float(p_abs), tuple(float(v) for v in p_hat), tuple(birth), float(tau0), float(c1), float(m_b), float(m_c),
        tuple(float(v) for v in frame))
    if ln_x is None:
        return np.full(x.shape, below)
    ln = np.log(x)
    return np.where(ln < ln_x[0], below, np.where(ln > ln_x[-1], above, np.exp(np.interp(ln, ln_x, ln_kt2))))
