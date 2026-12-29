r"""
First-order-in-opacity spectrum of medium-induced gluons, with sub-eikonal flow corrections (https://arxiv.org/abs/2406.14628).

For one step [z0, z0 + dz] of path, spectrum() returns

    dN / (dx d^2k) = 1 / (x (2 pi)^2) * [A0 + A1 cos(phi) + A2 cos(2 phi)],

without the Casimir factor and the density of scattering centres (see plasma_interaction.aniso_rad_dist). phi is the angle between k and
u_perp. There are four terms, T1 (the GLV bracket and its flow correction) to T4. Their integral over the momentum transfer q is

    int d^2q alpha_s^2(q^2) / (q^2 + mu^2)^2 * [...],   |q| < q_max,   and over z within the step in closed form.

All quantities are in powers of GeV, and E, z and u_perp are given in the frame where the fluid has no velocity along the
parton (u_z = 0).

Coupling (coupling.py)
----------------------
The spectrum has three powers of alpha_s. Two belong to the exchanged gluon and depend on its momentum transfer: alpha_ex^2(q^2), inside the q
integral. The third belongs to the emission. A gluon that is emitted before the scattering has l = k - q at its emission, not k. With
H = k / k^2 (emission with k) and C = l / l^2 (emission with l, then scattered), at u = 0,

    T1 = 4 [alpha_em(l^2) C^2 - sqrt(alpha_em(k^2) alpha_em(l^2)) C.H] (1 - cos),       T2 - T4 ~ H^2: alpha_em(k^2).

The scale of C^2 is not a choice: this is a gluon of the vacuum spectrum N_0 at l, moved to k by an elastic scattering. The interference is one: an
amplitude sqrt(alpha_em) for each emission. T1 and T2 contain the derivative d sigma / dq^2, which also acts on alpha_ex^2. T3 and T4 are derived for
the poles of the Gyulassy-Wang potential, and there alpha_ex^2(q^2) is a prescription: it multiplies the integrand and is not differentiated.

T1
--
The LPM phase of T1 is l^2 z / (2 x E) with l = k - q. It does not depend on the angle between k and l, so with l instead of q
as the integration variable, the angle can be integrated first. With D = q^2 + mu^2 = a - b cos(angle),

    a = k^2 + l^2 + mu^2,   b = 2 k l,   m = k^2 - l^2 - mu^2,   s = d ln(alpha_ex^2) / d(q^2),
    W_n = int d(angle) alpha_ex^2 / D^n,   V_n = int d(angle) alpha_ex^2 / D^n (s - 2 / D)     over the angles with |k - l| < q_max,

what is left is one integral over l for each harmonic. With alpha_l = alpha_em(l^2) and g = sqrt(alpha_em(k^2) alpha_em(l^2)),

    A0 = int dl 2 / (k^2 l) [2 k^2 alpha_l W_2 - g (a W_2 - W_1)] Z(l)
    A1 = u_perp / (x E) int dl 4 / l {alpha_l [-(a W_2 - W_1) / k - h (m V_2 + V_1)]
                                      + g [l^2 W_2 / k + h / (2 k^2) (a m V_2 + (a - m) V_1 - V_0)]} Z(l),      h = (2 k^2 - l^2) / (4 k)
    Z(l) = int dz [1 - cos(l^2 z / (2 x E))].

The W_n and V_n are integrated in an angle in which 1 / D is a cosine (_angular_integrals): in closed form over the q where the exchange is frozen,
numerically over the rest. They depend on k but not on x or z, so they are computed once per k. The integrand peaks at l = k with width mu (q = 0).

T2 - T4
-------
Their phase is k^2 z / (2 x E), so the integrals over q and z factorize. Those over q depend on neither x nor k. They are 1D integrals, with the angle of q
in closed form.
"""
import math
from functools import lru_cache

import numpy as np
from scipy.special import ellipe, ellipk

import coupling

N_NODES = (48, 72, 24)  # Gauss-Legendre nodes in the three segments of the l integral, see _t1_nodes
# Phase between neighbouring nodes from which the cosine fades out, and from which it is dropped. The l integral of a cosine
# that the nodes do not resolve is negligible, but a sum over such nodes is not.
PHASE_FADE = (1.6, 3.1)
N_ANGLE = 8  # nodes of the angular integrals of T1, over the angles where the exchange runs
_SINC = [(-1) ** n * math.pi ** (2 * n) / math.factorial(2 * n + 1) for n in range(10)]  # sin(pi r) / (pi r) in powers of r^2
_BLOCK = 128  # Points (x, k_perp) done at a time in T1. Keeps the arrays in the processor's cache; no effect on the result.


####################
# Kinematic limits #
####################
def cut_energy(E, u_perp):
    """
    p . u = E / sqrt(1 - u_perp^2), the parton's energy in the fluid's rest frame. The limits on q, k_perp and x are not part of
    the derivation. Those on k_perp and x are set by this energy, so that they do not depend on the frame. The one on q is an
    argument, because the elastic scattering has to have the same one: plasma_interaction.momentum_transfer_cutoff. Phases and
    amplitudes contain E.
    """
    return E / np.sqrt(1.0 - np.asarray(u_perp, dtype=float) ** 2)


def kinematic_domain(x, E, mu, u_perp):
    """
    Allowed range of x and k_perp. This is the only place where it is defined. If E already is p . u, pass u_perp = 0.

    Returns x_min, x_max, k_perp_min, k_perp_max^2, and whether there is an allowed k_perp at this x. There is one at some x only
    if p . u > 2 sqrt(2) mu. Broadcasts over all arguments, and returns plain numbers if all of them are.
    """
    x, mu = np.asarray(x, dtype=float), np.asarray(mu, dtype=float)
    E_cut = cut_energy(np.asarray(E, dtype=float), u_perp)
    x_min = np.sqrt(2.0) * mu / E_cut  # from k_perp_min < k_perp_max, tighter than the plasmon frequency mu / 2
    x_max = 1.0 - x_min
    kperp_max_sq = np.maximum(np.minimum(x, 1.0 - x) ** 2 * E_cut ** 2 - mu ** 2, mu ** 2)
    kperp_min = mu * np.ones_like(kperp_max_sq)
    valid = (E_cut > mu) & (x > x_min) & (x < x_max) & (kperp_max_sq > mu ** 2)
    if np.ndim(valid) == 0:
        return float(x_min), float(x_max), float(kperp_min), float(kperp_max_sq), bool(valid)
    return x_min, x_max, kperp_min, kperp_max_sq, valid


@lru_cache
def _gauss_legendre(n):
    return np.polynomial.legendre.leggauss(n)


######
# T1 #
######
def _angular_integrals(k, l, mu, q_max):
    """
    W_1, W_2, V_0, V_1, V_2 (see above). The angles with |k - l| < q_max are |angle| < acos(cos_lim), or all of them.

    With tan(t / 2) = sqrt((a + b) / (a - b)) tan(angle / 2), d(angle) / D = dt / r and 1 / D = (a + b cos(t)) / r^2, r^2 = a^2 - b^2. The peak of
    1 / D^n at q = 0 is gone, and Gauss-Legendre in t needs few nodes.

    q rises with t. The integrals are split at t_freeze, where q is the freezing scale: s jumps there, and nodes across the jump would give an error that
    is a sawtooth in l. Below, the coupling is constant and the integrals are closed forms. Above, they are numerical.
    """
    a, b = k ** 2 + l ** 2 + mu ** 2, 2.0 * k * l
    minus, plus = (k - l) ** 2 + mu ** 2, (k + l) ** 2 + mu ** 2  # a - b and a + b
    r2 = minus * plus

    def t_at(q):
        cos_lim = np.clip((k ** 2 + l ** 2 - q ** 2) / b, -1.0, 1.0)
        return 2.0 * np.arctan2(np.sqrt(plus * (1.0 - cos_lim)), np.sqrt(minus * (1.0 + cos_lim)))
    q_freeze = coupling.freezing_scale()
    t_freeze = t_at(min(q_freeze, q_max))

    # Constant coupling: 1 / D^n is a polynomial in cos(t)
    sin, cos = np.sin(t_freeze), np.cos(t_freeze)
    half = 2.0 / np.sqrt(r2) * coupling.exchange(0.0) ** 2
    W1 = half * t_freeze
    W2 = half * (a * t_freeze + b * sin) / r2
    W3 = half * ((a * a + 0.5 * b * b) * t_freeze + (2.0 * a + 0.5 * b * cos) * b * sin) / r2 ** 2
    frozen = W1, W2, -2.0 * W1, -2.0 * W2, -2.0 * W3
    if q_max <= q_freeze:
        return frozen

    half_range = 0.5 * (t_at(q_max) - t_freeze)
    jacobian = 2.0 * half_range / np.sqrt(r2)  # 2: even in the angle
    t, w = _gauss_legendre(N_ANGLE)
    inv_D = (a[..., None] + b[..., None] * np.cos(t_freeze[..., None] + half_range[..., None] * (t + 1.0))) / r2[..., None]
    q2 = np.maximum(1.0 / inv_D - mu ** 2, 1e-12)
    weight, slope = coupling.exchange_squared(q2)
    weight *= w
    s = slope / q2
    s -= 2.0 * inv_D
    s *= weight
    W1 = weight.sum(axis=-1)
    weight *= inv_D
    V1 = s.sum(axis=-1)
    V2 = np.einsum("...i,...i->...", s, inv_D)
    s /= inv_D
    return tuple(f + jacobian * v for f, v in zip(frozen, (W1, weight.sum(axis=-1), s.sum(axis=-1), V1, V2)))


def _t1_nodes(k, mu, q_max, n_nodes):
    """
    Nodes l for each k, their weights, and the weighted integrands of A0 and of A1 x E / u_perp, all (n_k, n_l).

    Gauss-Legendre in t = asinh((l - k) / mu), which resolves the peak at l = k, in three segments: up to the peak, from the peak
    on, and the rest. They end at the peak and where the limit q < q_max starts to cut the angle, l = |q_max - k|.
    """
    k = np.asarray(k, dtype=float)
    lo, cut, hi = np.maximum(k - q_max, 0.0), np.abs(q_max - k), k + q_max
    below = cut < k
    k = k[:, None]
    nodes, weights = [], []
    for start, end, n in ((np.where(below, cut, lo), k[:, 0], n_nodes[0]), (k[:, 0], np.where(below, hi, cut), n_nodes[1]),
                          (np.where(below, lo, cut), np.where(below, cut, hi), n_nodes[2])):
        t, w = _gauss_legendre(n)
        a, b = np.arcsinh((start[:, None] - k) / mu), np.arcsinh((end[:, None] - k) / mu)
        t = 0.5 * (a + b) + 0.5 * (b - a) * t
        e = np.exp(t)
        nodes.append(k + 0.5 * mu * (e - 1.0 / e))  # k + mu sinh(t)
        weights.append(0.25 * mu * (b - a) * w * (e + 1.0 / e))  # 0.5 (b - a) w mu cosh(t)
    l, w = np.maximum(np.concatenate(nodes, axis=1), 1e-12), np.concatenate(weights, axis=1)

    W1, W2, V0, V1, V2 = _angular_integrals(k, l, mu, q_max)
    a, m, h = k ** 2 + l ** 2 + mu ** 2, k ** 2 - l ** 2 - mu ** 2, (2.0 * k ** 2 - l ** 2) / (4.0 * k)
    alpha_l = coupling.emission(l ** 2)
    g = np.sqrt(coupling.emission(k ** 2) * alpha_l)
    f0 = 2.0 * w / (k ** 2 * l) * (2.0 * k ** 2 * alpha_l * W2 - g * (a * W2 - W1))
    f1 = 4.0 * w / l * (g * (l ** 2 * W2 / k + h / (2.0 * k ** 2) * (a * m * V2 + (a - m) * V1 - V0))
                        - alpha_l * ((a * W2 - W1) / k + h * (m * V2 + V1)))
    return l, w, f0, f1


def _sinc_series(r, r_max, out, work):
    """
    sin(pi r) / (pi r) for |r| <= r_max <= 1/2, up to rounding, by its Taylor series. Much faster than np.sin on arrays. Writes to
    `out`, and uses `work` (same shape as r).
    """
    n = next((n for n, c in enumerate(_SINC) if abs(c) * r_max ** (2 * n) < 1e-17), len(_SINC))  # first negligible term
    s = np.multiply(r, r, out=work)
    out.fill(_SINC[n - 1])
    for c in _SINC[:n - 1][::-1]:
        out *= s
        out += c
    return out


def _cos_average(phase_rate, z0, dz, work=None):
    """
    Average of cos(phase_rate z) over the step: cos(phase_rate (z0 + dz/2)) sinc(phase_rate dz/2), for phase_rate, dz >= 0.

    work: array of shape (4, *phase_rate.shape) for the fast version for large arrays, equal up to rounding. The result is in
    work[0]. Reusing it saves the time to allocate memory.
    """
    if work is None:
        return np.cos(phase_rate * (z0 + 0.5 * dz)) * np.sinc(phase_rate * dz / (2.0 * np.pi))
    cos, r, sin, tmp = work

    np.multiply(phase_rate, (z0 + 0.5 * dz) / (2.0 * np.pi), out=r)
    r -= np.rint(r, out=tmp)
    _sinc_series(r, 0.5, cos, tmp)
    cos *= r
    cos *= cos
    cos *= -2.0 * np.pi ** 2
    cos += 1.0  # cos(2 pi r) = 1 - 2 sin^2(pi r), and sin^2(pi r) has period 1

    t_scale = dz / (2.0 * np.pi)
    t_max = float(phase_rate.max(initial=0.0)) * t_scale
    np.multiply(phase_rate, t_scale, out=r)
    if t_max <= 0.5:
        cos *= _sinc_series(r, t_max, sin, tmp)
        return cos
    t = np.maximum(r, 1e-300)
    n = np.rint(t)
    np.subtract(t, n, out=r)
    cos *= _sinc_series(r, 0.5, sin, tmp)
    cos *= r
    cos *= 1.0 - 4.0 * (0.5 * n - np.floor(0.5 * n))  # sin(pi t) = (-1)^n sin(pi (t - n))
    cos /= t
    return cos


def t1_harmonics(x, k_perp, ix, ik, E, mu, u_perp, z0, dz, q_max, n_nodes=N_NODES):
    """A0 and A1 of T1 at the points (x[ix], k_perp[ik]). Fastest if points with similar x are next to each other."""
    l, w, f0, f1 = _t1_nodes(k_perp, mu, q_max, n_nodes)
    ik = np.asarray(ik)
    rate = 1.0 / (2.0 * np.asarray(x, dtype=float)[ix] * E)  # phase = l^2 z * rate
    z = z0 + 0.5 * dz
    l2, dl2 = l ** 2, 2.0 * l * w  # phase, and phase between neighbouring nodes, over rate z
    faded = dl2.max(axis=1)[ik] * rate * z > PHASE_FADE[0]
    cos0, cos1 = np.empty(len(ik)), np.empty(len(ik))  # integrals of the cosine term
    work = np.empty((5, _BLOCK, l.shape[1]))
    for start in range(0, len(ik), _BLOCK):
        b = slice(start, start + _BLOCK)
        i, r = ik[b], rate[b, None]
        buf = work[:, :len(i)]
        phase_rate = np.take(l2, i, axis=0, out=buf[4], mode="clip")
        phase_rate *= r
        cos = _cos_average(phase_rate, z0, dz, buf[:4])
        if faded[b].any():
            spacing = np.take(dl2, i, axis=0, out=buf[4], mode="clip")
            spacing *= r * z
            j = np.nonzero(spacing > PHASE_FADE[0])
            s = np.maximum((PHASE_FADE[1] - spacing[j]) / (PHASE_FADE[1] - PHASE_FADE[0]), 0.0)
            cos[j] *= s * s * (3.0 - 2.0 * s)
        for f, out in ((f0, cos0), (f1, cos1)):
            out[b] = np.einsum("ij,ij->i", np.take(f, i, axis=0, out=buf[4], mode="clip"), cos)
    A0 = dz * (f0.sum(axis=1)[ik] - cos0)
    A1 = dz * (f1.sum(axis=1)[ik] - cos1) * u_perp * 2.0 * rate
    return A0, A1


###########
# T2 - T4 #
###########
def _q_integrals(mu, u_perp, q_max, n_nodes=24):
    """
    int d^2q alpha_ex^2(q^2) / (q^2 + mu^2)^2 [...] of T2, T3 and T4. The angle of q is integrated in terms of elliptic integrals, |q| with
    Gauss-Legendre in asinh(q / mu), split where the coupling freezes.
    """
    t, w = _gauss_legendre(n_nodes)
    edges = np.arcsinh(np.array([0.0, min(coupling.freezing_scale(), q_max), q_max]) / mu)
    half = 0.5 * np.diff(edges)[:, None]
    s = (edges[:-1, None] + half * (t + 1.0)).ravel()
    q = mu * np.sinh(s)
    w = (half * w).ravel() * mu * np.cosh(s) * q  # q dq
    Q, M, U = q ** 2, mu ** 2, u_perp ** 2
    B = Q + M
    alpha2, slope = coupling.exchange_squared(Q)
    w = w * alpha2
    t2 = 2.0 * np.pi * np.dot(w, (4.0 - 2.0 * Q / B + slope) / B ** 2)
    ell_e, ell_k = ellipe(Q * U / B), ellipk(Q * U / B)
    P = 4.0 * (4.0 * Q ** 2 * (1.0 - U) + Q * M * (1.0 + 4.0 * U) - 3.0 * M ** 2)
    t3 = np.dot(w, np.sqrt(B) * (P * ell_e / (Q * (1.0 - U) + M) - 8.0 * (Q - M) * ell_k) / B ** 3)
    t4 = 4.0 * np.dot(w, ell_e / (np.sqrt(B) * (Q * (1.0 - U) + M)))
    return t2, t3, t4


def t234_harmonics(x, k_perp, E, mu, u_perp, z0, dz, q_max):
    """A0 (T3 + T4), A1 (T2) and A2 (T4). x and k_perp broadcast against each other."""
    x, k_perp = np.asarray(x, dtype=float), np.asarray(k_perp, dtype=float)
    t2, t3, t4 = _q_integrals(mu, u_perp, q_max)

    kk, uu = k_perp ** 2, u_perp ** 2
    rate = kk / (2.0 * x * E)
    cos = dz * (1.0 - _cos_average(rate, z0, dz))
    sin = dz * np.sin(rate * (z0 + 0.5 * dz)) * np.sinc(rate * dz / (2.0 * np.pi))
    A0 = (0.5 * t3 + (1.0 - 0.5 * uu) * t4) * sin / (x * E * kk)  # kk (1 - uu) + (k.u)^2, (k.u)^2 = kk uu (1 + cos 2 phi) / 2
    A1 = t2 * cos * u_perp / (x * E * k_perp)
    A2 = 0.5 * uu * t4 * sin / (x * E * kk)
    alpha_k = coupling.emission(kk)
    return alpha_k * A0, alpha_k * A1, alpha_k * A2


############
# Spectrum #
############
def spectrum(x, k_perp, phi, E, mu, u_perp, z0, dz, q_max, t234=True):
    """
    Spectrum of one step on the grid of k_perp [GeV], phi and x, shape (n_k, n_phi, n_x), with the coupling alpha_em alpha_ex^2 (see above) and
    without the Casimir factor and the density of the medium. Zero outside the kinematic limits.

    E [GeV], u_perp: energy of the parton and transverse velocity of the fluid, in the frame with u_z = 0
    z0, dz [1/GeV]: start of the step since the parton's birth, and its length, in the same frame
    q_max [GeV]: upper limit of the momentum transfer |q| transverse to the parton, which is the same in the lab
    t234: include the sub-eikonal terms T2 - T4. Without them, T1 still has its own sub-eikonal flow part, A1.
    """
    x, k_perp, phi = (np.asarray(v, dtype=float) for v in (x, k_perp, phi))
    _, _, kperp_min, kperp_max_sq, valid = kinematic_domain(x[None, :], E, mu, u_perp)
    valid = valid & (k_perp[:, None] > kperp_min) & (k_perp[:, None] ** 2 < kperp_max_sq)
    A = np.zeros((3, len(k_perp), len(x)))
    if valid.any():
        rows = np.flatnonzero(valid.any(axis=1))
        ix, ik = np.nonzero(valid[rows].T)
        points = np.zeros((3, len(ik)))
        points[:2] = t1_harmonics(x, k_perp[rows], ix, ik, E, mu, u_perp, z0, dz, q_max)
        if t234:
            points += t234_harmonics(x[ix], k_perp[rows][ik], E, mu, u_perp, z0, dz, q_max)
        A[:, rows[ik], ix] = points / (x[ix] * (2.0 * np.pi) ** 2)
    harmonics = np.stack([np.ones_like(phi), np.cos(phi), np.cos(2.0 * phi)], axis=1)
    return harmonics @ A.transpose(1, 0, 2)  # one small product per k_perp. A single large one would start BLAS threads.
