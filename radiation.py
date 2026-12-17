r"""
First-order-in-opacity spectrum of medium-induced gluons, with sub-eikonal flow corrections (https://arxiv.org/abs/2406.14628).

For one step [z0, z0 + dz] of path, spectrum() returns

    dN / (dx d^2k) = 1 / (x (2 pi)^2) * [A0 + A1 cos(phi) + A2 cos(2 phi)],

without the coupling, Casimir factor and density (see plasma_interaction.aniso_rad_dist). phi is the angle between k and u_perp.
There are four terms, T1 (the GLV bracket and its flow correction) to T4. Their integral over the momentum transfer q is

    int d^2q / (q^2 + mu^2)^2 * [...],   |q| < q_max,   and over z within the step in closed form.

All quantities are in powers of GeV, and E, z and u_perp are given in the frame where the fluid has no velocity along the
parton (u_z = 0).

T1
--
The LPM phase of T1 is l^2 z / (2 x E) with l = k - q. It does not depend on the angle between k and l, so with l instead of q
as the integration variable, the angle can be integrated in closed form. With D = q^2 + mu^2 = a - b cos(angle),

    a = k^2 + l^2 + mu^2,   b = 2 k l,   m = k^2 - l^2 - mu^2,   J_n = int d(angle) / D^n   over the angles with |k - l| < q_max,

what is left is one integral over l for each harmonic:

    A0 = int dl 2 / (k^2 l) [m J_2 + J_1] Z(l)
    A1 = -u_perp / (x E) int dl 2 / (k^2 l) { 2 k [(k^2 + mu^2) J_2 - J_1] - (2 k^2 - l^2) / (2 k) [m^2 J_3 + 2 m J_2 + J_1] } Z(l)
    Z(l) = int dz [1 - cos(l^2 z / (2 x E))].

The J_n depend on k but not on x or z, so they are computed once per k. The integrand peaks at l = k with width mu (q = 0).

T2 - T4
-------
Their phase is k^2 z / (2 x E), so the integrals over q and z factorize. Those over q are closed forms (T2, T4) or a smooth 1D
integral (T3), and depend on neither x nor k.
"""
import math
from functools import lru_cache

import numpy as np
from scipy.special import ellipe, ellipk, elliprf, elliprj

N_NODES = (32, 48, 16)  # Gauss-Legendre nodes in the three segments of the l integral, see _t1_nodes
# Phase between neighbouring nodes from which the cosine fades out, and from which it is dropped. The l integral of a cosine
# that the nodes do not resolve is negligible, but a sum over such nodes is not.
PHASE_FADE = (1.6, 3.1)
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
    """J_1, J_2, J_3 (see above). The angles with |k - l| < q_max are |angle| < acos(cos_lim), or all of them."""
    a, b = k ** 2 + l ** 2 + mu ** 2, 2.0 * k * l
    minus, plus = (k - l) ** 2 + mu ** 2, (k + l) ** 2 + mu ** 2  # a - b and a + b
    r2 = minus * plus  # a^2 - b^2
    cos_lim = (k ** 2 + l ** 2 - q_max ** 2) / b
    full = cos_lim <= -1.0
    cos_lim = np.clip(cos_lim, -1.0, 1.0)
    edge = np.where(full, 0.0, 2.0 * b * np.sqrt((1.0 - cos_lim) * (1.0 + cos_lim)))  # boundary terms of the recursion
    D_lim = q_max ** 2 + mu ** 2
    half = np.full(full.shape, 0.5 * np.pi)
    cut = ~full
    half[cut] = np.arctan2(np.sqrt((plus * (1.0 - cos_lim))[cut]), np.sqrt((minus * (1.0 + cos_lim))[cut]))
    J1 = 4.0 * half / np.sqrt(r2)
    J2 = (a * J1 + edge / D_lim) / r2
    J3 = (3.0 * a * J2 - J1 + edge / D_lim ** 2) / (2.0 * r2)
    return J1, J2, J3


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

    J1, J2, J3 = _angular_integrals(k, l, mu, q_max)
    m = k ** 2 - l ** 2 - mu ** 2
    pref = 2.0 * w / (k ** 2 * l)
    f0 = pref * (m * J2 + J1)
    f1 = -pref * (2.0 * k * ((k ** 2 + mu ** 2) * J2 - J1)
                  - (2.0 * k ** 2 - l ** 2) / (2.0 * k) * (m ** 2 * J3 + 2.0 * m * J2 + J1))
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
def _ellippi(n, m):
    """Complete elliptic integral of the third kind."""
    return elliprf(0.0, 1.0 - m, 1.0) + n / 3.0 * elliprj(0.0, 1.0 - m, 1.0, 1.0 - n)


def _t2_qint(mu, q_max):
    return np.pi * q_max ** 2 * (3.0 * q_max ** 2 + 4.0 * mu ** 2) / (mu ** 2 * (q_max ** 2 + mu ** 2) ** 2)


def _t3_qint(mu, u_perp, q_max, n_nodes=32):
    """The angle of q is integrated in terms of elliptic integrals, |q| numerically."""
    t, w = _gauss_legendre(n_nodes)
    q = 0.5 * q_max * (t + 1.0)
    Q, M, U = q ** 2, mu ** 2, u_perp ** 2
    B = Q + M
    P = 4.0 * (4.0 * Q ** 2 * (1.0 - U) + Q * M * (1.0 + 4.0 * U) - 3.0 * M ** 2)
    val = np.sqrt(B) * (P * ellipe(Q * U / B) / (Q * (1.0 - U) + M) - 8.0 * (Q - M) * ellipk(Q * U / B)) / B ** 3
    return 0.5 * q_max * np.dot(w, val * q)


def _t4_qint(mu, u_perp, q_max):
    uu, B = u_perp ** 2, q_max ** 2 + mu ** 2
    return 2.0 * np.pi / (mu * np.sqrt(1.0 - uu)) - 4.0 * _ellippi(uu, uu * q_max ** 2 / B) / np.sqrt(B)


def t234_harmonics(x, k_perp, E, mu, u_perp, z0, dz, q_max):
    """A0 (T3 + T4), A1 (T2) and A2 (T4). x and k_perp broadcast against each other."""
    x, k_perp = np.asarray(x, dtype=float), np.asarray(k_perp, dtype=float)
    t2, t3, t4 = _t2_qint(mu, q_max), _t3_qint(mu, u_perp, q_max), _t4_qint(mu, u_perp, q_max)

    kk, uu = k_perp ** 2, u_perp ** 2
    rate = kk / (2.0 * x * E)
    cos = dz * (1.0 - _cos_average(rate, z0, dz))
    sin = dz * np.sin(rate * (z0 + 0.5 * dz)) * np.sinc(rate * dz / (2.0 * np.pi))
    A0 = (0.5 * t3 + (1.0 - 0.5 * uu) * t4) * sin / (x * E * kk)  # kk (1 - uu) + (k.u)^2, (k.u)^2 = kk uu (1 + cos 2 phi) / 2
    A1 = t2 * cos * u_perp / (x * E * k_perp)
    A2 = 0.5 * uu * t4 * sin / (x * E * kk)
    return A0, A1, A2


############
# Spectrum #
############
def spectrum(x, k_perp, phi, E, mu, u_perp, z0, dz, q_max, t234=True):
    """
    Spectrum of one step on the grid of k_perp [GeV], phi and x, shape (n_k, n_phi, n_x). Zero outside the kinematic limits.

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
