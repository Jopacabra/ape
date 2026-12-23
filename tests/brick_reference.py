r"""
The analytic calculations that tests/brick_suite.py compares the shower with. Only complete calculations are used:

n1       the medium-induced spectrum at first order in opacity (T1 + T2 + T3 + T4, fluid at rest), for a fixed emitter, integrated
         over the temperature that a parton sees on its straight path. The kernel is the 2D quadrature over the momentum transfer
         of validate_tauf_glv_brick.py, independent of radiation.py (which only provides T2 - T4, checked in test_radiation.py).
n0       the vacuum spectrum of one emission at leading order, with running coupling and the limits of the shells. Written out
         here again instead of using vacuum_shower.py, except for alpha_s.
elastic  p_perp of a parton after independent small-angle scatterings with the Gyulassy-Wang cross section and the running coupling of the exchange.

Spectra are expected numbers per (k_perp, omega) bin, signed. Needs config: import after APE_CONFIG is set.
"""
import types

import numpy as np

import validate_tauf_glv_brick as glv

HBARC = glv.HBARC


def temperature_steps(history, medium):
    """
    [(z0, z1, T), ...] in fm since the parton's birth, from the history of a parton that crossed the medium undisturbed. Steps with
    equal temperature are joined: the integral over z is exact in each. history: Particle.history, the steps' start points.
    """
    import config
    birth, steps = history[0][0], []
    for a, b in zip(history[:-1], history[1:]):
        tau = np.sqrt(a[0] ** 2 - a[3] ** 2)
        if tau < medium.tau0:
            continue
        T = medium.temp(np.array([tau, a[1], a[2], np.arctanh(a[3] / a[0])])).item()
        if T < config.jet.T_HRG:
            break
        z0, z1 = a[0] - birth, b[0] - birth
        if steps and abs(steps[-1][2] - T) < 1e-9:
            steps[-1] = (steps[-1][0], z1, T)
        else:
            steps.append((z0, z1, T))
    return steps


def n1(k_edges, w_edges, E, pid, steps, n_sub=64, k_min=0.0):
    """N_1 per bin for a parton of energy E, shape (k_perp, omega). For a gluon up to omega = E / 2: the emitted gluon is the softer one. k_perp > max(mu, k_min)."""
    s = glv._import_stack()
    kernel = glv.ExplicitKernel(s)
    grid = types.SimpleNamespace(k_edges=k_edges, w_edges=w_edges, n_kperp=len(k_edges) - 1, n_omega=len(w_edges) - 1)
    CR = 3.0 if pid == 21 else 4.0 / 3.0
    total = 0.0
    for z0, z1, T in steps:
        cumulative = glv.explicit_cumulative(s, kernel, grid, E, T, CR, [z0, z1], n_sub=n_sub, x_end=0.5 if pid == 21 else 1.0, k_min=k_min)
        total = total + cumulative[1] - cumulative[0]
    return total


def n0(k_edges, w_edges, E, pid, kt_min, n=400, soft=False):
    """N_0 per bin for gluon emission off a parton of energy E, from its birth on (no seam) and without a limit from its origin. soft: x P(x) = 2 C_R."""
    from vacuum_shower import alpha_s
    f = (np.arange(n) + 0.5) / n
    lw, lk = np.log(w_edges), np.log(k_edges)
    out = np.zeros((len(k_edges) - 1, len(w_edges) - 1))
    for j in range(out.shape[1]):
        x = np.exp(lw[j] + (lw[j + 1] - lw[j]) * f) / E
        if soft:
            xP = np.where(x < (0.5 if pid == 21 else 1.0 - np.sqrt(2.0) * kt_min / E), 6.0 if pid == 21 else 8.0 / 3.0, 0.0)
        elif pid == 21:  # P(x) / 2 for identical gluons, x and 1 - x folded together: the softer one is the emission
            xP = np.where(x < 0.5, 6.0 * x * ((1 - x) / x + x / (1 - x) + x * (1 - x)), 0.0)
        else:
            xP = np.where(x < 1.0 - np.sqrt(2.0) * kt_min / E, 4.0 / 3.0 * (1 + (1 - x) ** 2), 0.0)
        xP = np.where(x > np.sqrt(2.0) * kt_min / E, xP, 0.0)
        k2_max = (np.minimum(x, 1 - x) * E) ** 2 - kt_min ** 2
        for i in range(out.shape[0]):
            k2 = np.exp(2.0 * (lk[i] + (lk[i + 1] - lk[i]) * f))
            inside = (k2[:, None] > kt_min ** 2) & (k2[:, None] < k2_max)
            density = alpha_s(np.maximum(k2, kt_min ** 2))[:, None] / (2.0 * np.pi) * xP * inside  # per dln(k^2) dln(omega)
            out[i, j] = density.mean() * 2.0 * (lk[i + 1] - lk[i]) * (lw[j + 1] - lw[j])
    return out


def elastic(p_edges, E, pid, steps, n_grid=4096, p_max=51.2):
    """
    Probabilities of p_perp in the bins p_edges [GeV] (p_edges[0] = 0 includes no scattering), the mean p_perp^2 [GeV^2], and the mean
    number of scatterings. Compound Poisson distribution, from the Fourier transform of the kicks on a 2D grid.
    """
    import config
    import coupling
    import plasma_interaction as pi
    axis = (np.arange(n_grid) - n_grid // 2) * 2.0 * p_max / n_grid
    p2 = axis[:, None] ** 2 + axis[None, :] ** 2
    rate, mean_p2, number = np.zeros((n_grid, n_grid)), 0.0, 0.0
    for z0, z1, T in steps:
        mu = pi.mu_DeBye(T=T)
        Q2 = config.jet.elastic.Q_FACTOR * E * mu
        # d(number) / dq^2, with the density of centres weighted by colour: d sigma / dq^2 = 2 pi alpha^2 / D^2
        density = (z1 - z0) / HBARC * pi.scattering_density(T, hard_pid=pid)
        spectrum = lambda q2: 2.0 * np.pi * density * coupling.exchange(q2) ** 2 / (q2 + mu ** 2) ** 2  # noqa: E731, B023
        s = (np.arange(20000) + 0.5) / 20000 * np.arcsinh(Q2 / mu ** 2)  # midpoint rule in asinh(q^2 / mu^2)
        q2, dq2 = mu ** 2 * np.sinh(s), mu ** 2 * np.cosh(s) * s[0] * 2.0
        n = np.sum(spectrum(q2) * dq2)
        kicks = np.where(p2 < Q2, spectrum(p2), 0.0)
        rate += n * kicks / kicks.sum()
        number += n
        mean_p2 += np.sum(q2 * spectrum(q2) * dq2)
    phases = np.fft.fft2(np.fft.ifftshift(rate))
    density = np.fft.fftshift(np.fft.ifft2(np.exp(phases - number)).real)
    probability, _ = np.histogram(np.sqrt(p2), bins=p_edges, weights=density)
    return probability, mean_p2, number
