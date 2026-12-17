"""
Tests for the elastic scattering (COL_MODEL "flow_sampled" and "flow").

A scattering centre is static in the fluid's rest frame: there, the parton's momentum is rotated, with the Gyulassy-Wang
distribution of |q|^2 = -t < min(Q_FACTOR (p.u) mu, 4 (p.u)^2). Everything else follows from the boost. To first order in q / E,
this has to be the kernel of SSV (arXiv:2104.09513, B18) for a single on-shell parton,
    sigma(q)/sigma_0 [1 + a(q) cos(phi)],   a(q) = u_perp q (q^2 - mu^2) / ((1 - u_z) E (q^2 + mu^2)).

Run from the project root (needs user_config.yml, as for the other tests):
    python -m unittest tests.test_elastic_sampler -v
"""
import os
import sys
import unittest

import numpy as np
from scipy import integrate, stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests.test_tauf_radiation import BrickMedium, make_gluon  # noqa: E402

import config  # noqa: E402
import parton_evolution  # noqa: E402
import plasma_interaction as pi  # noqa: E402


def I5(Q, mu):
    return integrate.quad(lambda q: q ** 5 / (q ** 2 + mu ** 2) ** 3, 0.0, Q)[0]


def I3(Q, mu):
    return integrate.quad(lambda q: q ** 3 / (q ** 2 + mu ** 2) ** 2, 0.0, Q)[0]


def scatter(n, E, u, mu, rng, Q_factor=3.0):
    """
    Scatter n partons with momentum E (a number or an array) along z once. Returns q_perp, the component of it along u_perp (which
    has to be along x), the new momenta, and |q|^2.
    """
    u = np.asarray(u, float)
    p = np.zeros((n, 3))
    p[:, 2] = E
    p_rest, q2 = pi.scatter_at_rest(pi.boost_momentum(p, u), mu, rng, Q_factor)
    new = pi.boost_momentum(p_rest, -u)
    return np.hypot(new[:, 0], new[:, 1]), new[:, 0], new, q2


class TestKernel(unittest.TestCase):
    """Properties of single scatterings."""

    def setUp(self):
        self.rng = np.random.default_rng(2024)
        self.mu = 0.6

    def check_mean(self, sample, expected, what=""):
        err = sample.std() / np.sqrt(sample.size)
        self.assertLess(abs(sample.mean() - expected), 5 * err + 1e-12, f"{what} {sample.mean():.6g} +- {err:.2g} vs {expected:.6g}")

    def test_boost(self):
        p = self.rng.normal(size=(50, 3))
        u = np.array([0.3, -0.5, 0.6])
        gamma = 1 / np.sqrt(1 - u @ u)
        E = np.linalg.norm(p, axis=1)
        new = pi.boost_momentum(p, u)
        np.testing.assert_allclose(np.linalg.norm(new, axis=1), gamma * (E - p @ u), rtol=1e-12)
        np.testing.assert_allclose(pi.boost_momentum(new, -u), p, atol=1e-12)
        np.testing.assert_allclose(pi.boost_momentum(p[0], u), new[0], rtol=1e-14)  # a single momentum

    def test_energy_is_conserved_in_the_rest_frame(self):
        """p.u does not change, at any energy."""
        for E in (0.05, 0.5, 2.0, 50.0):
            for u in ((0.0, 0.0, 0.0), (0.6, 0.0, 0.4), (0.5, 0.0, -0.7)):
                new = scatter(1000, E, u, self.mu, self.rng)[2]
                np.testing.assert_allclose(np.linalg.norm(new, axis=1) - new @ np.array(u), E * (1 - u[2]), rtol=1e-10)

    def test_distribution_of_q2(self):
        """Gyulassy-Wang up to the limit, which is 4 (p.u)^2 at low energy. |q|^2 is the momentum transfer."""
        for E in (0.3, 1.0, 20.0):
            p = np.tile([0.0, 0.0, E], (200000, 1))
            new, q2 = pi.scatter_at_rest(p, self.mu, self.rng, 3.0)
            np.testing.assert_allclose(((new - p) ** 2).sum(axis=1), q2, rtol=1e-5, atol=1e-12)
            top = min(3.0 * E * self.mu, 4.0 * E ** 2)
            cdf = lambda x: x / (x + self.mu ** 2) * (top + self.mu ** 2) / top  # noqa: E731, B023
            self.assertGreater(stats.kstest(q2, cdf).pvalue, 1e-3)

    def test_mean_is_covariant_drift(self):
        """<Delta p^mu> = mu^2 M2 / (2 (p.u)^2) [(p.u) u^mu - p^mu] per scattering, without any condition on the energy."""
        n = 400000
        for E in (0.3, 1.0, 5.0, 50.0):
            for ux, uz in ((0.0, 0.0), (0.6, 0.3), (0.5, -0.7)):
                new = scatter(n, E, (ux, 0.0, uz), self.mu, self.rng)[2]
                gamma = 1 / np.sqrt(1 - ux ** 2 - uz ** 2)
                pu = gamma * (1 - uz) * E
                xi = min(3 * pu * self.mu, 4 * pu ** 2) / self.mu ** 2
                per_kick = self.mu ** 2 * (np.log1p(xi) - xi / (1 + xi)) / (2 * pu ** 2) * (1 + xi) / xi
                self.check_mean(np.linalg.norm(new, axis=1) - E, per_kick * (pu * gamma - E), "E")
                self.check_mean(new[:, 0], per_kick * pu * gamma * ux, "x")
                self.check_mean(new[:, 1], 0.0, "y")
                self.check_mean(new[:, 2] - E, per_kick * (pu * gamma * uz - E), "z")

    def test_ssv_kernel_at_high_energy(self):
        """<cos(phi)> = a(q) / 2 in bins of q_perp: soft kicks lean against the flow, and hard kicks along it."""
        E, ux, uz, mu = 20.0, 0.6, 0.2, self.mu
        q = np.concatenate([np.array(scatter(2_000_000, E, (ux, 0.0, uz), mu, self.rng)[:2]) for _ in range(4)], axis=1)
        q, cos = q[0], q[1] / q[0]
        signs = []
        for lo, hi in ((0.2, 0.5), (0.8, 1.5), (1.5, 3.0), (3.0, 5.0)):
            sel = (q > lo) & (q < hi)
            a = ux * q[sel] * (q[sel] ** 2 - mu ** 2) / ((1 - uz) * E * (q[sel] ** 2 + mu ** 2))
            err = cos[sel].std() / np.sqrt(sel.sum())
            self.assertLess(abs(cos[sel].mean() - a.mean() / 2), 4 * err + 0.03 * abs(a.mean()), f"q in {lo}, {hi}")
            signs.append(cos[sel].mean() / err)
        self.assertLess(signs[0], -3)
        self.assertGreater(signs[-1], 3)

    def test_isotropizes_without_losing_energy(self):
        """A soft parton forgets its direction at the rate <1 - cos(theta)> per scattering, and keeps its energy."""
        E, n = 1.0, 100000
        p = np.tile([0.0, 0.0, E], (n, 1))
        for k in range(1, 13):
            p, _ = pi.scatter_at_rest(p, self.mu, self.rng, 3.0)
            if k in (1, 4, 12):
                xi = min(3 * E * self.mu, 4 * E ** 2) / self.mu ** 2
                loss = self.mu ** 2 * (np.log1p(xi) - xi / (1 + xi)) / (2 * E ** 2) * (1 + xi) / xi
                self.check_mean(p[:, 2] / E, (1 - loss) ** k, f"{k} scatterings")
        np.testing.assert_allclose(np.linalg.norm(p, axis=1), E, rtol=1e-12)

    def test_ensemble_drift_eq20(self):
        """
        Fixed final energy in a falling spectrum: the kernel plus the per-kick energy transfer reproduces SSV Eq. (20),
        with f the INVARIANT spectrum E dN/d^3p. A number spectrum dN/dE ~ E^-n is f ~ E^(1-n), so per kick with q_perp < Q
            <p_par> = u_perp / ((1 - u_z) E) [ 2 mu^2 I5 + (n - 1) mu^2 I3 ] / c .
        With n = 5 (f ~ E^-4, as in SSV) this is SSV Eq. (24b) at leading log: 3 ln(E/mu).
        """
        uperp, n_pow, mu, E0, half = 0.5, 5.0, self.mu, 100.0, 5.0
        N = 4_000_000
        E = self.rng.uniform(E0 - 30.0, E0 + 30.0, N)  # importance sampling: uniform, weighted by E^-n
        q, par, new, _ = scatter(N, E, (uperp, 0.0, 0.0), mu, self.rng, Q_factor=10.0)  # limit well above Q
        Q = np.sqrt(E0 * mu)
        sel = (np.abs(np.linalg.norm(new, axis=1) - E0) < half) & (q < Q)
        w = E[sel] ** -n_pow
        w /= w.sum()
        measured = np.sum(w * par[sel])
        err = np.sqrt(np.sum(w ** 2 * (par[sel] - measured) ** 2))
        predicted = uperp / E0 * mu ** 2 * (2 * I5(Q, mu) + (n_pow - 1) * I3(Q, mu)) * (Q ** 2 + mu ** 2) / Q ** 2
        self.assertLess(abs(measured - predicted), 5 * err,
                        f"measured {measured:.5f} +- {err:.5f}, Eq.(20) with invariant f: {predicted:.5f}")


class TestEvolve(unittest.TestCase):
    """End to end through evolve_particle in a uniform static brick."""

    def setUp(self):
        self._saved = (config.jet.RAD_MODEL, config.jet.COL_MODEL)
        config.jet.RAD_MODEL, config.jet.COL_MODEL = "None", "flow_sampled"

    def tearDown(self):
        config.jet.RAD_MODEL, config.jet.COL_MODEL = self._saved

    def test_static_brick(self):
        """u = 0: Poisson count, no drift, <Delta p_perp^2> = sum q^2, and no energy change."""
        rng = np.random.default_rng(11)
        medium = BrickMedium(T=0.35, u=(0.0, 0.0, 0.0), rmax=3.0, tau0=config.jet.TAU_PROD)
        E0, n_ev = 30.0, 800
        n_sc, py, pz, sumq2, dE = [], [], [], [], []
        for _ in range(n_ev):
            p = make_gluon(E=E0, direction=(1, 0, 0), t=config.jet.TAU_PROD)
            parton_evolution.evolve_particle(p, medium, rng=rng)
            n_sc.append(p.el_n_scatter)
            py.append(p.py)
            pz.append(p.pz)
            sumq2.append(p.el_sum_q2)
            dE.append(np.linalg.norm(p.p3) - E0)
        n_sc, py, pz, sumq2, dE = map(np.asarray, (n_sc, py, pz, sumq2, dE))
        self.assertLess(abs(n_sc.var(ddof=1) / n_sc.mean() - 1.0), 0.2)
        self.assertLess(abs(py.mean()), 5 * py.std() / np.sqrt(n_ev))
        self.assertLess(abs((py ** 2 + pz ** 2).mean() - sumq2.mean()), 0.1 * sumq2.mean())
        np.testing.assert_allclose(dE, 0.0, atol=1e-9)

    def test_soft_partons_do_not_gain_energy(self):
        """Down to far below mu. An expansion in q / E heats them instead: by 24% at 1 GeV in 4 fm of T = 0.3 GeV."""
        rng = np.random.default_rng(12)
        medium = BrickMedium(T=0.3, rmax=4.0, tau0=config.jet.TAU_PROD, tauf=8.0)
        for E0 in (0.3, 1.0, 2.0):
            for _ in range(10):
                p = make_gluon(E=E0, direction=(1, 0, 0), t=config.jet.TAU_PROD)
                for _ in range(40):
                    p.apply_deltap(pi.sampled_collisional_delta(p, medium, 0.1, rng=rng))
                    p.prop(dt=0.1)
                self.assertAlmostEqual(np.linalg.norm(p.p3), E0, places=9)


class TestExactMoments(unittest.TestCase):
    """drift_integrand_exact / cet_integrand_exact (COL_MODEL "flow") against the kernel and the sampler."""

    def setUp(self):
        self.saved = (config.jet.elastic.Q_FACTOR, config.jet.K_F_DRIFT)
        config.jet.elastic.Q_FACTOR, config.jet.K_F_DRIFT = 3.0, 1.0
        self.rng = np.random.default_rng(77)

    def tearDown(self):
        config.jet.elastic.Q_FACTOR, config.jet.K_F_DRIFT = self.saved

    def test_rest_frame_drift_bracket(self):
        """Direct 2D integral of the SSV kernel over q^2 (1 - Delta/E) < Q^2 equals u mu^2 D / ((1 - u_z) E)."""
        from scipy.optimize import brentq
        mu, E, uperp, uz, Q = 0.7, 200.0, 0.5, 0.2, 8.0
        def edge(phi):
            f = lambda q: q ** 2 * (1 - uperp * q * np.cos(phi) / ((1 - uz) * E)) - Q ** 2  # noqa: E731
            return brentq(f, 0.5 * Q, 2.0 * Q)
        def radial(phi):
            a = lambda q: uperp * q * (q ** 2 - mu ** 2) / ((1 - uz) * E * (q ** 2 + mu ** 2))  # noqa: E731
            g = lambda q: q * q * np.cos(phi) * mu ** 2 / (np.pi * (q ** 2 + mu ** 2) ** 2) * (1 + a(q) * np.cos(phi))  # noqa: E731
            return integrate.quad(g, 0.0, edge(phi), limit=200)[0]
        moment = integrate.quad(radial, 0.0, 2 * np.pi, limit=200)[0]
        xi = Q ** 2 / mu ** 2
        d_rest = 0.5 * (np.log1p(xi) - xi / (1 + xi))
        pref = uperp * mu ** 2 / ((1 - uz) * E)
        self.assertLess(abs(moment / (pref * d_rest) - 1), 0.01, f"{moment} vs {pref * d_rest}")

    def test_exact_moments_match_sampler(self):
        T, uperp, uz, n = 0.3, 0.6, 0.3, 2_000_000
        mu, gamma = pi.mu_DeBye(T), 1 / np.sqrt(1 - uperp ** 2 - uz ** 2)
        for E in (1.0, 5.0, 60.0):
            _, par, new, _ = scatter(n, E, (uperp, 0.0, uz), mu, self.rng)
            flux = gamma * (1 - uz)
            q2_max = pi.elastic_q2_max(flux * E, mu, 3.0)
            rate = flux * pi.inv_lambda(T, hard_pid=21) / 0.19732687 * q2_max / (q2_max + mu ** 2)
            for sample, function in ((par, pi.drift_integrand_exact), (np.linalg.norm(new, axis=1) - E, pi.cet_integrand_exact)):
                exact = function(T=T, u_perp=uperp, u_par=uz, E=E, hard_pid=21)
                mean, err = rate * sample.mean(), rate * sample.std() / np.sqrt(n)
                self.assertLess(abs(mean - exact), 5 * err, f"E = {E}: {mean:.5f} +- {err:.5f} vs {exact:.5f}")

    def test_leading_log(self):
        """With Q_FACTOR = e, the exact drift is the leading-log drift_integrand up to O(mu / E), for slow transverse flow."""
        config.jet.elastic.Q_FACTOR = np.e
        for E in (10.0, 30.0, 100.0, 300.0):
            args = dict(T=0.3, u_perp=0.1, u_par=0.0, E=E, hard_pid=21)
            self.assertLess(abs(pi.drift_integrand_exact(**args) / pi.drift_integrand(**args) - 1), 0.03)

    def test_flow_and_flow_lla_routing(self):
        """collisional_delta: 'exact' uses the exact moments, 'lla' the original leading-log integrands."""
        T, E = 0.3, 50.0
        u = np.array([0.0, 0.5, 0.2])  # parton along +x: u_perp = (0, 0.5, 0.2), u_par = 0
        medium = BrickMedium(T=T, u=u, rmax=10.0, tau0=config.jet.TAU_PROD)
        for moments, d_fn, c_fn in (("exact", pi.drift_integrand_exact, pi.cet_integrand_exact),
                                    ("lla", pi.drift_integrand, pi.cet_integrand)):
            p = make_gluon(E=E, direction=(1, 0, 0), t=1.0)
            delta = pi.collisional_delta(p, medium, dt=0.1, moments=moments)
            uperp = np.linalg.norm(u)
            exp_par = d_fn(T=T, u_perp=uperp, u_par=0.0, E=E, hard_pid=21) * 0.1
            exp_long = c_fn(T=T, u_perp=uperp, u_par=0.0, E=E, hard_pid=21) * 0.1
            dp = np.array([delta.dpx, delta.dpy, delta.dpz])
            self.assertAlmostEqual(dp @ (u / uperp), exp_par, places=12)
            self.assertAlmostEqual(dp[0], exp_long, places=12)
        with self.assertRaises(ValueError):
            pi.collisional_delta(make_gluon(E=E, t=1.0), medium, dt=0.1, moments="nope")


if __name__ == "__main__":
    unittest.main()
