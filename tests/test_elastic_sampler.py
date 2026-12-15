"""
Tests for the sampled elastic kernel (COL_MODEL "flow_sampled").

Kernel per scattering, with a single on-shell parton as source (SSV B18, number distribution):
    sigma(q)/sigma_0 [1 - Delta/E - (Delta/E) q^2 dln(sigma)/dq^2],   Delta = u_perp.q_perp / (1 - u_z)
Transfer per kick: q_z = Delta - q^2 / (2E(1 - u_z)),  q^0 = Delta - u_z q^2 / (2E(1 - u_z)).

Run from the project root (needs user_config.yml, as for the other tests):
    python -m unittest tests.test_elastic_sampler -v
"""
import os
import sys
import unittest

import numpy as np
from scipy import integrate, stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests.test_tauf_radiation import BrickMedium, make_gluon  # noqa: E402  (also installs torch/NN stubs if needed)

import config  # noqa: E402
import parton_evolution  # noqa: E402
import plasma_interaction as pi  # noqa: E402


def I5(Q, mu):
    return integrate.quad(lambda q: q ** 5 / (q ** 2 + mu ** 2) ** 3, 0.0, Q)[0]


def I3(Q, mu):
    return integrate.quad(lambda q: q ** 3 / (q ** 2 + mu ** 2) ** 2, 0.0, Q)[0]


def drift_moment(Q, mu):
    """int_0^Q q^3 (q^2 - mu^2) / (q^2 + mu^2)^3 dq  ( = 2 I5 - I3 )."""
    return integrate.quad(lambda q: q ** 3 * (q ** 2 - mu ** 2) / (q ** 2 + mu ** 2) ** 3, 0.0, Q)[0]


def notes_drift_rate(E, mu, uperp, gamma, inv_lambda_fm, Q):
    """Closed form from the drift-rate notes: (u gamma mu^2 / 2 E lambda) [ln(1 + xi) - xi(2 xi + 1)/(1 + xi)^2]."""
    xi = Q ** 2 / mu ** 2
    return uperp * gamma * mu ** 2 / (2.0 * E) * inv_lambda_fm * (np.log(1 + xi) - xi * (2 * xi + 1) / (1 + xi) ** 2)


class TestKernel(unittest.TestCase):
    """Per-kick properties of sample_elastic_kicks_core against exact integrals of the kernel."""

    def setUp(self):
        self.rng = np.random.default_rng(2024)
        self.mu, self.E = 0.6, 100.0
        self.Q = np.sqrt(self.E * self.mu)  # Q_FACTOR = 1, lab cutoff
        self.c = self.Q ** 2 / (self.Q ** 2 + self.mu ** 2)

    def kicks(self, n, uperp, uz, E=None, frame="lab", gamma=1.0):
        return pi.sample_elastic_kicks_core(n, self.E if E is None else E, self.mu, uperp, uz, self.rng,
                                            Q_factor=1.0, frame=frame, gamma=gamma)

    def test_magnitude_distribution_unchanged_by_flow(self):
        """Unitarity: the cos(phi) skew leaves |q| distributed as the truncated GW form."""
        k = self.kicks(200000, 0.7, 0.2)
        self.assertEqual(k["n_clipped"], 0)
        cdf = lambda x: (x ** 2 / (x ** 2 + self.mu ** 2)) / self.c  # noqa: E731
        self.assertGreater(stats.kstest(k["q"], cdf).pvalue, 1e-3)

    def test_moments(self):
        """<q cos>, <q sin>, <q^2>, <q_z>, <q^0> against the exact kernel integrals."""
        uperp, uz, n, mu, E = 0.6, 0.3, 1_000_000, self.mu, self.E
        k = self.kicks(n, uperp, uz)
        q, phi = k["q"], k["phi"]
        exp_par = uperp * mu ** 2 * drift_moment(self.Q, mu) / ((1 - uz) * E * self.c)
        exp_q2 = mu ** 2 * (np.log(1 + self.Q ** 2 / mu ** 2) - self.Q ** 2 / (self.Q ** 2 + mu ** 2)) / self.c

        def check(sample, expected):
            self.assertLess(abs(sample.mean() - expected), 5 * sample.std() / np.sqrt(sample.size),
                            f"{sample.mean():.6g} vs {expected:.6g}")

        check(q * np.cos(phi), exp_par)
        check(q * np.sin(phi), 0.0)
        check(q ** 2, exp_q2)
        check(k["q_z"], uperp * exp_par / (1 - uz) - exp_q2 / (2 * E * (1 - uz)))
        check(k["q0"], uperp * exp_par / (1 - uz) - uz * exp_q2 / (2 * E * (1 - uz)))

    def test_soft_kicks_lean_against_flow(self):
        """a(q) changes sign at q = mu: <cos phi> < 0 for q < mu, > 0 for q > mu."""
        k = self.kicks(1_000_000, 0.7, 0.0, E=20.0)
        soft, hard = k["q"] < 0.8 * self.mu, k["q"] > 2 * self.mu
        c_soft, c_hard = np.cos(k["phi"][soft]), np.cos(k["phi"][hard])
        self.assertLess(c_soft.mean(), -3 * c_soft.std() / np.sqrt(c_soft.size))
        self.assertGreater(c_hard.mean(), 3 * c_hard.std() / np.sqrt(c_hard.size))

    def test_drift_rate_matches_notes(self):
        """Rate x mean kick equals the closed form in the drift-rate notes (lab cutoff, Q^2 = E mu)."""
        uperp, uz, mu, E = 0.5, 0.3, self.mu, self.E
        gamma = 1 / np.sqrt(1 - uperp ** 2 - uz ** 2)
        inv_lambda_fm = 1.7
        n = 2_000_000
        k = self.kicks(n, uperp, uz, gamma=gamma)
        par = k["q"] * np.cos(k["phi"])
        rate_kept = gamma * (1 - uz) * inv_lambda_fm * self.c  # kicks per fm with q < Q
        measured = rate_kept * par.mean()
        err = rate_kept * par.std() / np.sqrt(par.size)
        expected = notes_drift_rate(E, mu, uperp, gamma, inv_lambda_fm, self.Q)
        self.assertLess(abs(measured - expected), 5 * err, f"{measured:.5f} +- {err:.5f} vs {expected:.5f}")

    def test_sampler_matches_leading_log_drift(self):
        """
        With the cutoff Q^2 = e^2 E mu (lab frame, u_z = 0), the sampled mean drift equals drift_integrand. The cutoff is
        pinned here: production runs use Q_FACTOR = 3, the cutoff of the radiation emulator, which gives a smaller drift.
        """
        Q_factor = np.e ** 2
        T, uperp, uz = 0.3, 0.5, 0.0
        mu = pi.mu_DeBye(T)
        gamma = 1 / np.sqrt(1 - uperp ** 2)
        inv_lambda_fm = pi.inv_lambda(T, hard_pid=21) / 0.1973269804
        saved = config.jet.K_F_DRIFT
        config.jet.K_F_DRIFT = 1.0
        try:
            # deterministic: exact moment with Q^2 = e^2 E mu vs the leading-log rate
            for E in (10.0, 30.0, 100.0, 300.0):
                Q = np.sqrt(Q_factor * E * mu)
                exact = notes_drift_rate(E, mu, uperp, gamma, inv_lambda_fm, Q)
                ll = pi.drift_integrand(T=T, u_perp=uperp, u_par=uz, E=E, hard_pid=21)
                self.assertLess(abs(exact / ll - 1), 0.03, f"E={E}: exact {exact:.5f} vs leading log {ll:.5f}")
            # Monte Carlo through the sampler at E = 30 GeV
            E, n = 30.0, 3_000_000
            k = pi.sample_elastic_kicks_core(n, E, mu, uperp, uz, self.rng,
                                             Q_factor=Q_factor, frame="lab")
            rate_trials = gamma * (1 - uz) * inv_lambda_fm * float(k["c_hi"][0])  # trials per fm; lab: all kept
            par = k["q"] * np.cos(k["phi"])
            measured = rate_trials * par.mean()
            err = rate_trials * par.std() / np.sqrt(par.size)
            ll = pi.drift_integrand(T=T, u_perp=uperp, u_par=uz, E=E, hard_pid=21)
            self.assertLess(abs(measured - ll), 5 * err + 0.03 * ll, f"{measured:.5f} +- {err:.5f} vs {ll:.5f}")
        finally:
            config.jet.K_F_DRIFT = saved

    def test_rest_frame_cutoff(self):
        """Kept kicks satisfy |Q'|^2 = q^2 (1 - Delta/E) < Q_FACTOR E' mu; at u = 0 it equals the lab cutoff."""
        uperp, uz = 0.6, -0.3
        gamma = 1 / np.sqrt(1 - uperp ** 2 - uz ** 2)
        k = self.kicks(300000, uperp, uz, frame="rest", gamma=gamma)
        Q_rest2 = gamma * (1 - uz) * self.E * self.mu
        delta = uperp * k["q"] * np.cos(k["phi"]) / (1 - uz)
        self.assertTrue(np.all(k["q"] ** 2 * (1 - delta / self.E) < Q_rest2))
        # the region reaches beyond the lab-frame Q only along the flow
        beyond = k["q"] ** 2 > Q_rest2
        if beyond.any():
            self.assertTrue(np.all(np.cos(k["phi"][beyond]) > 0))
        k0 = self.kicks(200000, 0.0, 0.0, frame="rest")
        self.assertLess(k0["q"].max(), self.Q)
        self.assertGreater(k0["q"].max(), 0.95 * self.Q)

    def test_ensemble_drift_eq20(self):
        """
        Fixed final energy in a falling spectrum: the kernel plus the per-kick energy transfer reproduces SSV Eq. (20),
        with f the INVARIANT spectrum E dN/d^3p. A number spectrum dN/dE ~ E^-n is f ~ E^(1-n), so per kick
            <p_par> = u_perp / ((1 - u_z) E) [ 2 mu^2 I5 + (n - 1) mu^2 I3 ] / c .
        With n = 5 (f ~ E^-4, as in SSV) this is SSV Eq. (24b) at leading log: 3 ln(E/mu).
        """
        uperp, uz, n_pow, mu = 0.5, 0.0, 5.0, self.mu
        E0, half = 100.0, 5.0
        N = 4_000_000
        E = self.rng.uniform(E0 - 30.0, E0 + 30.0, N)  # importance sampling: uniform, weighted by E^-n
        k = pi.sample_elastic_kicks_core(N, E, mu, uperp, uz, self.rng, Q_factor=1.0, frame="lab")
        E = E[k["keep"]]
        w = E ** (-n_pow)
        q, phi = k["q"], k["phi"]
        Ef = np.sqrt((E + k["q_z"]) ** 2 + q ** 2)  # exact massless final energy
        par = q * np.cos(phi)

        sel = np.abs(Ef - E0) < half
        ww = w[sel] / w[sel].sum()
        measured = np.sum(ww * par[sel])
        err = np.sqrt(np.sum(ww ** 2 * (par[sel] - measured) ** 2))
        Qb = np.sqrt(E0 * mu)
        cb = Qb ** 2 / (Qb ** 2 + mu ** 2)
        predicted = uperp / ((1 - uz) * E0) * (2 * mu ** 2 * I5(Qb, mu) + (n_pow - 1) * mu ** 2 * I3(Qb, mu)) / cb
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
        """u = 0: Poisson count, no drift, <Delta p_perp^2> = sum q^2, and no net energy change."""
        rng = np.random.default_rng(11)
        medium = BrickMedium(T=0.35, u=(0.0, 0.0, 0.0), rmax=3.0, tau0=config.jet.TAU_PROD)
        E0, n_ev = 30.0, 800
        n_sc, py, pz, sumq2, dE = [], [], [], [], []
        for _ in range(n_ev):
            p = make_gluon(E=E0, direction=(1, 0, 0), t=config.jet.TAU_PROD)
            parton_evolution.evolve_particle(p, medium, nn=None, rng=rng)
            n_sc.append(p.el_n_scatter)
            py.append(p.py)
            pz.append(p.pz)
            sumq2.append(p.el_sum_q2)
            dE.append(np.linalg.norm(p.p3) - E0)
        n_sc, py, pz, sumq2, dE = map(np.asarray, (n_sc, py, pz, sumq2, dE))
        self.assertLess(abs(n_sc.var(ddof=1) / n_sc.mean() - 1.0), 0.2)
        self.assertLess(abs(py.mean()), 5 * py.std() / np.sqrt(n_ev))
        self.assertLess(abs((py ** 2 + pz ** 2).mean() - sumq2.mean()), 0.1 * sumq2.mean())
        # Energy: zero on average. The previous q_z = Delta gave +sum(q^2)/2E per event.
        self.assertLess(abs(dE.mean()), 5 * dE.std() / np.sqrt(n_ev))
        self.assertLess(abs(dE.mean()), 0.1 * (sumq2 / (2 * E0)).mean())


if __name__ == "__main__":
    unittest.main()


class TestExactMoments(unittest.TestCase):
    """drift_integrand_exact / cet_integrand_exact (COL_MODEL "flow") against the kernel and the sampler."""

    def setUp(self):
        self.saved = (config.jet.elastic.Q_FACTOR, config.jet.elastic.CUTOFF_FRAME, config.jet.K_F_DRIFT)
        config.jet.elastic.Q_FACTOR, config.jet.K_F_DRIFT = 3.0, 1.0
        self.rng = np.random.default_rng(77)

    def tearDown(self):
        config.jet.elastic.Q_FACTOR, config.jet.elastic.CUTOFF_FRAME, config.jet.K_F_DRIFT = self.saved

    def test_rest_frame_drift_bracket(self):
        """Direct 2D integral of the kernel over q^2 (1 - Delta/E) < Q^2 equals u mu^2 D_rest / ((1 - u_z) E)."""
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
        d_lab = 0.5 * (np.log1p(xi) - xi * (2 * xi + 1) / (1 + xi) ** 2)
        pref = uperp * mu ** 2 / ((1 - uz) * E)
        self.assertLess(abs(moment / (pref * d_rest) - 1), 0.01, f"{moment} vs rest {pref * d_rest}, lab {pref * d_lab}")

    def _mc_rates(self, frame, T, E, uperp, uz, n=6_000_000):
        mu = pi.mu_DeBye(T)
        gamma = 1 / np.sqrt(1 - uperp ** 2 - uz ** 2)
        k = pi.sample_elastic_kicks_core(n, E, mu, uperp, uz, self.rng, Q_factor=3.0, frame=frame, gamma=gamma)
        rate_trials = gamma * (1 - uz) * pi.inv_lambda(T, hard_pid=21) / 0.19732687 * float(np.ravel(k["c_hi"])[0])
        par = np.zeros(n)
        q0 = np.zeros(n)
        par[k["keep"]] = k["q"] * np.cos(k["phi"])
        q0[k["keep"]] = k["q0"]
        return (rate_trials * par.mean(), rate_trials * par.std() / np.sqrt(n),
                rate_trials * q0.mean(), rate_trials * q0.std() / np.sqrt(n))

    def test_exact_moments_match_sampler(self):
        T, E, uperp, uz = 0.3, 60.0, 0.6, 0.3
        for frame in ("rest", "lab"):
            config.jet.elastic.CUTOFF_FRAME = frame
            drift, d_err, cet, c_err = self._mc_rates(frame, T, E, uperp, uz)
            d_exact = pi.drift_integrand_exact(T=T, u_perp=uperp, u_par=uz, E=E, hard_pid=21)
            c_exact = pi.cet_integrand_exact(T=T, u_perp=uperp, u_par=uz, E=E, hard_pid=21)
            self.assertLess(abs(drift - d_exact), 5 * d_err + 0.02 * abs(d_exact),
                            f"{frame}: drift MC {drift:.5f} +- {d_err:.5f} vs exact {d_exact:.5f}")
            self.assertLess(abs(cet - c_exact), 5 * c_err + 0.02 * abs(c_exact),
                            f"{frame}: cet MC {cet:.5f} +- {c_err:.5f} vs exact {c_exact:.5f}")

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
