"""
Tests for the elastic scattering: the kernel of COL_MODEL "flow_sampled", its moments ("flow"), "flow_sampled_exact", and the cutoff
that all of them share with the radiation.

Kernel of "flow_sampled" per scattering, with a single on-shell parton as source (SSV B18, number distribution):
    sigma(q)/sigma_0 [1 - Delta/E - (Delta/E) q^2 dln(sigma)/dq^2],   Delta = u_perp.q_perp / (1 - u_z)
with sigma ~ alpha_ex^2(q^2) / (q^2 + mu^2)^2. TestKernel and TestExactKernel compare with closed forms for a fixed coupling, TestRunningExchange with
numerical integrals for the running one. All other tests use the running coupling.
Transfer per kick: q_z = Delta - q^2 / (2E(1 - u_z)),  q^0 = Delta - u_z q^2 / (2E(1 - u_z)).

Run from the project root (needs user_config.yml, as for the other tests):
    python -m unittest tests.test_elastic_sampler -v
"""
import os
import sys
import unittest
from unittest import mock

import numpy as np
from scipy import integrate, stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests.test_tauf_radiation import BrickMedium, make_gluon  # noqa: E402

from tests.fixed_coupling import fixed_coupling  # noqa: E402

import config  # noqa: E402
import coupling  # noqa: E402
import parton_evolution  # noqa: E402
import plasma_interaction as pi  # noqa: E402


def I5(Q, mu):
    return integrate.quad(lambda q: q ** 5 / (q ** 2 + mu ** 2) ** 3, 0.0, Q)[0]


def I3(Q, mu):
    return integrate.quad(lambda q: q ** 3 / (q ** 2 + mu ** 2) ** 2, 0.0, Q)[0]


def drift_moment(Q, mu):
    """int_0^Q q^3 (q^2 - mu^2) / (q^2 + mu^2)^3 dq  ( = 2 I5 - I3 )."""
    return integrate.quad(lambda q: q ** 3 * (q ** 2 - mu ** 2) / (q ** 2 + mu ** 2) ** 3, 0.0, Q)[0]


def weight(q2):
    """The running coupling of a scattering relative to ALPHA_MAX."""
    return (coupling.exchange(q2) / config.constants.ALPHA_MAX) ** 2


def running_integral(function, lo, hi):
    """int function(q) dq, split where the coupling has a kink."""
    kinks = [q for q in (coupling.freezing_scale(), coupling.M_C, coupling.M_B) if lo < q < hi]
    return sum(integrate.quad(function, a, b, limit=200)[0] for a, b in zip([lo, *sorted(kinks)], [*sorted(kinks), hi]))


def second_moment(Q, mu):
    """<q^2> / mu^2 per trial: int d^2q w(q^2) q^2 / (pi (q^2 + mu^2)^2)."""
    return running_integral(lambda q: 2 * q ** 3 * weight(q ** 2) / (q ** 2 + mu ** 2) ** 2, 0.0, Q)


def notes_drift_rate(E, mu, uperp, gamma, inv_lambda_fm, Q):
    """Closed form from the drift-rate notes: (u gamma mu^2 / 2 E lambda) [ln(1 + xi) - xi(2 xi + 1)/(1 + xi)^2]."""
    xi = Q ** 2 / mu ** 2
    return uperp * gamma * mu ** 2 / (2.0 * E) * inv_lambda_fm * (np.log(1 + xi) - xi * (2 * xi + 1) / (1 + xi) ** 2)


class TestKernel(unittest.TestCase):
    """Per-kick properties of sample_elastic_kicks_core against exact integrals of the kernel."""

    def setUp(self):
        self.enterContext(fixed_coupling(0.3))
        self.rng = np.random.default_rng(2024)
        self.mu, self.E = 0.6, 100.0
        self.Q = np.sqrt(self.E * self.mu)  # Q_FACTOR = 1, lab cutoff
        self.c = self.Q ** 2 / (self.Q ** 2 + self.mu ** 2)

    def kicks(self, n, uperp, uz, E=None, frame="lab"):
        return pi.sample_elastic_kicks_core(n, self.E if E is None else E, self.mu, uperp, uz, self.rng,
                                            Q_factor=1.0, frame=frame)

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
        k = self.kicks(n, uperp, uz)
        par = k["q"] * np.cos(k["phi"])
        rate_kept = gamma * (1 - uz) * inv_lambda_fm * self.c  # kicks per fm with q < Q
        measured = rate_kept * par.mean()
        err = rate_kept * par.std() / np.sqrt(par.size)
        expected = notes_drift_rate(E, mu, uperp, gamma, inv_lambda_fm, self.Q)
        self.assertLess(abs(measured - expected), 5 * err, f"{measured:.5f} +- {err:.5f} vs {expected:.5f}")

    def test_sampler_matches_leading_log_drift(self):
        """
        With the cutoff Q^2 = e^2 E mu (lab frame, u_z = 0), the sampled mean drift equals its leading log, (1/2) ln(E/mu). The cutoff is
        pinned here: production runs use Q_FACTOR = 3, the cutoff of the radiation, which gives a smaller drift.
        """
        Q_factor = np.e ** 2
        T, uperp, uz = 0.3, 0.5, 0.0
        mu = pi.mu_DeBye(T)
        gamma = 1 / np.sqrt(1 - uperp ** 2)
        inv_lambda_fm = pi.inv_lambda(T, hard_pid=21) / 0.1973269804
        leading_log = lambda E: uperp * gamma * mu ** 2 * inv_lambda_fm * np.log(E / mu) / (2 * E)  # noqa: E731
        saved = config.jet.K_F_DRIFT
        config.jet.K_F_DRIFT = 1.0
        try:
            # deterministic: exact moment with Q^2 = e^2 E mu vs the leading-log rate
            for E in (10.0, 30.0, 100.0, 300.0):
                Q = np.sqrt(Q_factor * E * mu)
                exact = notes_drift_rate(E, mu, uperp, gamma, inv_lambda_fm, Q)
                ll = leading_log(E)
                self.assertLess(abs(exact / ll - 1), 0.03, f"E={E}: exact {exact:.5f} vs leading log {ll:.5f}")
            # Monte Carlo through the sampler at E = 30 GeV
            E, n = 30.0, 3_000_000
            k = pi.sample_elastic_kicks_core(n, E, mu, uperp, uz, self.rng,
                                             Q_factor=Q_factor, frame="lab")
            rate_trials = gamma * (1 - uz) * inv_lambda_fm * float(k["c_hi"][0])  # trials per fm; lab: all kept
            par = k["q"] * np.cos(k["phi"])
            measured = rate_trials * par.mean()
            err = rate_trials * par.std() / np.sqrt(par.size)
            ll = leading_log(E)
            self.assertLess(abs(measured - ll), 5 * err + 0.03 * ll, f"{measured:.5f} +- {err:.5f} vs {ll:.5f}")
        finally:
            config.jet.K_F_DRIFT = saved

    def test_rest_frame_cutoff(self):
        """Kept kicks satisfy -t < Q_FACTOR E' mu to first order, q < Q (1 + Delta(Q)/2E); at u = 0 it equals the lab cutoff."""
        uperp, uz = 0.6, -0.3
        gamma = 1 / np.sqrt(1 - uperp ** 2 - uz ** 2)
        k = self.kicks(300000, uperp, uz, frame="rest")
        Q_rest2 = gamma * (1 - uz) * self.E * self.mu
        Q_rest = np.sqrt(Q_rest2)
        self.assertTrue(np.all(k["q"] < Q_rest * (1 + uperp * Q_rest * np.cos(k["phi"]) / (2 * (1 - uz) * self.E))))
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
        self._saved = (config.jet.RAD_MODEL, config.jet.COL_MODEL, config.jet.thermalization.ENABLED)
        config.jet.RAD_MODEL, config.jet.thermalization.ENABLED = "None", False

    def tearDown(self):
        config.jet.RAD_MODEL, config.jet.COL_MODEL, config.jet.thermalization.ENABLED = self._saved

    def test_static_brick(self):
        for model in ("flow_sampled", "flow_sampled_exact"):
            with self.subTest(model):
                config.jet.COL_MODEL = model
                self.check_static_brick()

    def check_static_brick(self):
        """u = 0: Poisson count, no drift, <Delta p_perp^2> = sum q^2, and no net energy change."""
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
        # Energy: zero on average. The previous q_z = Delta gave +sum(q^2)/2E per event.
        self.assertLess(abs(dE.mean()), 5 * dE.std() / np.sqrt(n_ev) + 1e-12)
        self.assertLess(abs(dE.mean()), 0.1 * (sumq2 / (2 * E0)).mean())


class TestIsotropicFlow(unittest.TestCase):
    """jet.FLOW "isotropic" and "none": the elastic scattering has no mean drift across the parton. "isotropic" keeps the rate of scatterings."""
    U, T, E, N = np.array([0.35, -0.4, 0.3]), 0.35, 12.0, 6000

    def deltas(self, flow, model, direction):
        """Momentum transfers of N steps of 2 fm along u_perp, across it, and the diagnostics of the particle."""
        medium, rng = BrickMedium(T=self.T, u=self.U), np.random.default_rng(3)
        p_hat = np.array(direction) / np.linalg.norm(direction)
        along = self.U - (self.U @ p_hat) * p_hat
        along /= np.linalg.norm(along)
        particle = make_gluon(E=self.E, direction=direction)
        with mock.patch.object(config.jet, "FLOW", flow):
            if model == "flow":
                steps = [pi.collisional_delta(particle, medium, 2.0)]
            else:
                steps = [pi.sampled_collisional_delta(particle, medium, 2.0, rng=rng, exact=model == "flow_sampled_exact") for _ in range(self.N)]
        dp = np.array([(d.dpx, d.dpy, d.dpz) for d in steps])
        return dp @ along, dp @ np.cross(p_hat, along), particle

    def test_no_drift_without_transverse_flow(self):
        """jet.FLOW "none", for all models. The parton is not along the beam, so the longitudinal flow would push it too."""
        direction = (-0.6, 0.3, 0.8)
        drift = self.deltas("full", "flow", direction)[0][0]
        for model in ("flow", "flow_sampled", "flow_sampled_exact"):
            with self.subTest(model):
                for push in self.deltas("none", model, direction)[:2]:
                    if model == "flow":
                        self.assertLess(abs(push[0]), 1e-12)
                    else:
                        error = push.std() / np.sqrt(self.N)
                        self.assertLess(5 * error, drift)  # sensitive enough
                        self.assertLess(abs(push.mean()), 4 * error)

    def test_no_drift(self):
        for direction in ((1.0, 0.0, 0.0), (-0.6, 0.3, 0.8)):  # the second: u_perp is not exactly zero, but a rounding error
            full, _, _ = self.deltas("full", "flow", direction)
            isotropic, across, _ = self.deltas("isotropic", "flow", direction)
            drift = full[0]
            self.assertGreater(drift, 1e-3)
            self.assertLess(max(abs(isotropic[0]), abs(across[0])), 1e-12)
            for model in ("flow_sampled", "flow_sampled_exact"):
                if model == "flow_sampled_exact" and direction[1] == 0.0:
                    continue  # slow, and it does not use a basis across the parton
                with self.subTest(model, direction=direction):
                    full, _, scattered = self.deltas("full", model, direction)
                    isotropic, across, particle = self.deltas("isotropic", model, direction)
                    error = isotropic.std() / np.sqrt(self.N)
                    self.assertLess(5 * error, drift)  # sensitive enough
                    self.assertLess(abs(full.mean() - drift), 5 * error + 0.15 * drift)
                    self.assertLess(abs(isotropic.mean()), 4 * error)
                    self.assertLess(abs(across.mean()), 4 * error)
                    self.assertLess(abs(particle.el_n_scatter / scattered.el_n_scatter - 1), 5 * np.sqrt(2 / particle.el_n_scatter))
                    self.assertAlmostEqual(np.sum(isotropic ** 2) / np.sum(across ** 2), 1.0, delta=0.2)
                    if model == "flow_sampled":  # all of q is across the parton
                        self.assertAlmostEqual(np.sum(isotropic ** 2 + across ** 2) / particle.el_sum_q2, 1.0, delta=0.1)


class TestExactMoments(unittest.TestCase):
    """drift_integrand_exact / cet_integrand_exact (COL_MODEL "flow") against the kernel and the sampler."""

    def setUp(self):
        self.saved = (config.jet.elastic.Q_FACTOR, config.jet.elastic.CUTOFF_FRAME, config.jet.K_F_DRIFT)
        config.jet.elastic.Q_FACTOR, config.jet.K_F_DRIFT = 3.0, 1.0
        self.rng = np.random.default_rng(77)

    def tearDown(self):
        config.jet.elastic.Q_FACTOR, config.jet.elastic.CUTOFF_FRAME, config.jet.K_F_DRIFT = self.saved

    def test_rest_frame_drift_bracket(self):
        """Direct 2D integral of the kernel over q < Q (1 + Delta(Q)/2E) equals u mu^2 D_rest / ((1 - u_z) E)."""
        mu, E, uperp, uz, Q = 0.7, 200.0, 0.5, 0.2, 8.0
        def edge(phi):
            return Q * (1 + uperp * Q * np.cos(phi) / (2 * (1 - uz) * E))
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
        k = pi.sample_elastic_kicks_core(n, E, mu, uperp, uz, self.rng, Q_factor=3.0, frame=frame)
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

    def test_flow_applies_the_moments(self):
        """collisional_delta: the drift along u_perp, the energy transfer along the parton."""
        T, E = 0.3, 50.0
        u = np.array([0.0, 0.5, 0.2])  # parton along +x: u_perp = (0, 0.5, 0.2), u_par = 0
        medium = BrickMedium(T=T, u=u, rmax=10.0, tau0=config.jet.TAU_PROD)
        delta = pi.collisional_delta(make_gluon(E=E, direction=(1, 0, 0), t=1.0), medium, dt=0.1)
        uperp = np.linalg.norm(u)
        dp = np.array([delta.dpx, delta.dpy, delta.dpz])
        self.assertAlmostEqual(dp @ (u / uperp), pi.drift_integrand_exact(T=T, u_perp=uperp, u_par=0.0, E=E, hard_pid=21) * 0.1, places=12)
        self.assertAlmostEqual(dp[0], pi.cet_integrand_exact(T=T, u_perp=uperp, u_par=0.0, E=E, hard_pid=21) * 0.1, places=12)


def scatter(n, E, u, mu, rng, Q_factor=3.0, frame="rest"):
    """
    Scatter n partons with momentum E (a number or an array) along z once, with "flow_sampled_exact". Returns q_perp, the component of it along u_perp (which
    has to be along x), the new momenta, and |q|^2.
    """
    u = np.asarray(u, float)
    p = np.zeros((n, 3))
    p[:, 2] = E
    Q = pi.momentum_transfer_cutoff(E, mu, np.hypot(u[0], u[1]), u[2], Q_factor, frame)
    p_rest, q2 = pi.scatter_at_rest(pi.boost_momentum(p, u), mu, rng, Q)
    new = pi.boost_momentum(p_rest, -u)
    return np.hypot(new[:, 0], new[:, 1]), new[:, 0], new, q2


class TestExactKernel(unittest.TestCase):
    """Single scatterings of "flow_sampled_exact": a rotation in the fluid's rest frame."""

    def setUp(self):
        self.enterContext(fixed_coupling(0.3))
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
            new, q2 = pi.scatter_at_rest(p, self.mu, self.rng, np.sqrt(3.0 * E * self.mu))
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
            p, _ = pi.scatter_at_rest(p, self.mu, self.rng, np.sqrt(3.0 * E * self.mu))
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

    def test_soft_partons_do_not_gain_energy(self):
        """Down to far below mu. "flow_sampled" heats them instead: by 24% at 1 GeV in 4 fm of T = 0.3 GeV."""
        rng = np.random.default_rng(12)
        medium = BrickMedium(T=0.3, rmax=4.0, tau0=config.jet.TAU_PROD, tauf=8.0)
        for E0 in (0.3, 1.0, 2.0):
            for _ in range(10):
                p = make_gluon(E=E0, direction=(1, 0, 0), t=config.jet.TAU_PROD)
                for _ in range(40):
                    p.apply_deltap(pi.sampled_collisional_delta(p, medium, 0.1, rng=rng, exact=True))
                    p.prop(dt=0.1)
                self.assertAlmostEqual(np.linalg.norm(p.p3), E0, places=9)

    def test_mean_is_that_of_flow(self):
        """With CUTOFF_FRAME "rest" and Q < 2 p.u, the means are those of COL_MODEL "flow", at any energy."""
        self.assertEqual((config.jet.elastic.CUTOFF_FRAME, config.jet.K_F_DRIFT), ("rest", 1.0))
        T, uperp, uz, n = 0.3, 0.6, 0.3, 2_000_000
        mu, gamma = pi.mu_DeBye(T), 1 / np.sqrt(1 - uperp ** 2 - uz ** 2)
        for E in (1.0, 5.0, 60.0):
            _, par, new, _ = scatter(n, E, (uperp, 0.0, uz), mu, self.rng, Q_factor=config.jet.elastic.Q_FACTOR)
            flux = gamma * (1 - uz)
            q2_max = pi.momentum_transfer_cutoff(E, mu, uperp, uz) ** 2
            self.assertLess(q2_max, 4 * (flux * E) ** 2)
            rate = flux * pi.inv_lambda(T, hard_pid=21) / 0.19732687 * q2_max / (q2_max + mu ** 2)
            for sample, function in ((par, pi.drift_integrand_exact), (np.linalg.norm(new, axis=1) - E, pi.cet_integrand_exact)):
                exact = function(T=T, u_perp=uperp, u_par=uz, E=E, hard_pid=21)
                mean, err = rate * sample.mean(), rate * sample.std() / np.sqrt(n)
                self.assertLess(abs(mean - exact), 5 * err, f"E = {E}: {mean:.5f} +- {err:.5f} vs {exact:.5f}")


class TestRunningExchange(unittest.TestCase):
    """The kernel with alpha_ex^2(q^2), at a small ALPHA_MAX (frozen up to several GeV) and a large one, where it runs nearly everywhere."""

    def setUp(self):
        self.rng, self.mu = np.random.default_rng(31), 0.6

    def each_alpha_max(self):
        for alpha_max in (0.25, 0.7):
            with self.subTest(alpha_max=alpha_max), mock.patch.object(config.constants, "ALPHA_MAX", alpha_max):
                yield alpha_max

    def check_magnitude(self, q, Q, fraction):
        """The number and the distribution of the transfers q that happened, with a limit Q. fraction: of the trials up to Q."""
        density = lambda q: 2 * q * self.mu ** 2 * weight(q ** 2) / (q ** 2 + self.mu ** 2) ** 2  # noqa: E731
        inside = Q ** 2 / (Q ** 2 + self.mu ** 2)
        total = running_integral(density, 0.0, Q)
        n = q.size / fraction
        self.assertLess(abs(fraction - total / inside), 5 * np.sqrt(fraction * (1 - fraction) / n) + 1e-12)
        grid = np.linspace(0.0, Q, 4001)
        cumulative = integrate.cumulative_simpson(density(grid), x=grid, initial=0.0)
        self.assertGreater(stats.kstest(q, lambda x: np.interp(x, grid, cumulative / cumulative[-1])).pvalue, 1e-3)

    def test_flow_sampled(self):
        """Magnitude and skew of the kicks. The skew is from the derivative of the cross section, taken numerically."""
        n, E, uperp, uz, mu = 1_000_000, 30.0, 0.6, 0.3, self.mu
        for _ in self.each_alpha_max():
            k = pi.sample_elastic_kicks_core(n, E, mu, uperp, uz, self.rng, Q_factor=3.0, frame="lab")
            q, cos, Q = k["q"], np.cos(k["phi"]), np.sqrt(3.0 * E * mu)
            self.check_magnitude(q[::10], Q, q.size / n)
            log_sigma = lambda q2: np.log(weight(q2) / (q2 + mu ** 2) ** 2)  # noqa: E731
            for lo, hi in ((0.2, 0.5), (1.0, 2.0), (2.0, 4.0), (5.0, Q)):
                sel = (q > lo) & (q < hi)
                a = -uperp * q[sel] / ((1 - uz) * E) * (1 + (log_sigma(q[sel] ** 2 * 1.0001) - log_sigma(q[sel] ** 2 / 1.0001)) / (2 * np.log(1.0001)))
                self.assertLess(abs(cos[sel].mean() - a.mean() / 2), 5 * cos[sel].std() / np.sqrt(sel.sum()), f"q in {lo}, {hi}")

    def test_flow_sampled_exact(self):
        """Magnitude, energy in the rest frame, and the mean <Delta p^mu> = mu^2 M2 / (2 (p.u)^2) [(p.u) u^mu - p^mu] per trial."""
        n, mu = 400000, self.mu
        for _ in self.each_alpha_max():
            for E, ux, uz in ((1.0, 0.0, 0.0), (5.0, 0.6, 0.3), (50.0, 0.5, -0.7)):
                _, _, new, q2 = scatter(n, E, (ux, 0.0, uz), mu, self.rng)
                gamma = 1 / np.sqrt(1 - ux ** 2 - uz ** 2)
                pu = gamma * (1 - uz) * E
                Q = np.sqrt(min(3 * pu * mu, 4 * pu ** 2))
                self.check_magnitude(np.sqrt(q2[q2 > 0]), Q, (q2 > 0).mean())
                np.testing.assert_allclose(new[q2 == 0], np.tile([0.0, 0.0, E], ((q2 == 0).sum(), 1)), atol=1e-10 * E)
                np.testing.assert_allclose(gamma * (np.linalg.norm(new, axis=1) - new @ np.array([ux, 0.0, uz])), pu, rtol=1e-10)
                per_trial = mu ** 2 * second_moment(Q, mu) / (2 * pu ** 2) * (Q ** 2 + mu ** 2) / Q ** 2
                for sample, expected in ((new[:, 0], pu * gamma * ux), (new[:, 2] - E, pu * gamma * uz - E)):
                    self.assertLess(abs(sample.mean() - per_trial * expected), 5 * sample.std() / np.sqrt(n) + 1e-12)

    def test_drift_over_the_tilted_region(self):
        """Direct 2D integral of the kernel over the region of the cutoff, for both frames, against the moment D."""
        mu_of_T, T, E, uperp, uz = pi.mu_DeBye, 0.3, 300.0, 0.5, 0.2
        for _ in self.each_alpha_max():
            mu = mu_of_T(T)
            for frame in ("rest", "lab"):
                with mock.patch.multiple(config.jet.elastic, CUTOFF_FRAME=frame, Q_FACTOR=3.0):
                    D = pi._elastic_moment_factors(T, uperp, uz, E)[2]
                    Q = pi.momentum_transfer_cutoff(E, mu, uperp, uz)
                shift = uperp * Q / (2 * (1 - uz) * E) if frame == "rest" else 0.0
                sigma = lambda q2: weight(q2) / (q2 + mu ** 2) ** 2  # noqa: E731, B023
                total = 0.0
                for phi in 2 * np.pi * (np.arange(16) + 0.5) / 16:
                    def radial(q):
                        q2, h = q * q, 1e-5 * q * q + 1e-12
                        a = -uperp * q / ((1 - uz) * E) * (1 + q2 * (sigma(q2 + h) - sigma(q2 - h)) / (2 * h * sigma(q2)))
                        return q2 * np.cos(phi) * mu ** 2 / np.pi * sigma(q2) * (1 + a * np.cos(phi))
                    total += running_integral(radial, 1e-6, Q * (1 + shift * np.cos(phi))) * 2 * np.pi / 16
                self.assertLess(abs(total / (uperp * mu ** 2 * D / ((1 - uz) * E)) - 1), 0.01, frame)


class TestSharedCutoff(unittest.TestCase):
    """The radiation and every elastic model get the same upper limit of the momentum transfer, for every setting."""

    def setUp(self):
        s = config.jet.elastic
        saved = s.Q_FACTOR, s.CUTOFF_FRAME

        def restore():
            s.Q_FACTOR, s.CUTOFF_FRAME = saved
        self.addCleanup(restore)

    def radiation_q_max(self, E, T, uperp, uz):
        """The limit with which the integral over q in the radiation is really done."""
        with mock.patch.object(pi, "spectrum", wraps=pi.spectrum) as spectrum:
            pi.aniso_rad_dist(E=E, temp=T, t=2.0, uperp=uperp, uz=uz, x_values=np.array([0.2]), k_perp_values=np.array([1.0]),
                              phi_values=np.array([0.0]), dt=0.1)
        return spectrum.call_args.kwargs["q_max"]

    def test_same_limit(self):
        rng, T, n = np.random.default_rng(5), 0.3, 400000
        mu = pi.mu_DeBye(T)
        for Q_factor, frame in ((3.0, "rest"), (3.0, "lab"), (np.e ** 2, "rest"), (1.0, "lab")):
            config.jet.elastic.Q_FACTOR, config.jet.elastic.CUTOFF_FRAME = Q_factor, frame
            for E, uperp, uz in ((20.0, 0.5, 0.6), (50.0, 0.4, -0.7)):
                p_dot_u = E * (1 - uz) / np.sqrt(1 - uperp ** 2 - uz ** 2)
                Q = self.radiation_q_max(E, T, uperp, uz)
                self.assertAlmostEqual(Q, np.sqrt(Q_factor * mu * (E if frame == "lab" else p_dot_u)), places=10)

                # flow_sampled: the largest transfers, invariant ("rest") or transverse ("lab")
                k = pi.sample_elastic_kicks_core(n, E, mu, uperp, uz, rng, Q_factor=Q_factor, frame=frame)
                q2 = k["q"] ** 2
                if frame == "rest":  # to first order: q < Q (1 + Delta(Q)/2E)
                    q2 = q2 / (1 + uperp * Q * np.cos(k["phi"]) / (2 * (1 - uz) * E)) ** 2
                self.assertLessEqual(q2.max(), Q ** 2 * (1 + 1e-12))
                self.assertGreater(q2.max(), 0.9 * Q ** 2)

                # flow_sampled_exact: -t
                q2 = scatter(n, E, (uperp, 0.0, uz), mu, rng, Q_factor, frame)[3]
                self.assertLessEqual(q2.max(), Q ** 2 * (1 + 1e-12))
                self.assertGreater(q2.max(), 0.9 * Q ** 2)

                # flow
                self.assertAlmostEqual(pi._elastic_moment_factors(T, uperp, uz, E)[3], second_moment(Q, mu), delta=1e-4)  # The kink at m_b costs 2e-5 to 5e-5

    def test_cutoff_changes_the_radiation(self):
        """The options reach the integral. How N_1 changes depends on k_perp: transfers q > k_perp can lower it. Less for a larger ALPHA_MAX."""
        patch = mock.patch.object(config.constants, "ALPHA_MAX", 0.27)
        patch.start()
        self.addCleanup(patch.stop)
        args = dict(E=50.0, temp=0.3, t=3.0, uperp=0.0, uz=-0.6, x_values=np.array([0.1]), k_perp_values=np.array([1.0]),
                    phi_values=np.array([0.0]), dt=0.1)
        n = []
        for Q_factor, frame in ((3.0, "rest"), (3.0, "lab"), (0.5, "lab")):  # p.u = 2 E
            config.jet.elastic.Q_FACTOR, config.jet.elastic.CUTOFF_FRAME = Q_factor, frame
            n.append(float(pi.aniso_rad_dist(**args)[0, 0, 0]))
        self.assertGreater(abs(n[1] / n[0] - 1), 3e-3)  # 1.5% with a fixed coupling. alpha_ex^2 falls with q, which halves it
        self.assertGreater(abs(n[2] / n[0] - 1), 3e-2)  # 3.5% with two loops

    def test_tilt_of_the_region(self):
        """
        In the fluid's rest frame the mean kick is along the parton, -<q^2> / 2E'. Boosted to the lab it has the transverse part
        u_perp <q^2> / (2 (1 - u_z) E), i.e. D = M2 / 2. This needs a region that is centred in the rest frame, and tilted in the lab.
        """
        config.jet.elastic.Q_FACTOR = 3.0
        for E, uperp, uz in ((5.0, 0.5, 0.0), (20.0, 0.5, 0.4), (50.0, 0.4, -0.7)):
            config.jet.elastic.CUTOFF_FRAME = "rest"
            _, mu, D, M2 = pi._elastic_moment_factors(0.3, uperp, uz, E)
            self.assertAlmostEqual(D, 0.5 * M2, places=12)
            config.jet.elastic.CUTOFF_FRAME = "lab"
            _, mu, D, M2 = pi._elastic_moment_factors(0.3, uperp, uz, E)
            Q2 = 3.0 * E * mu
            self.assertAlmostEqual(0.5 * M2 - D, 0.5 * weight(Q2) * (Q2 / (Q2 + mu ** 2)) ** 2, places=12)

    def test_drift_is_the_exact_one(self):
        """
        The mean kick along the flow of "flow_sampled" is that of "flow_sampled_exact" within 3% for p.u > 3 mu, where the model is used,
        and the exact one is the moment "flow". The unexpanded edge, q^2 (1 - Delta/E) < Q^2, gives 10 - 40% more in these cases.
        """
        config.jet.elastic.Q_FACTOR, config.jet.elastic.CUTOFF_FRAME = 3.0, "rest"
        rng, T, n = np.random.default_rng(8), 0.3, 3_000_000
        for E, uperp, uz in ((3.0, 0.5, 0.0), (5.0, 0.7, 0.0), (10.0, 0.5, 0.5)):
            _, mu, D, _ = pi._elastic_moment_factors(T, uperp, uz, E)
            moment = uperp * mu ** 2 * D / ((1 - uz) * E)  # per scattering, with the total cross section
            Q2 = pi.momentum_transfer_cutoff(E, mu, uperp, uz) ** 2
            self.assertGreater(E * pi.rest_frame_boost(uperp, uz), 3 * mu)

            k = pi.sample_elastic_kicks_core(n, E, mu, uperp, uz, rng, Q_factor=3.0, frame="rest", K=1.0)
            q_par = np.zeros(n)
            q_par[k["keep"]] = k["q"] * np.cos(k["phi"])
            q_par *= float(np.ravel(k["c_hi"])[0])
            exact = scatter(n, E, (uperp, 0.0, uz), mu, rng)[1] * Q2 / (Q2 + mu ** 2)

            err, err_exact = q_par.std() / np.sqrt(n), exact.std() / np.sqrt(n)
            self.assertLess(abs(exact.mean() - moment), 4 * err_exact, f"E = {E}: {exact.mean()} +- {err_exact} vs {moment}")
            self.assertLess(abs(q_par.mean() - exact.mean()), 4 * np.hypot(err, err_exact) + 0.03 * moment,
                            f"E = {E}: {q_par.mean()} +- {err} vs {exact.mean()} +- {err_exact}")

    def test_unknown_frame(self):
        config.jet.elastic.CUTOFF_FRAME = "nope"
        with self.assertRaises(ValueError):
            pi.momentum_transfer_cutoff(10.0, 0.5, 0.0, 0.0)


if __name__ == "__main__":
    unittest.main()
