"""
Tests for the first-order-in-opacity spectrum (radiation.py), against direct integration over the momentum transfer.

Run from the project root with:
    python -m unittest tests.test_radiation -v
"""
import os
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
import coupling  # noqa: E402
import radiation  # noqa: E402
from tests.fixed_coupling import fixed_coupling  # noqa: E402


def integrand(qx, qy, kx, ky, x, E, mu, u, z0, dz):
    """
    T1 + T2 + T3 + T4 (https://arxiv.org/abs/2406.14628) at one q, integrated over the step, with u_perp = u along x. The paper's formula,
    for a fixed coupling, which is left out.
    """
    kk, ku = kx ** 2 + ky ** 2, kx * u
    lx, ly = kx - qx, ky - qy  # l = k - q
    ll, qq, kq, qu = lx ** 2 + ly ** 2, qx ** 2 + qy ** 2, kx * qx + ky * qy, qx * u
    v2, dlog_v2 = 1.0 / (qq + mu ** 2) ** 2, -2.0 / (qq + mu ** 2)
    RR = qq + mu ** 2 - qu ** 2

    def z_integral(function, rate):
        return dz * function(rate * (z0 + dz / 2)) * np.sinc(rate * dz / (2 * np.pi))
    rate_l, rate_k = ll / (2 * x * E), kk / (2 * x * E)

    t1 = (4 * kq - 2 / (x * E) * (2 * lx * u * kk + 2 * ku * (lx * qx + ly * qy) + kq * qu * (2 * kk - ll) * dlog_v2)) / (kk * ll)
    t2 = ku / (x * E * kk) * (4 + qq * dlog_v2)
    t3 = (-(mu ** 2 * (qu ** 4 + 6 * qu ** 2 * RR - 3 * RR ** 2) - 2 * RR * (qu ** 4 - RR ** 2)) * dlog_v2
          / (4 * RR ** 1.5 * x * E * kk))
    t4 = (kk * (1 - u ** 2) + ku ** 2) / (x * E * kk ** 2) * (RR + qu ** 2) ** 2 / RR ** 1.5
    return v2 * (t1 * (dz - z_integral(np.cos, rate_l)) + t2 * (dz - z_integral(np.cos, rate_k))
                 + (t3 + t4) * z_integral(np.sin, rate_k))


def running_integrand(qx, qy, kx, ky, x, E, mu, u, z0, dz):
    """
    The same with running couplings, to first order in u for T1 and T2. T1 is split into the gluon that was emitted before the scattering,
    C^2 with C = l / l^2, and its interference with emission after it, C.H. T3 and T4 keep the derivative of the Gyulassy-Wang potential.
    """
    kk, ku = kx ** 2 + ky ** 2, kx * u
    lx, ly = kx - qx, ky - qy
    ll, qq, lu, kl, lq, qu = lx ** 2 + ly ** 2, qx ** 2 + qy ** 2, lx * u, kx * lx + ky * ly, lx * qx + ly * qy, qx * u
    xE, h = x * E, 1e-4 * (qq + 1e-3)
    exchange2 = lambda qq: coupling.exchange(qq) ** 2  # noqa: E731
    d_exchange2 = (exchange2(qq + h) - exchange2(np.maximum(qq - h, 0.0))) / (h + np.minimum(h, qq))
    v2, gw_slope = exchange2(qq) / (qq + mu ** 2) ** 2, -2.0 / (qq + mu ** 2)
    slope = gw_slope + d_exchange2 / exchange2(qq)
    RR = qq + mu ** 2 - qu ** 2
    alpha_l, alpha_k = coupling.emission(ll), coupling.emission(kk)

    def z_integral(function, rate):
        return dz * function(rate * (z0 + dz / 2)) * np.sinc(rate * dz / (2 * np.pi))
    potential = -qu * (2 * kk - ll) / (2 * xE) * slope
    c2 = 4 / ll * (1 - 2 * lu / xE + potential)
    ch = -4 / (kk * ll) * (kl * (1 + potential) - kk * lu / xE + ku * lq / xE)
    t2 = ku / (xE * kk) * (4 + qq * slope)
    t3 = (-(mu ** 2 * (qu ** 4 + 6 * qu ** 2 * RR - 3 * RR ** 2) - 2 * RR * (qu ** 4 - RR ** 2)) * gw_slope
          / (4 * RR ** 1.5 * xE * kk))
    t4 = (kk * (1 - u ** 2) + ku ** 2) / (xE * kk ** 2) * (RR + qu ** 2) ** 2 / RR ** 1.5
    return v2 * ((alpha_l * c2 + np.sqrt(alpha_l * alpha_k) * ch) * (dz - z_integral(np.cos, ll / (2 * xE)))
                 + alpha_k * t2 * (dz - z_integral(np.cos, kk / (2 * xE))) + alpha_k * (t3 + t4) * z_integral(np.sin, kk / (2 * xE)))


def cutoff(E, mu, u_perp, factor=3.0):
    """Limit of q as in production (CUTOFF_FRAME "rest")."""
    return np.sqrt(factor * E / np.sqrt(1 - u_perp ** 2) * mu)


def direct(function, x, k, phi, E, mu, u_perp, z0, dz, q_max, n=300, n_angle=900):
    """Integral over q in polar coordinates: Gauss-Legendre in |q|, split at |q| = k and at the kinks of the coupling, and uniform in the angle."""
    angle = 2 * np.pi * (np.arange(n_angle) + 0.5) / n_angle
    t, w = np.polynomial.legendre.leggauss(n)
    total = 0.0
    edges = np.unique(np.clip([0.0, k, coupling.freezing_scale(), coupling.M_C, coupling.M_B, q_max], 0.0, q_max))
    for lo, hi in zip(edges[:-1], edges[1:]):
        q = 0.5 * (lo + hi) + 0.5 * (hi - lo) * t
        val = function(q[:, None] * np.cos(angle), q[:, None] * np.sin(angle), k * np.cos(phi), k * np.sin(phi),
                        x, E, mu, u_perp, z0, dz)
        total += np.sum(0.5 * (hi - lo) * w * q * val.mean(axis=1)) * 2 * np.pi
    return total / (x * (2 * np.pi) ** 2)


class TestSpectrum(unittest.TestCase):
    PHI = np.array([0.0, 0.7, np.pi / 2, 2.5])

    def compare(self, x, k, **kw):
        """
        With a fixed coupling against the paper's formula, and with the running one, where the exchange is frozen up to 4.7 GeV (ALPHA_MAX = 0.27) or
        runs nearly everywhere (0.6).
        """
        with fixed_coupling(0.4):
            self.compare_one(lambda *args: 0.4 ** 3 * integrand(*args), x, k, **kw)
        for alpha_max in (0.27, 0.6):
            with mock.patch.object(config.constants, "ALPHA_MAX", alpha_max):
                self.compare_one(running_integrand, x, k, **kw)

    def compare_one(self, function, x, k, **kw):
        """The formulas with many nodes, then the nodes used in production, relative to the size of T1 (T1 - T4 can cancel)."""
        expected = np.array([direct(function, x, k, phi, **kw) for phi in self.PHI])
        fine = lambda *args: radiation_t1(*args, n_nodes=(400, 500, 100))  # noqa: E731
        radiation_t1 = radiation.t1_harmonics
        with mock.patch.multiple(radiation, t1_harmonics=fine, N_ANGLE=80):
            result = radiation.spectrum(np.array([x]), np.array([k]), self.PHI, **kw)[0, :, 0]
            t1 = radiation.spectrum(np.array([x]), np.array([k]), self.PHI, t234=False, **kw)[0, :, 0]
        self.assertTrue(np.all(result != 0.0))
        message, size = f"x {x}, k {k}, {kw}", max(np.abs(expected).max(), np.abs(t1).max())
        np.testing.assert_allclose(result, expected, atol=5e-4 * size, rtol=0, err_msg=message)  # 4e-4 with two loops: the kinks at m_c and m_b
        result = radiation.spectrum(np.array([x]), np.array([k]), self.PHI, **kw)[0, :, 0]
        # Two loops: 0.8% at ALPHA_MAX = 0.6, where the coupling is steep. Below 0.1% up to ALPHA_MAX = 0.35
        np.testing.assert_allclose(result, expected, atol=(5e-3 if coupling.RUNNING.loops == 1 else 1e-2) * size, rtol=0, err_msg=message)

    def test_direct_integration(self):
        """All terms and harmonics, with and without flow, for short and long steps."""
        for x, k, kw in (
                (0.10, 1.0, dict(E=100.0, mu=0.7, u_perp=0.0, z0=15.0, dz=0.5)),
                (0.10, 3.0, dict(E=100.0, mu=0.7, u_perp=0.4, z0=15.0, dz=0.5)),
                (0.40, 0.8, dict(E=8.0, mu=0.5, u_perp=0.6, z0=10.0, dz=0.5)),  # large flow corrections
                (0.60, 1.5, dict(E=5.0, mu=0.4, u_perp=0.9, z0=3.0, dz=0.2)),
                (0.05, 2.0, dict(E=300.0, mu=0.5, u_perp=0.2, z0=0.0, dz=20.0)),  # the whole path as one step
                (0.30, 1.0, dict(E=20.0, mu=0.35, u_perp=0.3, z0=0.0, dz=0.5))):
            self.compare(x, k, q_max=cutoff(kw["E"], kw["mu"], kw["u_perp"]), **kw)

    def test_split_by_vertex(self):
        """With a fixed coupling, the parts with different scales add up to the paper's formula, at every q."""
        rng = np.random.default_rng(4)
        q, k = rng.normal(size=(2, 2, 200))
        args = (*q, *k, 0.3, 20.0, 0.5, 0.4, 3.0, 0.5)
        with fixed_coupling(0.3):
            np.testing.assert_allclose(running_integrand(*args), 0.3 ** 3 * integrand(*args), rtol=1e-9)

    def test_frozen_exchange(self):
        """The closed angular integrals below the freezing scale are the numerical ones."""
        k, l = np.geomspace(0.5, 10.0, 12)[:, None], np.geomspace(0.01, 14.0, 60)[None, :]
        with mock.patch.object(config.constants, "ALPHA_MAX", 0.2):
            closed = radiation._angular_integrals(k, l, 0.5, 5.0)
            with mock.patch.object(coupling, "freezing_scale", lambda: 0.0), mock.patch.object(radiation, "N_ANGLE", 40):
                for a, b in zip(closed, radiation._angular_integrals(k, l, 0.5, 5.0)):
                    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-13 * np.abs(a).max())

    def test_angular_integrals(self):
        """
        Against the trapezoidal rule in the angle, with all q, only some, or none below the freezing scale. V_n contain the slope of the coupling, which jumps there:
        12 nodes across the jump were off by up to 9%. What is left (0.5%) is from the small jumps at m_c and m_b, which are not split.
        """
        mu, q_max, n = 0.7, 8.0, 200000
        angle = np.pi * (np.arange(n) + 0.5) / n
        for alpha_max in (0.3, 0.4, 0.6):
            with mock.patch.object(config.constants, "ALPHA_MAX", alpha_max):
                q_f = coupling.freezing_scale()
                for k, l in ((0.3 * q_f, 0.4 * q_f), (2.0, 2.3), (2.0, 2.0 + 0.9 * q_f), (3.0, 3.0 + 1.5 * q_f), (6.0, 5.0)):
                    q2 = k ** 2 + l ** 2 - 2.0 * k * l * np.cos(angle)
                    alpha2, slope = coupling.exchange_squared(q2)
                    w, D = 2.0 * np.pi / n * alpha2 * (q2 < q_max ** 2), q2 + mu ** 2
                    s = slope / q2 - 2.0 / D
                    expected = [np.sum(w / D), np.sum(w / D ** 2), np.sum(w * s), np.sum(w * s / D), np.sum(w * s / D ** 2)]
                    result = radiation._angular_integrals(np.array([[k]]), np.array([[l]]), mu, q_max)
                    np.testing.assert_allclose(np.ravel(result), expected, rtol=5e-3, err_msg=f"ALPHA_MAX {alpha_max}, k {k}, l {l}")

    def test_any_cutoff(self):
        """The limit of q is an input: below and above k_perp, and without any relation to E."""
        for q_max in (0.5, 1.4, 1.6, 30.0):
            self.compare(0.2, 1.5, E=40.0, mu=0.5, u_perp=0.4, z0=8.0, dz=0.5, q_max=q_max)

    def test_large_k(self):
        """k_perp above the limit of q: the angle is cut everywhere."""
        x, k, kw = 0.5, 15.0, dict(E=50.0, mu=0.5, u_perp=0.3, z0=0.5, dz=0.5)
        kw["q_max"] = cutoff(kw["E"], kw["mu"], kw["u_perp"])
        self.assertGreater(k, kw["q_max"])
        self.compare(x, k, **kw)

    def test_steps_add_up(self):
        """Many steps give the same as one: the z integral is exact. Summed over k_perp and x like an emission probability."""
        x, k = np.geomspace(0.02, 0.6, 12), np.geomspace(0.7, 20.0, 15)
        kw = dict(E=100.0, mu=0.6, u_perp=0.3, q_max=cutoff(100.0, 0.6, 0.3))
        steps = [radiation.spectrum(x, k, self.PHI, z0=0.5 * i, dz=0.5, **kw) for i in range(40)]
        once = radiation.spectrum(x, k, self.PHI, z0=0.0, dz=20.0, **kw)
        weight = k[:, None, None] ** 2 * x
        np.testing.assert_allclose((np.sum(steps, axis=0) * weight).sum(axis=(0, 2)), (once * weight).sum(axis=(0, 2)), rtol=3e-3)

    def test_nodes_are_enough(self):
        """Nodes of the l integral and of the angle, up to high energies, long paths and strong flow, for any ALPHA_MAX: the freezing scale moves over the nodes."""
        for alpha_max in (0.27, 0.32, 0.36, 0.38, 0.40, 0.42, 0.46, 0.51, 0.57, 0.62):
            for E, mu, u, z0 in ((10.0, 0.35, 0.0, 5.0), (100.0, 0.7, 0.5, 15.0), (500.0, 0.35, 0.0, 60.0), (500.0, 0.9, 0.95, 5.0)):
                with self.subTest(alpha_max=alpha_max, E=E), mock.patch.object(config.constants, "ALPHA_MAX", alpha_max):
                    self.check_nodes(E, mu, u, z0)

    def check_nodes(self, E, mu, u, z0):
        E_cut = radiation.cut_energy(E, u)
        x, k = np.geomspace(1.5 * mu / E_cut, 0.9, 25), np.geomspace(mu, E_cut / 2, 25)
        _, _, lo, hi, ok = radiation.kinematic_domain(x, E, mu, u)
        ik, ix = np.nonzero(ok & (k[:, None] > lo) & (k[:, None] ** 2 < hi))
        args = x, k, ix, ik, E, mu, u, z0, 0.5, cutoff(E, mu, u)
        few = np.array(radiation.t1_harmonics(*args))
        with mock.patch.object(radiation, "N_ANGLE", 24):
            many = np.array(radiation.t1_harmonics(*args, n_nodes=(400, 500, 100)))
        weight = k[ik] ** 2
        for a, b in zip(few, many):
            self.assertLessEqual(abs(((a - b) * weight).sum()), 2e-3 * np.abs(b * weight).sum())
            self.assertLessEqual((np.abs(a - b) * weight).sum(), 1e-2 * np.abs(b * weight).sum())

    def test_three_variables(self):
        """With a fixed coupling, T1 depends only on k / mu, q_max / mu and z mu^2 / (x E), up to prefactors. Thin step."""
        self.enterContext(fixed_coupling(0.3))
        kappa, eps, zeta = 2.5, 60.0, 1.3
        reduced = []
        for x, mu, u in ((0.1, 0.3, 0.2), (0.3, 0.9, 0.5), (0.2, 0.5, 0.97)):
            E = eps * mu * np.sqrt(1 - u ** 2)
            z = zeta * x * E / mu ** 2
            A0, A1 = radiation.t1_harmonics(np.array([x]), np.array([kappa * mu]), [0], [0], E, mu, u, z, 1e-4 * z,
                                            cutoff(E, mu, u))
            reduced.append([A0[0] * mu ** 4 / (1e-4 * z), A1[0] * x * E * mu ** 3 / (u * 1e-4 * z)])
        np.testing.assert_allclose(reduced, reduced[:1] * 3, rtol=1e-9)


class TestFastCosine(unittest.TestCase):
    def test_equals_plain_version(self):
        """Short and long steps, down to a phase of zero: both branches, with and without the reduction of the sinc."""
        rng = np.random.default_rng(1)
        for scale, dz in ((1e-3, 0.5), (1.0, 0.5), (50.0, 0.5), (50.0, 20.0)):
            rate = rng.random((7, 96)) * scale
            rate[0, :3] = 0.0, 1e-30, scale
            fast = radiation._cos_average(rate, 12.0, dz, np.empty((4,) + rate.shape))
            np.testing.assert_allclose(fast, radiation._cos_average(rate, 12.0, dz), atol=2e-12, rtol=0)

    def test_order_of_points(self):
        """The points are done in blocks. Neither the order nor the blocks change the result."""
        x, k, kw = np.geomspace(0.05, 0.6, 20), np.geomspace(0.6, 8.0, 30), dict(E=40.0, mu=0.5, u_perp=0.3, z0=20.0, dz=0.5, q_max=8.0)
        ik, ix = (a.ravel() for a in np.indices((30, 20)))
        ref = np.array([radiation.t1_harmonics(x, k, ix[i:i + 1], ik[i:i + 1], **kw) for i in range(len(ik))])[:, :, 0].T
        for order in (np.arange(len(ik)), np.random.default_rng(2).permutation(len(ik))):
            out = np.array(radiation.t1_harmonics(x, k, ix[order], ik[order], **kw))
            np.testing.assert_allclose(out, ref[:, order], atol=1e-12 * np.abs(ref).max(), rtol=0)


class TestKinematics(unittest.TestCase):
    def test_threshold(self):
        """There is radiation only for p . u > 2 sqrt(2) mu, with any flow."""
        x, k = np.linspace(0.01, 0.99, 99), np.geomspace(0.5, 2.0, 400)
        for u in (0.0, 0.8):
            for factor, radiates in ((0.5, False), (0.99, False), (1.05, True)):
                E = factor * 2 * np.sqrt(2) * 0.5 * np.sqrt(1 - u ** 2)
                s = radiation.spectrum(x, k, np.array([0.3]), E=E, mu=0.5, u_perp=u, z0=5.0, dz=0.5, q_max=1.5)
                self.assertEqual(bool(np.any(s)), radiates)
                self.assertTrue(np.all(np.isfinite(s)))

    def test_scalars_and_arrays(self):
        out = radiation.kinematic_domain(0.3, 20.0, 0.5, 0.0)
        self.assertEqual([type(v) for v in out], [float] * 4 + [bool])
        arrays = radiation.kinematic_domain(np.array([0.3, 0.001]), 20.0, 0.5, 0.0)
        np.testing.assert_array_equal(arrays[4], [True, False])
        self.assertAlmostEqual(arrays[3][0], out[3])


if __name__ == "__main__":
    unittest.main()
