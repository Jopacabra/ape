"""
Tests for the formation-time ordered radiation model (RAD_MODEL "tauf_aniso_nn").

Most of them replace the spectrum of radiation.py by a simple analytic one and use a uniform "brick" medium. The spectrum itself
is tested in tests/test_radiation.py.

Requires a user_config.yml in the project root, as for the other tests. Run from the project root with:
    python -m unittest tests.test_tauf_radiation -v
"""
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
import coupling  # noqa: E402
import hard_particles  # noqa: E402
import plasma  # noqa: E402
import plasma_interaction as pi  # noqa: E402
import parton_evolution  # noqa: E402

from radiation import kinematic_domain, spectrum  # noqa: E402


def stub_spectrum(x, k_perp, phi, E, mu, u_perp, z0, dz, q_max, t234=True):
    """
    Analytic stand-in for radiation.spectrum. Positive, anisotropic:
    A0 * (1 + 0.8 * u_perp * cos(phi)), with A0 ~ dz (1 - cos(omega_k z)) / (x k^2), and a fixed coupling ALPHA_MAX.
    """
    k, phi, x = np.asarray(k_perp)[:, None, None], np.asarray(phi)[None, :, None], np.asarray(x)[None, None, :]
    A0 = dz * (1.0 - np.cos(k ** 2 / (2 * x * E) * (z0 + dz / 2))) / (x * k ** 2) * 2e-2 * config.constants.ALPHA_MAX ** 3
    grid = A0 * (1.0 + 0.8 * u_perp * np.cos(phi))
    _, _, kmin, kmax2, valid = kinematic_domain(x, E, mu, u_perp)
    return np.where(valid & (k > kmin) & (k ** 2 < kmax2), grid, 0.0)


def use_spectrum(test, function):
    """Replace the spectrum for the duration of a test."""
    patch = mock.patch.object(pi, "spectrum", function)
    patch.start()
    test.addCleanup(patch.stop)


class BrickMedium:
    """Uniform static brick of radius rmax (fm) with constant flow u (lab frame 3-vector)."""
    def __init__(self, T=0.35, u=(0.0, 0.0, 0.0), rmax=5.0, tau0=0.37, tauf=20.0):
        self.T, self.u, self.rmax, self.tau0, self.tauf = T, np.asarray(u, float), rmax, tau0, tauf

    def _inside(self, point):
        return np.hypot(point[1], point[2]) < self.rmax

    def temp(self, point):
        return np.array([self.T if self._inside(point) else 0.0])

    def x_vel(self, point):
        return np.array([self.u[0] if self._inside(point) else 0.0])

    def y_vel(self, point):
        return np.array([self.u[1] if self._inside(point) else 0.0])

    def z_vel(self, point):
        return np.array([self.u[2] if self._inside(point) else 0.0])


def make_gluon(E=50.0, direction=(1.0, 0.0, 0.0), t=0.4):
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    p = E * d
    return hard_particles.Particle(id=21, px=p[0], py=p[1], pz=p[2], t=t, x=0.0, y=0.0, z=0.0,
                                   col=101, acol=102, tag=0, status=1)


class TestShellAccumulator(unittest.TestCase):
    """Tests that fill the shells by hand use FRAME "current": "step" draws the emission from the recorded steps (TestStepFrame)."""
    def setUp(self):
        self.rng = np.random.default_rng(12345)
        use_spectrum(self, stub_spectrum)

    def test_rotation_into_birth_frame(self):
        """Accumulated phi-profile must peak at the angle of u_perp in the fixed birth basis."""
        u = np.array([0.0, 0.3, 0.4])  # perpendicular to a parton moving along +x
        medium = BrickMedium(u=u)
        particle = make_gluon(direction=(1, 0, 0))
        acc = pi.ShellAccumulator(particle, rng=self.rng, n_phi=32)
        for _ in range(5):
            acc.accumulate(particle, medium, dt=0.1)
            particle.prop(dt=0.1)
        profile = acc.counts.sum(axis=(0, 2))
        first_harmonic = np.sum(profile * np.exp(1j * acc.phi))
        psi_expected = np.arctan2(np.dot(u, acc.e_y), np.dot(u, acc.e_x))
        self.assertAlmostEqual(float(np.angle(first_harmonic)), float(psi_expected), places=6)

    def test_release_cadence(self):
        """Exactly the shells with RELEASE_PHASE * tau_f <= L are released and zeroed; the rest keep their counts."""
        medium = BrickMedium()
        particle = make_gluon()
        acc = pi.ShellAccumulator(particle, rng=self.rng)
        for _ in range(10):
            acc.accumulate(particle, medium, dt=0.1)
            particle.prop(dt=0.1)
        L = particle.t - acc.t_birth
        due = L >= acc.window
        before = acc.counts.copy()
        acc.release_due(particle)
        self.assertTrue(np.all(acc.counts[:, :, :][np.broadcast_to(due[:, None, :], acc.counts.shape)] == 0.0))
        not_due = np.broadcast_to(~due[:, None, :], acc.counts.shape)
        np.testing.assert_array_equal(acc.counts[not_due], before[not_due])
        # Next release of released shells lies strictly in the future, on the window lattice
        self.assertTrue(np.all(acc.next_release[due] > L))
        ratio = acc.next_release[due] / acc.window[due]
        np.testing.assert_allclose(ratio, np.round(ratio), atol=1e-9)

    def test_gluon_emits_the_softer_gluon(self):
        """g -> g g ends at x = 1/2, q -> q g does not. Below, the truncation changes nothing: the rates differ by the colour factor."""
        medium, E, accs = BrickMedium(), 50.0, {}
        for pid in (21, 1):
            particle = make_gluon(E=E)
            particle.id = pid
            accs[pid] = pi.ShellAccumulator(particle, rng=self.rng)
            for _ in range(10):
                accs[pid].accumulate(particle, medium, dt=0.1)
                particle.prop(dt=0.1)
        edges = accs[21].w_edges
        below, above = edges[1:] <= E / 2, edges[:-1] >= E / 2
        self.assertTrue(above.any() and (~below & ~above).any())  # the shell that contains E / 2 is filled in part
        np.testing.assert_allclose(accs[21].counts[..., below], 9 / 4 * accs[1].counts[..., below], rtol=1e-12)
        self.assertEqual(np.abs(accs[21].counts[..., above]).max(), 0.0)
        self.assertGreater(accs[1].counts[..., above].max(), 0.0)

    def test_emitter_stays_the_harder_gluon(self):
        """With recoil, a gluon keeps at least half of the energy it has at the release."""
        particle = make_gluon(E=100.0)
        acc = pi.ShellAccumulator(particle, rng=self.rng, frame="current")
        acc.last_mu, energies, recoil = 0.4, [], acc._recoil
        acc._recoil = lambda p, t, change: (energies.append(np.linalg.norm(p.p3)), recoil(p, t, change))
        n = 0
        for _ in range(100):
            particle.px, particle.py, particle.pz = 100.0, 0.0, 0.0
            acc.counts[:, :, acc.w > 20.0] = 0.05
            energies.clear()
            for E, emission in zip(energies, acc.release_all(particle)):
                self.assertLess(np.linalg.norm(emission["k"]), 0.5 * E)
                n += 1
        self.assertGreater(n, 100)

    def _valid_cell(self, acc, E, mu):
        """Index (ik, iw) of a cell well inside the kinematic domain."""
        for iw in range(acc.n_omega):
            for ik in range(acc.n_kperp):
                w, k = acc.w_edges[iw], acc.k_edges[ik]
                w2, k2 = acc.w_edges[iw + 1], acc.k_edges[ik + 1]
                _, _, kmin, kmax2, ok = kinematic_domain(w / E, E, mu, u_perp=0.0)
                if ok and w2 < 0.3 * E and k > kmin and k2 ** 2 < 0.5 * kmax2 and k2 < 0.5 * w:
                    return ik, iw
        raise RuntimeError("No valid cell")

    def test_poisson_mean(self):
        """Mean number of emitted gluons equals the released expected number when kinematics never reject."""
        particle = make_gluon(E=100.0)
        acc = pi.ShellAccumulator(particle, rng=self.rng, frame="current")
        acc.last_mu = 0.5
        ik, iw = self._valid_cell(acc, 100.0, 0.5)
        N = 0.7
        trials = 20000
        counts = []
        for _ in range(trials):
            acc.counts[:] = 0.0
            acc.counts[ik, :, iw] = N / acc.n_phi
            counts.append(len(acc.release_all(particle)))
            particle.px, particle.py, particle.pz = 100.0, 0.0, 0.0  # undo the recoil
        mean = np.mean(counts)
        self.assertLess(abs(mean - N), 4 * np.sqrt(N / trials))
        self.assertEqual(acc.n_kin_lost, 0)

    def test_negative_part_clipped_and_recorded(self):
        particle = make_gluon(E=100.0)
        acc = pi.ShellAccumulator(particle, rng=self.rng, frame="current")
        acc.last_mu = 0.5
        ik, iw = self._valid_cell(acc, 100.0, 0.5)
        acc.counts[ik, :, iw] = 0.2 / acc.n_phi
        acc.counts[ik, :, iw + 1] = -0.1 / acc.n_phi
        mask = np.zeros((acc.n_kperp, acc.n_omega), bool)
        mask[ik, iw] = mask[ik, iw + 1] = True
        acc._release(mask, particle, at_exit=False)
        self.assertAlmostEqual(acc.N_released, 0.2, places=12)
        self.assertAlmostEqual(acc.neg_clipped, 0.1, places=12)
        acc.counts[ik, :, iw + 1] = -0.05 / acc.n_phi
        acc.release_all(particle)
        self.assertAlmostEqual(acc.neg_exit, 0.05, places=12)

    def test_energy_budget(self):
        """Released gluons always leave the parent sqrt(2) mu, by the kinematic limits, and the parent pays for all of them."""
        E = 20.0
        particle = make_gluon(E=E)
        acc = pi.ShellAccumulator(particle, rng=self.rng, frame="current")
        acc.last_mu = 0.4
        acc.counts[:, :, acc.w > 0.2 * E] = 5.0  # absurdly many hard gluons
        for _ in range(50):
            spent = sum(np.linalg.norm(e["k"]) for e in acc.release_all(particle))
            self.assertGreater(spent, 0.0)
            self.assertAlmostEqual(spent + np.linalg.norm(particle.p3), E, places=9)
            self.assertGreaterEqual(np.linalg.norm(particle.p3), np.sqrt(2.0) * acc.last_mu - 1e-9)
            acc.counts[:, :, acc.w > 0.2 * E] = 5.0
            particle.px, particle.py, particle.pz = E, 0.0, 0.0
        self.assertGreater(acc.n_kin_lost, 0)

    def test_what_recoil_closes_is_dropped(self):
        """
        Shells filled at one energy and released at a lower one give the number that filling them at the lower energy would have given,
        and none is moved into the region that is still open.
        """
        E, E_now, medium = 100.0, 60.0, BrickMedium(T=0.3)

        def flat(x, k_perp, phi, **kw):  # dN/(dx d^2k) such that all shells matter, independent of the energy at fixed omega
            return np.ones((len(k_perp), len(phi), len(x))) * 1e-3 * kw["E"] / 100.0

        def fill(energy):
            particle = make_gluon(E=E)
            acc = pi.ShellAccumulator(particle, rng=self.rng, frame="current", n_kperp=24, n_omega=40)  # fine: the edges are averaged over 4 nodes
            particle.px = energy
            acc.accumulate(particle, medium, dt=0.1)
            return acc, particle
        use_spectrum(self, flat)
        full, particle = fill(E)
        np.testing.assert_allclose(full._filled_at(np.zeros_like(full.filled, bool))[full.filled > 0], E, rtol=1e-12)
        still_open = fill(E_now)[0].counts
        scale, trials = 6.0 / full.counts.sum(), 3000  # 6 gluons on average
        counts, filled, filled_E = full.counts * scale, full.filled.copy(), full.filled_E.copy()
        full.last_mu, n, soft = pi.mu_DeBye(0.3), 0, 0
        with mock.patch.object(config.jet.tauf, "RECOIL", False):  # only the energy given here matters
            for _ in range(trials):
                full.counts, full.filled, full.filled_E = counts.copy(), filled.copy(), filled_E.copy()
                particle.px = E_now
                omega = np.array([np.linalg.norm(e["k"]) for e in full.release_all(particle)])
                self.assertTrue(np.all(omega < 0.5 * E_now))
                n, soft = n + omega.size, soft + np.sum(omega < full.w_edges[30])
        for got, expected in ((n, still_open.sum()), (soft, still_open[..., :30].sum())):
            expected *= scale * trials
            self.assertLess(abs(got - expected), 4 * np.sqrt(expected) + 0.01 * expected)
        self.assertLess(still_open.sum() * scale, 0.7 * 6.0)  # recoil has closed a good part
        self.assertGreater(full.n_kin_lost, 0.2 * trials)

    def test_soft_parent_radiates_up_to_the_kinematic_limit(self):
        """There is no lower limit to the parent's energy besides the one in kinematic_domain, and E / 2 for a gluon."""
        E, mu = 4.0, 0.4
        for pid, limit in ((1, E - np.sqrt(2.0) * mu), (21, 0.5 * E)):
            particle = make_gluon(E=E)
            particle.id = pid
            acc = pi.ShellAccumulator(particle, rng=self.rng, frame="current")
            acc.last_mu = mu
            hardest = 0.0
            for _ in range(300):
                acc.counts[:, :, acc.w > 0.4 * E] = 0.02
                hardest = max([hardest] + [np.linalg.norm(e["k"]) for e in acc.release_all(particle)])
                particle.px, particle.py, particle.pz = E, 0.0, 0.0
            self.assertLess(hardest, limit)
            self.assertGreater(hardest, 0.9 * limit)

    def test_current_frame_follows_parent(self):
        """With FRAME='current', emissions are collinear-ish to the parent's direction at release."""
        particle = make_gluon(E=100.0, direction=(1, 0, 0))
        acc = pi.ShellAccumulator(particle, rng=self.rng, frame="current")
        acc.last_mu = 0.5
        ik, iw = self._valid_cell(acc, 100.0, 0.5)
        new_dir = np.array([0.0, 1.0, 0.0])
        particle.px, particle.py, particle.pz = 100.0 * new_dir
        acc.counts[ik, :, iw] = 3.0 / acc.n_phi
        emissions = acc.release_all(particle)
        self.assertGreater(len(emissions), 0)
        for k in (e["k"] for e in emissions):
            self.assertGreater(np.dot(k / np.linalg.norm(k), new_dir), 0.5)

    def test_budget_in_a_flowing_medium(self):
        """The parent keeps sqrt(2) mu in the rest frame of the fluid where the gluon appears, now and at all times since then."""
        E, mu, u = 20.0, 0.4, np.array([0.5, 0.5, 0.0])
        n, gamma = 0, 1.0 / np.sqrt(1.0 - u @ u)
        for _ in range(100):
            particle = make_gluon(E=E)
            acc = pi.ShellAccumulator(particle, rng=self.rng, frame="current")
            acc.last_mu, acc.max_boost = mu, gamma * (1.0 - u[0])
            acc.flow.append((particle.t, u))
            for direction in ((0.8, 0.6, 0.0), (1.0, 0.0, 0.0)):  # for a while the parent has less energy in that frame
                particle.prop(dt=1.0)
                particle.px, particle.py, particle.pz = E * np.array(direction)
                acc.path.update(particle)
            acc.counts[:, :, acc.w > 0.2 * E] = 0.02
            n += len(acc.release_all(particle))
            p = np.array(acc.path.p)
            self.assertGreaterEqual((gamma * (np.linalg.norm(p, axis=1) - p @ u)).min(), np.sqrt(2.0) * mu * (1 - 1e-8))
        self.assertGreater(n, 50)

    def test_emission_point(self):
        """Gluons appear c_1 tau_f after their window opened, on the parent's path, whenever they are released: tau_f is their own."""
        particle = make_gluon(E=100.0)
        acc = pi.ShellAccumulator(particle, rng=self.rng, frame="birth")
        acc.last_mu = 0.5
        ik, iw = self._valid_cell(acc, 100.0, 0.5)
        tauf, n_seen = acc.tauf[ik, iw], 0
        dt = 0.37 * tauf
        for step in range(60):
            particle.prop(dt=dt)
            # A kick changes the direction of the path, but not the energy. This also undoes the recoils.
            particle.px, particle.py = 100.0 * np.cos(0.01 * step), 100.0 * np.sin(0.01 * step)
            acc.counts[ik, :, iw] += 1.0 / acc.n_phi
            for e in acc.release_due(particle):
                window = np.floor((particle.t - acc.t_birth) / acc.window[ik, iw]) - 1  # the one that just closed
                own = pi.formation.formation_point((0.0, 0.0, 0.0, 0.0), *pi.formation.daughters(100.0 * acc.e_z, e["k"], np.zeros(3)))[0]
                self.assertAlmostEqual(e["x"][0] - acc.t_birth, window * 2 * np.pi * tauf + acc.c1 * own, places=9)
                self.assertTrue(0.5 < own / tauf < 2.0)  # those of the shell, up to its width
                before = [x for x in acc.path.x if x[0] <= e["x"][0] + 1e-12][-1]  # the emission is a point of the path
                np.testing.assert_allclose(e["x"], before, atol=1e-9)
                n_seen += 1
        self.assertGreater(n_seen, 10)

    def test_windows_closed_before_the_medium(self):
        """Shells that start after birth are in the middle of a window, and emit nothing before they start."""
        particle = make_gluon(E=100.0)
        particle.prop(dt=0.36)
        acc = pi.ShellAccumulator(particle, rng=self.rng)
        L = particle.t - acc.t_birth
        self.assertTrue(np.all((acc.opened <= L) & (L < acc.next_release)))
        ratio = acc.next_release / acc.window
        np.testing.assert_allclose(ratio, np.round(ratio), atol=1e-9)
        self.assertTrue((acc.opened > 0).any() and (acc.opened == 0).any())
        times = [acc._emission_time(i, j, acc._momentum(acc.w[j], 0.3, acc.k[i])) for i in range(acc.n_kperp)
                 for j in range(acc.n_omega) if acc.k[i] < acc.w[j]]
        self.assertGreaterEqual(min(times), particle.t)


class TestStepFrame(unittest.TestCase):
    """FRAME "step": an N_1 gluon is emitted in the step that it comes from, around the parent's direction there."""
    def setUp(self):
        self.rng = np.random.default_rng(77)
        use_spectrum(self, stub_spectrum)

    def _turning(self, directions, medium, per_direction=4, dt=0.1, E=100.0, **kw):
        """A gluon that turns between groups of steps, by any angle. Returns the parton, its shells, and the N_1 added in every step."""
        particle = make_gluon(E=E, direction=directions[0])
        acc = pi.ShellAccumulator(particle, rng=self.rng, frame="step", **kw)
        added = []
        for direction in np.repeat(np.asarray(directions, float), per_direction, axis=0):
            particle.px, particle.py, particle.pz = E * direction / np.linalg.norm(direction)
            acc.path.update(particle)
            before = acc.counts.copy()
            acc.accumulate(particle, medium, dt=dt)
            added.append(acc.counts - before)
            particle.prop(dt=dt)
        return particle, acc, added

    def test_axes_turn_with_the_parton(self):
        """_momentum gives phi relative to _transverse_axes, at any angle, also for a hard scattering that moves."""
        for source in ((0.0, 0.0, 0.0), (0.2, -0.3, 0.4)):
            particle = make_gluon(E=50.0, direction=(1.0, 0.2, -0.1))
            particle.source_frame = np.array(source)
            acc = pi.ShellAccumulator(particle, rng=self.rng, frame="step")
            np.testing.assert_allclose(acc._transverse_axes(acc.e_z), [acc.e_x, acc.e_y], atol=1e-12)
            for _ in range(20):
                d = self.rng.normal(size=3)
                d /= np.linalg.norm(d)
                e_x, e_y = acc._transverse_axes(d)
                np.testing.assert_allclose(np.array([e_x, e_y, d]) @ np.array([e_x, e_y, d]).T, np.eye(3), atol=1e-12)
                k = acc._momentum(30.0, 0.7, 1e-3, d)
                self.assertAlmostEqual(np.arctan2(k @ e_y, k @ e_x), 0.7, places=3)

    def test_emitted_in_the_step_it_comes_from(self):
        """
        The parton turns by 120 degrees. Every gluon is on the path, with a k_perp of its shells around the direction in its step, and the
        steps get their share of the gluons: the same as turning the spectrum of each step and sampling the sum.
        """
        directions = np.array([[1.0, 0.0, 0.0], [-0.5, np.sqrt(0.75), 0.0]])
        particle, acc, added = self._turning(directions, BrickMedium(T=0.3))
        counts, start, expected = acc.counts * 4.0 / acc.counts.sum(), acc.path.x[0][0], np.array([a.sum() for a in added])
        n, trials = np.zeros(len(added)), 400
        with mock.patch.object(config.jet.tauf, "RECOIL", False):
            for _ in range(trials):
                acc.counts, acc.first_step[:] = counts.copy(), 0
                for e in acc.release_all(particle):
                    step = int((e["x"][0] - start) / 0.1)
                    n[step] += 1
                    axis, k = directions[step // 4], e["k"]
                    self.assertGreater(k @ axis, 0.0)
                    self.assertGreater(np.linalg.norm(np.cross(k, axis)), pi.mu_DeBye(0.3) * (1 - 1e-9))
                    on_path = 0.1 * (min(step, 4) * directions[0] + max(step - 4, 0) * directions[1]) + (e["x"][0] - start - 0.1 * step) * axis
                    np.testing.assert_allclose(e["x"][1:], on_path, atol=1e-9)
        expected *= n.sum() / expected.sum()
        self.assertGreater(n.sum(), 3.0 * trials)
        self.assertLess(np.sum((n - expected) ** 2 / expected), 26.0)  # chi^2 with 7 degrees of freedom, p = 5e-4

    def test_flow_asymmetry_after_a_turn(self):
        """The gluons lean towards the local u_perp, whatever way the parton has turned. In the plane of birth, this azimuth is wrong or undefined."""
        u = np.array([0.35, 0.3, 0.4])
        for direction in ([0.0, 1.0, 0.0], [-0.8, 0.6, 0.0], [-0.6, 0.0, 0.8]):
            d = np.array(direction)
            particle, turned, _ = self._turning([[1.0, 0.0, 0.0], d], BrickMedium(T=0.3, u=u), n_phi=32)
            late = sum(step for _, _, step in turned.steps[4:]).astype(float)  # only what came after the turn
            turned.steps[:4] = [(a, b, 0.0 * step) for a, b, step in turned.steps[:4]]
            u_perp = u - (u @ d) * d
            total, n = np.zeros(3), 0
            counts = late * 20.0 / late.sum()
            with mock.patch.object(config.jet.tauf, "RECOIL", False):
                for _ in range(250):
                    turned.counts, turned.first_step[:] = counts.copy(), 0
                    for e in turned.release_all(particle):
                        k = e["k"] - (e["k"] @ d) * d
                        total += k / np.linalg.norm(k)
                        n += 1
            mean, size = total / n, np.linalg.norm(u_perp) / np.sqrt(1.0 - (u @ d) ** 2)  # u_perp where the fluid has no velocity along the parton
            expected = 0.4 * size * u_perp / np.linalg.norm(u_perp)  # <cos(phi)> of 1 + 0.8 u_perp cos(phi)
            np.testing.assert_allclose(mean, expected, atol=5.0 / np.sqrt(2.0 * n))

    def test_windows_do_not_share_steps(self):
        """A gluon comes from a step of the window that is being released, not from an earlier one."""
        particle = make_gluon(E=100.0)
        acc = pi.ShellAccumulator(particle, rng=self.rng, frame="step")
        n = 0
        for _ in range(40):
            acc.accumulate(particle, BrickMedium(T=0.3, rmax=50.0), dt=0.1)
            particle.prop(dt=0.1)
            first, L = acc.first_step.copy(), particle.t - acc.t_birth
            due = L >= acc.next_release
            opened = np.array([acc.steps[i][0] if i < len(acc.steps) else np.inf for i in first[due]])
            emissions = acc.release_due(particle)
            np.testing.assert_array_equal(acc.first_step[due], len(acc.steps))
            np.testing.assert_array_equal(acc.first_step[~due], first[~due])
            for e in emissions:
                self.assertGreaterEqual(e["x"][0], opened.min())
                self.assertLessEqual(e["x"][0], particle.t)
                n += 1
        self.assertGreater(n, 0)

    def test_vacuum_radiation_keeps_its_time_and_axis(self):
        """N_0 appears c_1 tau_f after its window opened, whatever FRAME is. N_1 of the same shells follows its steps."""
        n = {True: 0, False: 0}
        self.enterContext(mock.patch.object(config.jet.tauf, "N0_GTOQQ", False))
        for _ in range(150):
            particle = make_gluon(E=60.0, t=config.jet.TAU_PROD)
            acc = pi.ShellAccumulator(particle, rng=self.rng, vacuum=True, tau0=0.0, frame="step")
            particle.prop(dt=2.0)
            start = particle.t
            for _ in range(5):
                acc.accumulate(particle, BrickMedium(T=0.3, rmax=50.0), dt=0.1)
                particle.prop(dt=0.1)
            with mock.patch.object(config.jet.tauf, "RECOIL", False):
                for e in acc.release_all(particle):
                    n[e["vacuum"]] += 1
                    if not e["vacuum"]:
                        self.assertTrue(start <= e["x"][0] <= particle.t)
                        continue
                    own = pi.formation.formation_point((0.0,) * 4, *pi.formation.daughters(60.0 * acc.e_z, e["k"], np.zeros(3)))[0]
                    waits = e["x"][0] - acc.t_birth - acc.opened  # after the release, which lifts the screening
                    self.assertLess(np.abs(waits - own).min(), 1e-6)
        self.assertGreater(min(n.values()), 20)


class TestParentPath(unittest.TestCase):
    def test_interpolation_and_recoil(self):
        particle = make_gluon(E=10.0)
        path = pi.ParentPath(particle)
        for _ in range(3):
            particle.prop(dt=0.1)
            path.update(particle)
        t0, dp = path.x[0][0], np.array([-1.0, 0.5, 0.0])
        x, p = path.at(t0 + 0.15)
        np.testing.assert_allclose(x - path.x[0], [0.15, 0.15, 0.0, 0.0], atol=1e-12)
        change = lambda q: q + dp
        path.recoil(t0 + 0.15, change)
        np.testing.assert_allclose(path.at(t0 + 0.14)[1], p, atol=1e-12)
        for t in (0.15, 0.17, 0.25, 0.3, 5.0):
            np.testing.assert_allclose(path.at(t0 + t)[1], p + dp, atol=1e-12)
        self.assertEqual(len(path.momenta_since(t0 + 0.15)), 3)
        path.recoil(t0 + 5.0, change)  # not yet reached: applied now
        np.testing.assert_allclose(path.at(t0 + 0.25)[1], p + dp, atol=1e-12)
        np.testing.assert_allclose(path.at(t0 + 0.3)[1], p + 2 * dp, atol=1e-12)


class TestMediumRecoil(unittest.TestCase):
    """The scattering centres take up the momentum that a medium-induced emission needs, but no energy in their rest frame."""
    def test_fluid_at_rest(self):
        E, x, kperp = 50.0, 0.3, 1.2
        p = np.array([E, 0.0, 0.0])
        k = np.array([np.sqrt((x * E) ** 2 - kperp ** 2), kperp, 0.0])
        new = pi.medium_recoil(p, k, np.zeros(3))
        self.assertAlmostEqual(np.linalg.norm(new), (1 - x) * E, places=12)
        np.testing.assert_allclose(np.cross(new, p - k), 0.0, atol=1e-10)
        q = np.linalg.norm(new + k - p)
        self.assertAlmostEqual(q / (kperp ** 2 / (2 * x * (1 - x) * E)), 1.0, places=2)  # the longitudinal transfer of GLV

    def test_frame_independent(self):
        """Seen from any frame, the recoil is the one of the fluid's rest frame, and p.u is conserved."""
        rng = np.random.default_rng(3)
        for _ in range(50):
            p, k, u = rng.normal(size=(4, 3)) * 20.0, rng.normal(size=3), rng.uniform(-0.5, 0.5, 3)
            at_rest = pi.medium_recoil(p, k, np.zeros(3))
            moving = pi.medium_recoil(pi.boost_momentum(p, -u), pi.boost_momentum(k, -u), u)
            np.testing.assert_allclose(moving, pi.boost_momentum(at_rest, -u), rtol=1e-9, atol=1e-9)
            energy = lambda a: np.linalg.norm(a, axis=-1)
            np.testing.assert_allclose(energy(at_rest) + energy(k), energy(p), rtol=1e-12)


class TestEvolveWithShells(unittest.TestCase):
    def setUp(self):
        use_spectrum(self, stub_spectrum)
        self._saved = (config.jet.RAD_MODEL, config.jet.COL_MODEL, config.jet.tauf.VACUUM)
        config.jet.tauf.VACUUM = False
        config.jet.RAD_MODEL = "tauf_aniso_nn"
        config.jet.COL_MODEL = "None"

    def tearDown(self):
        config.jet.RAD_MODEL, config.jet.COL_MODEL, config.jet.tauf.VACUUM = self._saved

    def test_energy_conservation_and_exit_flush(self):
        """The energy in the fluid's rest frame is conserved exactly, also with elastic kicks; exit flush and diagnostics run."""
        self.addCleanup(setattr, config.jet.thermalization, "ENABLED", config.jet.thermalization.ENABLED)
        config.jet.thermalization.ENABLED = False
        rng = np.random.default_rng(7)
        u = np.array([0.1, 0.4, 0.2])
        medium = BrickMedium(T=0.4, u=u, rmax=3.0)
        p_dot_u = lambda p: np.linalg.norm(p) - p @ u
        for config.jet.COL_MODEL in ("None", "flow_sampled_exact"):
            for frame in ("step", "current", "birth"):
                n = 0
                for E in (10.0, 60.0):
                    for _ in range(5):
                        particle = make_gluon(E=E, direction=(1, 0, 0), t=config.jet.TAU_PROD)
                        start = p_dot_u(particle.p3)
                        with mock.patch.object(config.jet.tauf, "FRAME", frame):
                            momenta, coords, _ = parton_evolution.evolve_particle(particle, medium, rng=rng)
                        self.assertEqual(len(momenta), len(coords))
                        self.assertAlmostEqual(p_dot_u(particle.p3) + sum(p_dot_u(k) for k in momenta), start, places=8)
                        n += len(momenta)
                self.assertGreater(n, 0)
                self.assertGreater(particle.rad_N_released, 0.0)
                self.assertGreater(particle.rad_N_exit, 0.0)  # long-tau_f shells were still open at r = 3 fm

    def test_fixed_emitter(self):
        """Without RECOIL the emitter keeps its momentum, with and without vacuum radiation, unless it ends in g -> q qbar."""
        rng = np.random.default_rng(8)
        for vacuum in (False, True):
            n = {True: 0, False: 0}
            for recoil in (True, False):
                with mock.patch.multiple(config.jet.tauf, RECOIL=recoil, VACUUM=vacuum):
                    for _ in range(5):
                        particle = make_gluon(E=60.0, direction=(1, 0, 0), t=config.jet.TAU_PROD)
                        momenta, _, _ = parton_evolution.evolve_particle(particle, BrickMedium(T=0.4, u=np.zeros(3), rmax=3.0), rng=rng)
                        n[recoil] += len(momenta)
                        if not recoil:
                            np.testing.assert_array_equal(particle.p3, [60.0, 0.0, 0.0])
                        elif any(i["id"] == 21 for i in particle.emission_info) or (momenta and not vacuum):
                            self.assertLess(np.linalg.norm(particle.p3), 60.0)
            self.assertGreater(min(n.values()), 0)

    def test_soft_partons_only_scatter(self):
        """Below p.u = 2 sqrt(2) mu a parton does not radiate, keeps p.u, and is evolved until the end of the medium."""
        config.jet.COL_MODEL = "flow_sampled_exact"
        self.addCleanup(setattr, config.jet.thermalization, "ENABLED", config.jet.thermalization.ENABLED)
        config.jet.thermalization.ENABLED = False
        rng = np.random.default_rng(8)
        u = np.array([0.0, 0.4, 0.2])
        medium = BrickMedium(T=0.3, u=u, rmax=50.0, tauf=6.0)
        n = 0
        for E in (0.5, 1.5):
            for _ in range(10):
                particle = make_gluon(E=E, direction=(1, 0, 0), t=0.4)
                momenta, _, complete = parton_evolution.evolve_particle(particle, medium, rng=rng)
                self.assertTrue(complete)
                self.assertEqual(len(momenta), 0)
                self.assertFalse(particle.thermalized)
                self.assertGreaterEqual(particle.tau, medium.tauf)
                self.assertAlmostEqual(np.linalg.norm(particle.p3) - particle.p3 @ u, E, places=9)
                n += particle.el_n_scatter
        self.assertGreater(n, 20)

    def test_aniso_nn_leaves_energy(self):
        """The emissions of one step leave the parent at least sqrt(2) mu."""
        mu, rng = pi.mu_DeBye(0.35), np.random.default_rng(9)
        for E in (3.0, 6.0):
            for _ in range(30):
                particle = make_gluon(E=E, t=3.0)
                with mock.patch.object(pi, "rng", rng, create=True):
                    momenta = pi.aniso_nn(particle, BrickMedium(u=(0.0, 0.1, 0.0)), dt=1.0)
                boost = 1 / np.sqrt(1 - 0.1 ** 2)
                self.assertLessEqual(sum(np.linalg.norm(k) for k in momenta), E - np.sqrt(2.0) * mu / boost + 1e-9)

    def test_radiation_resumes_above_threshold(self):
        """Where p . u is too small for any radiation the spectrum is zero, but the shells keep working."""
        particle = make_gluon(E=2.0)
        acc = pi.ShellAccumulator(particle, rng=np.random.default_rng(1))
        acc.accumulate(particle, BrickMedium(T=0.4, u=(0.5, 0.0, 0.0)), dt=0.1)  # flow along the parton
        self.assertEqual(np.abs(acc.counts).sum(), 0.0)
        particle.prop(dt=0.1)
        acc.accumulate(particle, BrickMedium(T=0.4, u=(-0.5, 0.0, 0.0)), dt=0.1)
        self.assertGreater(acc.counts.sum(), 0.0)


class TestLongitudinalBoost(unittest.TestCase):
    """The inputs of the spectrum must be given in the frame where the fluid does not move along the parton."""
    T, DT = 0.3, 0.1
    HBARC = 0.1973269804

    def call(self, E, t, u_perp, u_z):
        """The arguments with which the spectrum is called, and the result for a spectrum that only counts path length."""
        calls = []

        def recorder(x, k_perp, phi, **kw):
            calls.append(kw)
            return kw["dz"] * np.ones((len(k_perp), len(phi), len(x)))

        with mock.patch.object(pi, "spectrum", recorder):
            dist = pi.aniso_rad_dist(E=E, temp=self.T, t=t, uperp=u_perp, uz=u_z, x_values=np.array([0.1]),
                                     k_perp_values=np.array([1.0]), phi_values=np.array([0.0]), dt=self.DT)
        return calls[0], float(dist[0, 0, 0])

    def test_boost_invariant_medium(self):
        """
        In a boost-invariant medium without transverse flow, partons of equal p_T must have the same LPM phase and meet the
        same number of scattering centres per unit proper time at every rapidity.
        """
        p_T, tau = 20.0, 5.0
        phases, rates, energies = [], [], []
        for eta in (0.0, 0.5, 1.0, 2.0, 2.4, 4.0):
            cosh, tanh = np.cosh(eta), np.tanh(eta)
            # Fluid velocity tanh(eta) along the beam, parton at angle theta to it: cos(theta) = tanh(eta)
            args, norm = self.call(E=p_T * cosh, t=tau * cosh - self.DT / 2, u_perp=tanh / cosh, u_z=tanh ** 2)
            phases.append((args["z0"] + args["dz"] / 2) / args["E"])  # phase = k_perp^2 / (2 x) times this
            rates.append(norm * cosh)  # per lab time -> per proper time
            energies.append(args["E"] / np.sqrt(1.0 - args["u_perp"] ** 2))
        np.testing.assert_allclose(phases, tau / self.HBARC / p_T, rtol=1e-10)
        np.testing.assert_allclose(rates, rates[0], rtol=1e-10)
        np.testing.assert_allclose(energies, p_T, rtol=1e-10)  # p . u, which sets the limits on k_perp, x and q

    def test_transverse_flow(self):
        """u_perp and the density agree with an explicit Lorentz transformation of the fluid's four-velocity."""
        for u_perp, u_z in ((0.3, 0.0), (0.3, 0.6), (0.3, -0.6), (0.1, 0.98)):
            gamma = 1.0 / np.sqrt(1.0 - u_perp ** 2 - u_z ** 2)
            g = 1.0 / np.sqrt(1.0 - u_z ** 2)
            U0 = g * (gamma - u_z * gamma * u_z)  # time component of the four-velocity where u_z = 0
            args, norm = self.call(E=20.0, t=3.0, u_perp=u_perp, u_z=u_z)
            _, norm_rest = self.call(E=20.0, t=3.0, u_perp=0.0, u_z=0.0)
            self.assertAlmostEqual(args["E"], 20.0 * g * (1.0 - u_z), places=10)
            self.assertAlmostEqual(args["E"] / np.sqrt(1.0 - args["u_perp"] ** 2), 20.0 * gamma * (1.0 - u_z), places=10)  # p . u
            self.assertAlmostEqual(args["u_perp"], gamma * u_perp / U0, places=12)
            self.assertAlmostEqual(norm / norm_rest, gamma * (1.0 - u_z), places=12)  # flux seen by a light-like parton

    def test_fluid_at_rest(self):
        """Without flow along the parton nothing is boosted."""
        args, _ = self.call(E=20.0, t=3.0, u_perp=0.3, u_z=0.0)
        self.assertAlmostEqual(args["E"], 20.0)
        self.assertAlmostEqual(args["z0"], 3.0 / self.HBARC)
        self.assertAlmostEqual(args["u_perp"], 0.3)


def leading_term(**kw):
    """The spectrum without its sub-eikonal terms T2 - T4. Averaged over phi, what is left is the GLV bracket."""
    return spectrum(**{**kw, "t234": False})


class TestThermalize(unittest.TestCase):
    """The optional thermalization of soft partons."""
    def setUp(self):
        self.rng = np.random.default_rng(21)
        t = config.jet.thermalization
        saved = (t.ENABLED, t.PU_OVER_MU, config.jet.RAD_MODEL, config.jet.COL_MODEL)

        def restore():
            t.ENABLED, t.PU_OVER_MU, config.jet.RAD_MODEL, config.jet.COL_MODEL = saved
        self.addCleanup(restore)
        config.jet.RAD_MODEL, config.jet.COL_MODEL = "None", "None"

    def test_thermal_in_the_frame_of_the_fluid(self):
        """Isotropic there, with the mean energy of a massless gas: 2.701 T for gluons, 3.151 T for quarks."""
        T, u = 0.3, np.array([0.5, 0.0, 0.4])
        medium = BrickMedium(T=T, u=u, rmax=50.0, tauf=1.0)
        for pid, mean in ((21, 2.7012), (1, 3.1514)):
            p = []
            for _ in range(4000):
                particle = make_gluon(E=2.0, t=0.9)
                particle.id = pid
                self.assertTrue(parton_evolution.thermalize(particle, medium, self.rng))
                self.assertTrue(particle.thermalized)
                p.append(particle.p3)
            p = pi.boost_momentum(np.array(p), u)
            E = np.linalg.norm(p, axis=1)
            self.assertLess(abs(E.mean() - mean * T), 4 * E.std() / np.sqrt(E.size))
            self.assertTrue(np.all(np.abs((p / E[:, None]).mean(axis=0)) < 4 / np.sqrt(3 * E.size)))

    def test_follows_the_fluid_to_freeze_out(self):
        """The parton ends in the cell where it became soft, at the last temperature above T_HRG."""
        medium = BrickMedium(u=(0.3, 0.0, 0.0), rmax=100.0, tauf=100.0)
        medium.temp = lambda point: np.array([0.4 * (0.37 / point[0]) ** (1 / 3)])
        with mock.patch.object(plasma, "sample_thermal_momentum", wraps=plasma.sample_thermal_momentum) as sampler:
            particle = make_gluon(E=1.0, direction=(0, 1, 0), t=1.0)
            parton_evolution.thermalize(particle, medium, self.rng)
        np.testing.assert_allclose([particle.x, particle.y, particle.z], [0.3 * (particle.t - 1.0), 0.0, 0.0], atol=1e-9)
        T = sampler.call_args[0][0]
        self.assertTrue(config.jet.T_HRG <= T < 1.02 * config.jet.T_HRG)

    def test_outside_the_medium(self):
        particle = make_gluon(E=1.0, t=1.0)
        p0 = particle.p3.copy()
        self.assertFalse(parton_evolution.thermalize(particle, BrickMedium(rmax=-1.0), self.rng))
        self.assertFalse(particle.thermalized)
        np.testing.assert_array_equal(particle.p3, p0)

    def test_switch_and_threshold(self):
        """The threshold is in p.u, so that flow along or against the parton decides, not its lab energy."""
        t = config.jet.thermalization
        E, T = 2.5, 0.3  # 3 mu = 2.08 GeV
        for enabled, u_par, expected in ((False, 0.5, False), (True, 0.5, True), (True, 0.0, False), (True, -0.5, False)):
            t.ENABLED, t.PU_OVER_MU = enabled, 3.0
            particle = make_gluon(E=E)
            parton_evolution.evolve_particle(particle, BrickMedium(T=T, u=(u_par, 0.0, 0.0), rmax=50.0, tauf=3.0), rng=self.rng)
            self.assertEqual(particle.thermalized, expected)


class BoostInvariantMedium:
    """Constant temperature, longitudinal Bjorken flow, and transverse flow u_T at eta_s = 0 along x."""
    def __init__(self, T=0.3, u_T=0.0):
        self.T, self.u_T = T, u_T

    def temp(self, point):
        return np.array([self.T])

    def x_vel(self, point):
        return np.array([self.u_T / np.cosh(point[3])])

    def y_vel(self, point):
        return np.array([0.0])

    def z_vel(self, point):
        return np.array([np.tanh(point[3])])


class TestRapidityIndependence(unittest.TestCase):
    """In a boost-invariant medium N_1 depends on p_T, but not on rapidity, if the cutoff of q does not either."""
    def setUp(self):
        self.addCleanup(setattr, config.jet.elastic, "CUTOFF_FRAME", config.jet.elastic.CUTOFF_FRAME)
        config.jet.elastic.CUTOFF_FRAME = "rest"

    def n1(self, p_T, y, medium, dtau=0.1):
        cosh, sinh = np.cosh(y), np.sinh(y)
        p = hard_particles.Particle(id=21, px=p_T, py=0.0, pz=p_T * sinh, t=0.01 * cosh, z=0.01 * sinh, tag=0, status=23)
        acc = pi.ShellAccumulator(p)
        while p.tau < 0.4:
            p.prop(dt=0.01 * cosh)
        while p.tau < 4.0:
            acc.accumulate(p, medium, dtau)
            p.prop(dt=dtau)
        return acc.counts.sum()

    def check(self, function, rtol=0.05):
        use_spectrum(self, function)
        for p_T in (10.0, 50.0):
            for u_T in (0.0, 0.5, -0.5):
                medium = BoostInvariantMedium(u_T=u_T)
                n = [self.n1(p_T, y, medium) for y in (0.0, 1.0, 2.0)]
                np.testing.assert_allclose(n, n[0], rtol=rtol, err_msg=f"p_T {p_T}, u_T {u_T}")

    def test_stub(self):
        self.check(stub_spectrum)

    def test_leading_term(self):
        """
        Term 1 only: averaged over phi, the (k.u)^2 part of term 4 is not Lorentz invariant. The rest is discretization: up to 5.8% for
        ALPHA_MAX 0.27 - 0.40 (p_T 50, u_T 0.5), and below 1% at 0.36 with steps of 0.0125 fm and four times as many shells in k_perp and omega.
        """
        self.check(leading_term, rtol=0.07)


class TestNormalization(unittest.TestCase):
    """
    Absolute normalization, x dependence and couplings of N_1, against a reference built from two ingredients only: the vacuum
    spectrum n_0(k) = C_R alpha_s(k^2) / (pi^2 x) H^2, and the elastic cross section d sigma / d^2q = 2 alpha_ex^2(q^2) / (q^2 + mu^2)^2 of a gluon
    and a quark. With H = k/k^2, C = (k-q)/(k-q)^2, and the amplitudes h = sqrt(alpha_s(k^2)) H and c = sqrt(alpha_s((k-q)^2)) C,

        dN_1/(dx d^2k) = C_R / (pi^2 x) * int dz int d^2q rho d sigma / d^2q (|h - c|^2 + c^2 - h^2) (1 - cos).

    The last two terms move vacuum gluons from k - q to k, at the rate at which a gluon scatters. This fixes every factor of x, E and 2 pi, and the
    scales of all three couplings.
    """
    T, E, DT, HBARC = 0.3, 100.0, 0.1, 0.1973269804

    def reference(self, omega, k, t, CR=3.0, n=1000):
        mu, x = pi.mu_DeBye(self.T), omega / self.E
        z0, z1 = t / self.HBARC, (t + self.DT) / self.HBARC
        q_max = np.sqrt(config.jet.elastic.Q_FACTOR * self.E * mu)  # the spectrum's range of q
        q, phi = np.meshgrid((np.arange(n) + 0.5) / n * q_max, (np.arange(n) + 0.5) / n * 2.0 * np.pi, indexing="ij")
        d2q = q * (q_max / n) * (2.0 * np.pi / n)
        lx, ly = k - q * np.cos(phi), -q * np.sin(phi)  # k - q
        l2 = lx ** 2 + ly ** 2
        h, c = np.sqrt(coupling.emission(k ** 2)) / k, np.sqrt(coupling.emission(l2) / l2)  # the amplitude of l is along l
        B2 = (h - c * lx / np.sqrt(l2)) ** 2 + c ** 2 * ly ** 2 / l2
        w = l2 / (2.0 * omega)
        phase = (z1 - z0) - (np.sin(w * z1) - np.sin(w * z0)) / w
        bracket = np.sum(d2q * 2.0 * coupling.exchange(q ** 2) ** 2 / (q ** 2 + mu ** 2) ** 2 * (B2 + c ** 2 - h ** 2) * phase)
        # Scattering rate of the radiated gluon in an ideal gas of gluons, u and d quarks. The cross section follows the
        # Casimir of the centre: 3 for gluons, 4/3 for quarks
        n_g, n_q = (1.2020569 * dof / np.pi ** 2 * self.T ** 3 for dof in (16.0, 0.75 * 24.0))
        return CR / (np.pi ** 2 * x) * (n_q + 9.0 / 4.0 * n_g) * bracket

    def test_vacuum_spectrum_times_scattering_rate(self):
        use_spectrum(self, leading_term)
        for omega, k in ((3.0, 1.0), (5.0, 2.0), (10.0, 2.5), (20.0, 3.0)):
            for CR in (4.0 / 3.0, 3.0):
                dist = pi.aniso_rad_dist(E=self.E, temp=self.T, t=3.0, uperp=0.0, uz=0.0, x_values=np.array([omega / self.E]),
                                         k_perp_values=np.array([k]), phi_values=np.array([0.0]), dt=self.DT, CR=CR)
                self.assertAlmostEqual(float(dist[0, 0, 0]) / self.reference(omega, k, 3.0, CR), 1.0, delta=0.005)


class TestHydroFile(unittest.TestCase):
    """Time grid of an osu-hydro file, which holds the initial state twice."""

    def read(self, labels, temps):
        """Write a uniform 3 x 3 grid with these time labels and temperatures [GeV], and read it back."""
        with tempfile.NamedTemporaryFile("w", suffix=".dat") as f:
            for t, T in zip(labels, temps):
                for y in (-1.0, 0.0, 1.0):
                    for x in (-1.0, 0.0, 1.0):
                        f.write(f"{t} {x} {y} {T / 0.1973269788} 0.1 0.0\n")
            f.flush()
            tspace, _, temp, _, _ = plasma._read_osu_hydro(f.name)
        return tspace, temp[:, 1, 1]

    def test_duplicate_first_slice_is_dropped(self):
        tspace, temp = self.read((0.37, 0.37, 0.42, 0.47), (0.4, 0.4001, 0.39, 0.38))
        np.testing.assert_allclose(tspace, (0.37, 0.42, 0.47))
        np.testing.assert_allclose(temp, (0.4001, 0.39, 0.38))

    def test_different_first_slices_are_kept(self):
        with self.assertLogs(level="WARNING"):
            tspace, temp = self.read((0.37, 0.37, 0.42, 0.47), (0.4, 0.39, 0.38, 0.37))
        np.testing.assert_allclose(tspace, (0.32, 0.37, 0.42, 0.47))
        self.assertEqual(len(temp), 4)

    def test_file_without_duplicate(self):
        tspace, temp = self.read((0.37, 0.42, 0.47), (0.4, 0.39, 0.38))
        np.testing.assert_allclose(tspace, (0.37, 0.42, 0.47))
        self.assertEqual(len(temp), 3)


if __name__ == "__main__":
    unittest.main()
