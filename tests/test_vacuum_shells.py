"""
Tests for vacuum radiation in the formation-time ordered shells (jet.tauf.VACUUM, claude_docs/tauf_vacuum_shower.md).

Run from the project root (needs user_config.yml; the last class needs pythia8):
    python -m unittest tests.test_vacuum_shells -v
"""
import math
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import yaml
from scipy.integrate import quad

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests.test_tauf_radiation import BrickMedium, stub_spectrum, use_spectrum  # noqa: E402
import config  # noqa: E402
import coupling  # noqa: E402
import formation  # noqa: E402
import hard_particles  # noqa: E402
import parton_evolution  # noqa: E402
import plasma_interaction as pi  # noqa: E402
import vacuum_shower as vs  # noqa: E402

TAU0 = 0.37
TAUF_DEFAULTS = {k: getattr(config.jet.tauf, k) for k in
                 ("VACUUM", "N0_KT_MIN", "N0_ANGULAR_ORDERING", "N0_GTOQQ", "N0_SOFT")}


def no_spectrum(x, k_perp, phi, **kw):
    """No medium-induced radiation."""
    return np.zeros((len(k_perp), len(phi), len(x)))


def parton(pid=21, E=100.0, direction=(1.0, 0.0, 0.0), t=0.01, **limits):
    p = E * np.asarray(direction, float) / np.linalg.norm(direction)
    out = hard_particles.Particle(id=pid, px=p[0], py=p[1], pz=p[2], t=t, col=101 if pid > 0 else 0,
                                  acol=102 if pid == 21 or pid < 0 else 0, tag=0, status=23)
    for k, v in limits.items():
        setattr(out, k, v)
    return out


class VacuumCase(unittest.TestCase):
    def setUp(self):
        self._saved = {k: getattr(config.jet.tauf, k) for k in TAUF_DEFAULTS}
        self._models = (config.jet.RAD_MODEL, config.jet.COL_MODEL)
        config.jet.RAD_MODEL, config.jet.COL_MODEL = "tauf_aniso_nn", "None"
        config.jet.tauf.N0_KT_MIN = max(0.5, config.constants.N0_KT_FLOOR)
        config.jet.tauf.N0_ANGULAR_ORDERING, config.jet.tauf.N0_GTOQQ, config.jet.tauf.N0_SOFT = False, True, False

    def tearDown(self):
        for k, v in self._saved.items():
            setattr(config.jet.tauf, k, v)
        config.jet.RAD_MODEL, config.jet.COL_MODEL = self._models


class TestKernels(VacuumCase):
    def test_coupling(self):
        self.assertAlmostEqual(float(vs.alpha_s(coupling.M_Z ** 2)), coupling.RUNNING.alpha_mz, places=12)
        for m in (coupling.M_C, coupling.M_B):  # continuous at the thresholds
            self.assertAlmostEqual(float(vs.alpha_s(m * m * (1 - 1e-9))), float(vs.alpha_s(m * m * (1 + 1e-9))), places=6)
        num = quad(lambda l: float(vs.alpha_s(math.exp(l))), math.log(0.45), math.log(400.0), limit=200)[0]
        self.assertAlmostEqual(float(vs.alpha_s_integral(400.0) - vs.alpha_s_integral(0.45)), num, places=4)

    def test_soft_limit_is_glv(self):
        """x P(x) -> 2 C_R for soft gluons: the vacuum term of the GLV spectrum."""
        self.assertAlmostEqual(float(vs.x_kernel(1e-6, False)), 2 * vs.CF, places=4)
        self.assertAlmostEqual(float(vs.x_kernel(1e-6, True)), 2 * vs.CA, places=4)
        self.assertLess(float(vs.x_kernel(1e-6, True, "qq")), 1e-6)  # no soft limit

    def test_soft_option(self):
        """N0_SOFT: x P(x) = 2 C_R at every x where N_1 has gluons, never above the bound of the sampling, and a config that has it has no g -> q qbar."""
        x = np.linspace(0.01, 0.99, 99)
        config.jet.tauf.N0_SOFT = True
        np.testing.assert_allclose(vs.x_kernel(x, False), 2 * vs.CF)
        np.testing.assert_allclose(vs.x_kernel(x, True), np.where(x < 0.5, 2 * vs.CA, 0.0))
        for is_gluon in (True, False):
            self.assertTrue(np.all(vs.x_kernel(x, is_gluon) <= vs.x_kernel_bound(is_gluon) + 1e-12))
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "tests", "brick_configs", "base.yml")) as f:
            cfg = yaml.safe_load(f)
        cfg["jet"]["tauf"].update(VACUUM=True, N0_SOFT=True, N0_GTOQQ=True)
        for shower in (False, True):
            cfg["jet"]["pythia"]["SHOWER"] = shower
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "config.yml")
                with open(path, "w") as f:
                    yaml.safe_dump(cfg, f)
                r = subprocess.run([sys.executable, "-c", "import config; print(config.jet.tauf.N0_GTOQQ)"], cwd=root, capture_output=True, text=True,
                                   env=dict(os.environ, APE_CONFIG=path))
            if shower:
                self.assertIn("N0_SOFT needs jet.pythia.SHOWER False", r.stderr)
            else:
                self.assertEqual(r.stdout.strip(), "False", r.stderr)

    def test_bounds(self):
        x = np.linspace(1e-4, 0.9999, 5000)
        for is_gluon, channel in ((True, "g"), (False, "g"), (True, "qq")):
            self.assertTrue(np.all(vs.x_kernel(x, is_gluon, channel) <= vs.x_kernel_bound(is_gluon, channel) + 1e-12))


class TestSeam(unittest.TestCase):
    def tau_of(self, p, x, k2, birth, c1, m_b, m_c, frame):
        """Proper times at which the branching forms by the functions of the hook, for 8 azimuths. x and k_perp in the given frame."""
        p0 = pi.boost_momentum(p, frame)
        E0 = np.linalg.norm(p0)
        e = p0 / E0
        e_x, e_y = pi.utilities.transverse_basis(e)
        out = []
        for phi in np.arange(8) * math.pi / 4:
            k = math.sqrt(k2) * (e_x * math.cos(phi) + e_y * math.sin(phi)) + math.sqrt((x * E0) ** 2 - k2) * e
            b, c = formation.daughters(p0, k, np.zeros(3), m_b, m_c)  # at rest, then both to the lab
            pair = [formation._boost(q, -np.asarray(frame)) for q in (b, c)]
            out.append(formation.proper_time(formation.formation_point(birth, *pair, c1)))
        return np.array(out)

    def test_limit_lies_on_the_criterion(self):
        """
        Just below (above) seam_kt2_max the branching forms after (before) tau0 according to the hook's functions. The recoil tilts the
        pair a little, which the limit neglects: a few percent at worst for soft partons, averaged over the azimuth.
        """
        rng = np.random.default_rng(3)
        errors = []
        for i in range(1500):
            pT, y, Y = math.exp(rng.uniform(math.log(3.0), 6.0)), rng.uniform(-1.0, 1.0), (0.0, 0.0, 3.0)[i % 3]
            p = pT * np.array([math.cos(2.0), math.sin(2.0), math.sinh(y + Y)])
            E = np.linalg.norm(p)
            frame = (np.zeros(3), rng.uniform(-0.2, 0.2, 3), np.array([0.1 / math.cosh(Y), 0.0, math.tanh(Y)]))[i % 3]
            x, t = rng.uniform(0.02, 0.95), rng.uniform(0.0, 0.3)
            m_b, m_c = rng.choice([0.0, 0.33, 1.5], 2)
            birth = (t * math.cosh(Y), 1.0, -2.0, t * math.sinh(Y))
            c1 = rng.choice([0.5, 1.0, 3.0])
            k2 = float(formation.seam_kt2_max(x, E, p / E, birth, TAU0, c1, m_b, m_c, frame))
            if not 0.0 < k2 < (0.95 * min(x, 1 - x) * pT) ** 2:  # where the shells have emissions
                continue
            args = (birth, c1, m_b, m_c, frame)
            errors.append(self.tau_of(p, x, k2, *args).mean() / TAU0 - 1.0)
            self.assertGreater(self.tau_of(p, x, 0.85 * k2, *args).mean(), TAU0)
            self.assertLess(self.tau_of(p, x, min(1.15 * k2, (0.999 * x * np.linalg.norm(pi.boost_momentum(p, frame))) ** 2), *args).mean(), TAU0)
        self.assertGreater(len(errors), 300)
        self.assertLess(np.max(np.abs(errors)), 0.05)
        self.assertLess(np.median(np.abs(errors)), 0.001)

    def test_daughters(self):
        """The kinematics of the seam are those of the shells' recoil, and conserve the energy in the frame that takes it up, with masses too."""
        rng = np.random.default_rng(4)
        for _ in range(50):
            p, k, u = rng.normal(size=3) * 60.0 + 30.0, rng.normal(size=3) * 2.0, rng.uniform(-0.4, 0.4, 3)
            b, c = formation.daughters(p, k, u)
            np.testing.assert_allclose(c[1:], pi.medium_recoil(p, k, u), atol=1e-9)
            for m_b, m_c in ((0.0, 0.0), (1.5, 0.33)):
                b, c = formation.daughters(p, k, u, m_b, m_c)
                np.testing.assert_allclose([b[0] ** 2 - b[1:] @ b[1:], c[0] ** 2 - c[1:] @ c[1:]], [m_b ** 2, m_c ** 2], atol=1e-7)
                self.assertAlmostEqual(b[0] + c[0] - (b[1:] + c[1:]) @ u, np.linalg.norm(p) - p @ u, places=8)

    def test_no_seam_for_partons_born_in_the_medium(self):
        self.assertTrue(np.all(np.isinf(formation.seam_kt2_max(np.array([0.1, 0.5]), 10.0, (1.0, 0.0, 0.0), (1.0, 0, 0, 0), TAU0))))


class TestFill(VacuumCase):
    def quadrature(self, p, channel, flavour, kt_max, theta_max):
        """Independent evaluation of the filled N_0: nested quadrature of the LO spectrum below every limit."""
        E, kmin = float(np.linalg.norm(p.p3)), config.jet.tauf.N0_KT_MIN
        s = math.hypot(p.px, p.py) / E  # kinematic edges at E -> p_T
        is_gluon = p.isg
        m_c = vs.MASSES[abs(p.id)] if channel == "g" else vs.MASSES[flavour]
        m_b = 0.0 if channel == "g" else vs.MASSES[flavour]

        def inner(lw):
            w = math.exp(lw)
            x = w / E
            hi = min((s * min(w, E - w)) ** 2 - kmin ** 2, kt_max ** 2, (x * (1 - x) * E * theta_max) ** 2,
                     float(formation.seam_kt2_max(x, E, p.p3 / E, (p.t, p.x, p.y, p.z), TAU0, 1.0, m_b, m_c)))
            lo = kmin ** 2 if channel == "g" else max(kmin ** 2, 4 * vs.MASSES[flavour] ** 2 * x * (1 - x))
            if hi <= lo:
                return 0.0
            l = np.linspace(math.log(lo), math.log(hi), 201)
            return float(vs.x_kernel(x, is_gluon, channel)) * np.trapezoid(vs.alpha_s(np.exp(l)), l) / (2 * math.pi)
        wmax = 0.5 * E if channel == "g" and is_gluon else E - math.sqrt(2) * kmin / s
        l = np.linspace(math.log(math.sqrt(2) * kmin / s), math.log(wmax), 4001)
        return np.trapezoid([inner(a) for a in l], l)

    def test_matches_quadrature(self):
        cases = [(21, 100.0, dict()), (1, 60.0, dict(kt_max=5.0)), (21, 30.0, dict(kt_max=2.0)), (-2, 40.0, dict())]
        for ao, soft in ((False, False), (True, False), (False, True)):
            config.jet.tauf.N0_ANGULAR_ORDERING, config.jet.tauf.N0_SOFT = ao, soft
            for pid, E, limits in cases:
                p = parton(pid, E, (1.0, 0.0, 0.5), xi_max=1.0 - math.cos(0.4), **limits)
                acc = pi.ShellAccumulator(p, vacuum=True, tau0=TAU0)
                for i, (channel, flavour) in enumerate(acc.channels[::3]):
                    expected = self.quadrature(p, channel, flavour, limits.get("kt_max", math.inf), 0.4 if ao else math.inf)
                    self.assertAlmostEqual(acc.n0[3 * i].sum() / expected, 1.0, delta=0.01,
                                           msg=f"pid {pid}, {channel} {flavour}, AO {ao}, soft {soft}")

    def test_independent_of_rapidity(self):
        """A boost of parton and hard scattering along the beam does not change N_0, up to the shell grid's omega nodes, with and without a seam."""
        for p_T in (10.0, 50.0):
            for tau0, tolerance in ((0.0, 0.005), (TAU0, 0.005)):
                n = []
                for y in (0.0, 1.0, 2.4):
                    p = parton(E=p_T * math.cosh(y), direction=(1.0, 0.0, math.sinh(y)), t=0.01 * math.cosh(y))
                    p.z_0 = p.z = 0.01 * math.sinh(y)
                    p.source_frame = (0.0, 0.0, math.tanh(y))
                    n.append(pi.ShellAccumulator(p, vacuum=True, tau0=tau0).n0_filled)
                np.testing.assert_allclose(n, n[0], rtol=tolerance, err_msg=f"p_T {p_T}, tau0 {tau0}")

    def test_limits_are_recorded(self):
        free = pi.ShellAccumulator(parton(E=30.0), vacuum=True, tau0=TAU0)
        acc = pi.ShellAccumulator(parton(E=30.0, kt_max=2.0), vacuum=True, tau0=TAU0)
        self.assertEqual(free.n0_removed_source, 0.0)
        self.assertAlmostEqual(acc.n0_filled + acc.n0_removed_source, free.n0_filled, places=10)
        self.assertGreater(acc.n0_removed_source, 0.0)

    def test_without_quark_pairs(self):
        """N0_GTOQQ False takes out g -> q qbar and nothing else: a gluon emits gluons at the same rate and never ends."""
        full = {pid: pi.ShellAccumulator(parton(pid), vacuum=True, tau0=0.0) for pid in (21, 1)}
        config.jet.tauf.N0_GTOQQ = False
        for pid in (21, 1):
            acc = pi.ShellAccumulator(parton(pid), vacuum=True, tau0=0.0)
            self.assertEqual(acc.channels, [("g", 21)])
            np.testing.assert_array_equal(acc.n0, full[pid].n0[:1])
        self.assertGreater(full[21].n0[1:].sum(), 0.1)
        for seed in range(30):
            p = parton()
            emissions = pi.ShellAccumulator(p, rng=np.random.default_rng(seed), vacuum=True, tau0=0.0).release_all(p)
            self.assertTrue(all(e["id"] == 21 and e["first"] for e in emissions))

    def test_veto_and_fill_are_complementary(self):
        """The fill shrinks as tau0 grows, and a parton born after tau0 is not cut by the seam at all."""
        n = [pi.ShellAccumulator(parton(), vacuum=True, tau0=t).n0_filled for t in (0.0, 0.1, 0.37, 1.0)]
        self.assertTrue(n[0] > n[1] > n[2] > n[3] > 0.0)
        late = pi.ShellAccumulator(parton(t=0.5), vacuum=True, tau0=TAU0)
        self.assertAlmostEqual(late.n0_filled, n[0], places=10)

    def test_all_of_it_belongs_to_the_first_window(self):
        """Shells that start with the medium: windows may have closed before, but never one of a shell that holds N_0."""
        for E in (10.0, 100.0):
            p = parton(E=E)
            while p.tau < TAU0:
                p.prop(dt=0.01)
            acc = pi.ShellAccumulator(p, vacuum=True, tau0=TAU0)
            self.assertTrue((acc.opened > 0).any())
            self.assertTrue(np.all(acc.opened[acc.n0.sum(axis=0) > 0] == 0.0))


class TestRelease(VacuumCase):
    def test_bookkeeping(self):
        """What both daughters inherit, momentum and the g -> q qbar ending, emission by emission."""
        rng = np.random.default_rng(5)
        n_split = n_gluon = 0
        for i in range(300):
            kt_max = (math.inf, 5.0)[i % 2]
            p = parton(E=80.0, direction=(1.0, 0.3, -0.4), kt_max=kt_max)
            acc = pi.ShellAccumulator(p, rng=rng, vacuum=True, tau0=TAU0)
            before = p.p3.copy()
            released = acc.release_all(p)
            for j, e in enumerate(released):
                E = np.linalg.norm(before)
                if e["id"] != 21 and not e["first"]:
                    break
                k, rest = e["k"], pi.medium_recoil(before, e["k"], np.zeros(3))
                self.assertLess(np.linalg.norm(np.cross(k, before)) / E, kt_max * (1 + 1e-9))
                self.assertAlmostEqual(e["xi_max"], 1 - k @ rest / np.linalg.norm(k) / np.linalg.norm(rest), places=8)
                if e["id"] == 21:
                    before = rest
                    n_gluon += 1
                else:
                    other = released[j + 1]
                    self.assertEqual(len(released), j + 2)
                    self.assertEqual(other["id"], -e["id"])
                    np.testing.assert_allclose(other["k"], rest, atol=1e-9)
                    self.assertEqual(other["xi_max"], e["xi_max"])
                    self.assertTrue(acc.split)
                    n_split += 1
            if not acc.split:
                np.testing.assert_allclose(p.p3, before, atol=1e-9)
            self.assertEqual((p.kt_max, p.xi_max), (kt_max, 2.0))  # the continuing parton keeps its limits
        self.assertGreater(n_gluon, 100)
        self.assertGreater(n_split, 10)

    def test_recoil_is_shared(self):
        """
        Every emission conserves the energy in the frame between hard scattering and fluid that belongs to its share of N_1,
        whether it is attributed to N_0 or N_1.
        """
        rng, u, source = np.random.default_rng(13), np.array([0.1, 0.5, -0.2]), np.array([0.0, 0.1, 0.3])
        n = {True: 0, False: 0}
        for _ in range(60):
            p = parton(E=80.0, direction=(1.0, 0.3, -0.4), source_frame=tuple(source))
            acc = pi.ShellAccumulator(p, rng=rng, vacuum=True, tau0=TAU0, frame="current")
            acc.last_mu = 0.5
            acc.flow.append((p.t, u))
            soft = acc.w < 20.0
            acc.n0[0] = np.where(soft, 0.032, 0.0)  # expected numbers of N_0 and N_1 1 : 2 wherever there is any
            acc.n0[1:] = 0.0
            acc.counts[:, :, soft] = 0.004
            before = p.p3.copy()
            frame = pi.recoil_frame(source, u, 2 / 3)
            energy = lambda q: np.linalg.norm(q) - q @ frame
            for e in acc.release_all(p):
                after = pi.medium_recoil(before, e["k"], frame)
                self.assertAlmostEqual((energy(after) + energy(e["k"])) / energy(before), 1.0, places=10)
                n[e["vacuum"]] += 1
                before = after
            np.testing.assert_allclose(p.p3, before, atol=1e-9)
        self.assertGreater(min(n.values()), 20)

    def test_emission_in_the_frame_of_the_hard_scattering(self):
        """The same emission from a hard scattering at rest and from a moving one: only boosted. The energy fraction is the same in both."""
        rng = np.random.default_rng(2)
        for _ in range(20):
            p0, U, new = 50.0 * np.array([1.0, *rng.normal(size=2) * 0.3]), rng.uniform(-0.5, 0.5, 3), rng.normal(size=3)
            p = pi.boost_momentum(p0, -U)
            at_rest = pi.ShellAccumulator(parton(E=np.linalg.norm(p0), direction=p0))
            moving = pi.ShellAccumulator(parton(E=np.linalg.norm(p), direction=p, source_frame=tuple(U)))
            new = p0 + 10.0 * new  # momentum of the parton after it has turned
            for turned in (False, True):
                now = new if turned else p0
                axis, lab = now / np.linalg.norm(now), pi.boost_momentum(now, -U)
                E, lab_axis = np.linalg.norm(lab), lab / np.linalg.norm(lab)
                k0 = at_rest._momentum(0.2 * np.linalg.norm(now), 0.7, 2.0, axis if turned else None)
                k = pi.boost_momentum(moving._momentum(0.2 * E, 0.7, 2.0, lab_axis if turned else None), U)
                self.assertAlmostEqual(np.linalg.norm(k) / np.linalg.norm(k0), 1.0, places=9)
                self.assertAlmostEqual(k @ axis, k0 @ axis, places=8)  # the azimuth is a convention
                self.assertAlmostEqual(np.linalg.norm(np.cross(k, axis)), 2.0, places=8)

    def test_recoil_frame(self):
        """The frame of the hard scattering without N_1, that of the fluid without N_0, in between otherwise, in any frame."""
        source, u = np.array([0.0, 0.1, 0.3]), np.array([0.5, 0.2, 0.0])
        np.testing.assert_allclose(pi.recoil_frame(source, u, 0.0), source, atol=1e-15)
        np.testing.assert_allclose(pi.recoil_frame(source, u, 1.0), u, atol=1e-15)
        np.testing.assert_allclose(pi.recoil_frame(u, u, 0.3), u, atol=1e-15)
        four = lambda v: np.append(1.0, v) / np.sqrt(1.0 - v @ v)
        V, mean = pi.recoil_frame(source, u, 0.3), 0.7 * four(source) + 0.3 * four(u)
        np.testing.assert_allclose(four(V), mean / np.sqrt(mean[0] ** 2 - mean[1:] @ mean[1:]), atol=1e-14)

    def test_emissions_of_a_fixed_emitter_are_independent(self):
        """Without recoil, the number released from all shells is a Poisson number with mean N_0: no emission limits the next one."""
        rng = np.random.default_rng(8)
        with mock.patch.multiple(config.jet.tauf, RECOIL=False, N0_GTOQQ=False):
            for pid, kt_max in ((21, math.inf), (1, 5.0)):
                n = []
                for _ in range(1500):
                    p = parton(pid, kt_max=kt_max)
                    acc = pi.ShellAccumulator(p, rng=rng, vacuum=True, tau0=0.0)
                    n.append(len(acc.release_all(p)))
                self.assertLess(abs(np.mean(n) - acc.n0_filled), 4 * np.sqrt(acc.n0_filled / len(n)))
                self.assertLess(abs(np.var(n) / np.mean(n) - 1.0), 4 * np.sqrt(2 / len(n)))

    def test_number_of_emissions(self):
        """For soft emissions, where recoil hardly matters, the mean number released is the filled N_0."""
        rng = np.random.default_rng(6)
        n, expected = 0, 0.0
        for _ in range(1500):
            p = parton(1, 400.0, kt_max=0.8)
            acc = pi.ShellAccumulator(p, rng=rng, vacuum=True, tau0=TAU0)
            acc.n0[:, :, acc.w > 20.0] = 0.0
            expected += acc.n0.sum()
            n += len(acc.release_all(p))
        self.assertLess(abs(n - expected), 4 * math.sqrt(expected))

    def test_medium_suppresses_vacuum_radiation(self):
        """Negative N_1 is taken out of N_0 before the first release, and only the excess is clipped."""
        p = parton()
        acc = pi.ShellAccumulator(p, rng=np.random.default_rng(1), vacuum=True, tau0=TAU0)
        acc.last_mu = 0.5
        n0 = acc.n0[0].copy()
        ik, iw = np.unravel_index(np.argmax(n0), n0.shape)
        acc.counts[ik, :, iw] = -0.4 * n0[ik, iw] / acc.n_phi
        mask = np.zeros_like(n0, bool)
        mask[ik, iw] = True
        acc._release(mask, p, at_exit=False)
        self.assertAlmostEqual(acc.N_released, 0.6 * n0[ik, iw], places=10)
        self.assertAlmostEqual(acc.neg_clipped, 0.0, places=12)
        # N_0 is gone after the first window: the same negative N_1 is now clipped
        acc.counts[ik, :, iw] = -0.4 * n0[ik, iw] / acc.n_phi
        acc._release(mask, p, at_exit=False)
        self.assertAlmostEqual(acc.neg_clipped, 0.4 * n0[ik, iw], places=10)

    def test_position_is_the_formation_point_of_the_seam(self):
        """Vacuum gluons appear where formation.py says that they form, computed from their actual momenta."""
        rng = np.random.default_rng(12)
        n = 0
        for pid in (21, 1, 5):
            for _ in range(100):
                p = parton(pid, 60.0, (1.0, 0.2, 0.3))
                birth, p0 = p.coords_cart, p.p3.copy()
                released = pi.ShellAccumulator(p, rng=rng, vacuum=True, tau0=TAU0).release_all(p)
                if not released:
                    continue
                e = released[0]  # later ones have a parent that has recoiled
                m_b = vs.MASSES[abs(e["id"])]
                m_c = vs.MASSES[abs(pid)] if e["id"] == 21 else m_b
                point = formation.formation_point(birth, *formation.daughters(p0, e["k"], np.zeros(3), m_b, m_c),
                                                  config.jet.pythia.FSR_TAUF_C1)
                self.assertAlmostEqual(e["x"][0] / point[0], 1.0, places=6)
                self.assertGreater(formation.proper_time(point), 0.98 * TAU0)  # up to the tilt by the recoil, see TestSeam
                n += 1
        self.assertGreater(n, 100)

    def test_splitting_ends_the_history(self):
        """Emissions are kept in order of time, and a g -> q qbar drops those that came after it."""
        def gluon(t, k=1.0):
            return {"k": np.array([k, 0.0, 0.0]), "x": np.array([t, t, 0.0, 0.0]), "id": 21, "first": True, "vacuum": False,
                    "xi_max": t}
        p, momenta, coords = parton(), [], []
        parton_evolution._record_vacuum_released(p, [gluon(1.0), gluon(3.0)], momenta, coords)
        parton_evolution._record_vacuum_released(p, [gluon(2.0)], momenta, coords)
        self.assertEqual([x[0] for x in coords], [1.0, 2.0, 3.0])
        pair = [dict(gluon(2.5), id=1), dict(gluon(2.5), id=-1, first=False)]
        parton_evolution._record_vacuum_released(p, pair, momenta, coords)
        self.assertEqual([x[0] for x in coords], [1.0, 2.0, 2.5, 2.5])
        self.assertEqual([i["id"] for i in p.emission_info], [21, 21, 1, -1])
        self.assertEqual([i["xi_max"] for i in p.emission_info], [1.0, 2.0, 2.5, 2.5])
        self.assertEqual(len(momenta), 4)
        self.assertEqual(p.rad_n_after_split, 1)

    def test_negatives_from_the_reduced_n0(self):
        """Negative N_1 that all of N_0 would have covered is counted apart from the rest."""
        p, free = parton(kt_max=1.5), pi.ShellAccumulator(parton(), vacuum=True, tau0=TAU0).n0[0]
        acc = pi.ShellAccumulator(p, rng=np.random.default_rng(1), vacuum=True, tau0=TAU0)
        ik, iw = np.unravel_index(np.argmax(acc.n0_missing), free.shape)
        n0 = acc.n0[0, ik, iw]
        acc.counts[ik, :, iw] = -(free[ik, iw] + 0.1) / acc.n_phi
        acc.release_all(p)
        self.assertGreater(free[ik, iw] - n0, 0.01)
        self.assertAlmostEqual(acc.neg_source, free[ik, iw] - n0, places=12)
        self.assertAlmostEqual(acc.neg_exit, 0.1, places=12)


class CoolingBrick(BrickMedium):
    """A brick whose temperature drops from T to T_late at time t_cool."""
    def __init__(self, T_late, t_cool, **kw):
        super().__init__(**kw)
        self.T_late, self.t_cool = T_late, t_cool

    def temp(self, point):
        t = point[0] * math.cosh(point[3])
        return np.array([(self.T if t < self.t_cool else self.T_late) if self._inside(point) else 0.0])


class TestScreening(VacuumCase):
    """The lowest k_perp in the medium is max(mu, N0_KT_MIN) for N_0 and N_1, and N_0 below it waits."""
    HOT = 0.6

    def setUp(self):
        super().setUp()
        for name, value in (("VACUUM", True), ("N0_KT_MIN", 0.7), ("RECOIL", False), ("N0_GTOQQ", False)):
            patch = mock.patch.object(config.jet.tauf, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        for owner, name, value in ((config.jet.pythia, "SHOWER", False), (config.constants, "ALPHA_MAX", 0.36), (config.jet.thermalization, "ENABLED", False)):
            patch = mock.patch.object(owner, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.assertGreater(pi.mu_DeBye(self.HOT), 1.1)
        self.assertLess(pi.mu_DeBye(0.16), 0.5)

    def test_lower_limit_of_n1(self):
        """N_1 ends at N0_KT_MIN where mu is lower, but only next to N_0. Where mu is higher, nothing changes."""
        for T in (0.16, 0.45):
            n = {}
            for vacuum in (True, False):
                acc = pi.ShellAccumulator(parton(E=50.0), vacuum=vacuum, tau0=0.0)
                acc.accumulate(parton(E=50.0, t=1.0), BrickMedium(T=T), 0.1)
                n[vacuum] = acc.counts.sum(axis=(1, 2))
            below = acc.k_edges[1:] < 0.7
            above = acc.k_edges[:-1] > 0.7
            if T == 0.16:
                self.assertTrue(np.all(n[True][below] == 0.0))
                self.assertGreater(np.abs(n[False][below]).sum(), 0.0)
                mid = above & (n[False] != 0.0)
                self.assertTrue(mid.any())
            else:
                np.testing.assert_array_equal(n[True], n[False])
        # No gluon is drawn from below either
        acc = pi.ShellAccumulator(parton(E=50.0), rng=np.random.default_rng(1), vacuum=True, tau0=0.0)
        limit = acc.lower_limit(pi.mu_DeBye(0.16))
        ik = np.searchsorted(acc.k_edges, 0.7) - 1
        drawn = [acc._sample_medium(ik, 0, 12, 50.0, limit) for _ in range(200)]
        self.assertTrue(all(d[2] >= 0.7 for d in drawn if d is not None))
        self.assertTrue(any(d is not None for d in drawn))

    def run_through(self, medium, n=300, seed=3):
        """[(emission time, k_perp, tau_f)] of the vacuum radiation of n partons, how many each of them had, and the last parton."""
        use_spectrum(self, no_spectrum)
        rng, out, numbers = np.random.default_rng(seed), [], []
        for _ in range(n):
            p = parton(E=50.0)
            if medium is None:
                k, x = parton_evolution.evolve_in_vacuum(p, 0.37, rng)
            else:
                k, x, _ = parton_evolution.evolve_particle(p, medium, rng=rng)
            numbers.append(len(k))
            for q, a in zip(k, x):
                kperp = float(np.hypot(q[1], q[2]))
                b, c = formation.daughters(np.array([50.0, 0.0, 0.0]), q, np.zeros(3))
                out.append((a[0], kperp, formation.formation_point((0.0, 0.0, 0.0, 0.0), b, c)[0]))
        return np.array(out), np.array(numbers), p

    def test_n0_waits(self):
        """
        Nothing is lost. What is screened before it has formed appears its formation time after the mask lifts: when the medium cools, or
        when the parton leaves it. What had formed before the medium, or is above the Debye mass, does not change.
        """
        free, n_free, _ = self.run_through(None)
        self.assertLess(np.abs(free[:, 0] - 0.01 - free[:, 2]).max(), 1e-6)
        mu, acc = pi.mu_DeBye(self.HOT), pi.ShellAccumulator(parton(E=50.0), vacuum=True, tau0=0.0)
        for medium, lift in ((CoolingBrick(T_late=0.16, t_cool=2.5, T=self.HOT, rmax=6.0, tau0=1.0), 2.5),
                             (BrickMedium(T=self.HOT, rmax=3.0, tau0=1.0), 3.0)):
            hot, n_hot, p = self.run_through(medium)
            self.assertLess(abs(n_hot.mean() - n_free.mean()), 4 * math.sqrt((n_hot.var() + n_free.var()) / len(n_hot)))
            self.assertGreater(p.rad_n0_screened, 0.3)
            t, k, tau = hot.T
            shell = np.clip(np.searchsorted(acc.k_edges, k) - 1, 0, acc.n_kperp - 1)
            screened = acc.k_screened[shell] < mu
            np.testing.assert_allclose(t[~screened] - 0.01, tau[~screened], atol=1e-6)
            delay = t[screened] - 0.01 - tau[screened]
            waited = delay > 1e-6
            self.assertGreater(waited.sum(), 50)
            self.assertLess(np.abs(delay[waited] + 0.01 - lift).max(), 0.21)  # up to the time step
            # Formed before the medium started at 1 fm, or not: shells decide with their own tau_f, up to about a factor 2 from the gluon's
            self.assertGreater((~waited).sum(), 10)
            self.assertLess(tau[screened][~waited].max(), 2.0)
            self.assertGreater(tau[screened][waited].min(), 0.5)

    def test_no_screening_in_a_cool_medium(self):
        cool, n, p = self.run_through(BrickMedium(T=0.16, rmax=3.0), n=60)
        self.assertEqual(p.rad_n0_screened, 0.0)
        self.assertLess(np.abs(cool[:, 0] - 0.01 - cool[:, 2]).max(), 1e-6)

    def test_waits_with_its_shell(self):
        """While N_0 waits, N_1 of the same shell is released without it. After the mask lifts, both share a new window."""
        p = parton(E=50.0)
        acc = pi.ShellAccumulator(p, rng=np.random.default_rng(1), vacuum=True, tau0=0.0)
        acc.last_mu, n0 = 0.5, acc.n0.sum()
        acc.screen(1.2, p.t)
        held = float(acc.n0[:, acc.waiting].sum())
        self.assertGreater(held, 0.0)
        self.assertAlmostEqual(acc.n0_screened, held, places=12)
        acc._release(np.ones_like(acc.waiting), p, at_exit=False)
        self.assertAlmostEqual(acc.N_released, n0 - held, places=10)
        self.assertAlmostEqual(acc.n0.sum(), held, places=12)
        ik, iw = np.argwhere(acc.waiting)[-1]
        acc.screen(0.5, p.t + 1.0)
        self.assertFalse(acc.waiting.any())
        self.assertAlmostEqual(acc.opened[ik, iw], 1.0, places=9)
        self.assertAlmostEqual(acc.next_release[ik, iw], 1.0 + acc.window[ik, iw], places=9)
        at = acc.n0[0, ik, iw]
        acc.counts[ik, :, iw] = -0.5 * at / acc.n_phi  # negative N_1 takes out N_0 here as in any other window
        released = acc.N_released
        acc._release(np.arange(acc.n0[0].size).reshape(acc.n0[0].shape) == ik * acc.n_omega + iw, p, at_exit=False)
        self.assertAlmostEqual(acc.N_released - released, 0.5 * at, places=12)
        self.assertAlmostEqual(acc.neg_clipped, 0.0, places=12)


class TestEvolution(VacuumCase):
    def test_stepping_matches_flush(self):
        """In a brick without N_1, releasing step by step gives the same radiation as one flush in vacuum."""
        use_spectrum(self, no_spectrum)
        config.jet.tauf.VACUUM = True
        shower = mock.patch.object(config.jet.pythia, "SHOWER", True)  # The shells start at the seam. Without: test_without_pythia_shower
        shower.start()
        self.addCleanup(shower.stop)
        rng = np.random.default_rng(8)
        medium = BrickMedium(T=0.3, rmax=8.0)
        stats = {True: [], False: []}
        for in_medium in (True, False):
            for _ in range(250):
                p = parton(E=50.0)
                if in_medium:
                    k, x, _ = parton_evolution.evolve_particle(p, medium, rng=rng)
                else:
                    k, x = parton_evolution.evolve_in_vacuum(p, medium.tau0, rng)
                self.assertEqual(len(k), len(p.emission_info))
                stats[in_medium].append(len(k))
                for a, i in zip(x, p.emission_info):
                    self.assertGreater(formation.proper_time(a), medium.tau0)
        a, b = np.array(stats[True]), np.array(stats[False])
        self.assertLess(abs(a.mean() - b.mean()), 4 * math.sqrt((a.var() + b.var()) / len(a)))
        self.assertGreater(b.mean(), 1.0)

    def test_without_pythia_shower(self):
        """
        SHOWER False: the shells radiate from birth, also before the medium starts. Without N_1, stepping through a brick then gives
        the number and the formation times of one flush in vacuum, and the same number of emissions before the medium.
        """
        use_spectrum(self, no_spectrum)
        rng = np.random.default_rng(12)
        medium = BrickMedium(T=0.3, rmax=8.0)
        medium.tau0 = 0.5
        n = {}
        with mock.patch.object(config.jet.tauf, "VACUUM", True), mock.patch.object(config.jet.pythia, "SHOWER", False):
            for in_medium in (True, False):
                counts = []
                for _ in range(250):
                    p = parton(E=50.0, kt_max=25.0)
                    if in_medium:
                        k, x, _ = parton_evolution.evolve_particle(p, medium, rng=rng)
                    else:
                        k, x = parton_evolution.evolve_in_vacuum(p, medium.tau0, rng)
                    self.assertTrue(len(k) == len(x) == len(p.emission_info))
                    self.assertTrue(np.all(np.diff([a[0] for a in x]) >= 0.0))
                    tau = np.array([formation.proper_time(a) for a in x])
                    counts.append([np.sum(tau < 0.1), np.sum((tau >= 0.1) & (tau < medium.tau0)), np.sum(tau >= medium.tau0)])
                n[in_medium] = np.array(counts)
        for a, b in zip(n[True].T, n[False].T):
            self.assertGreater(b.mean(), 0.2)
            self.assertLess(abs(a.mean() - b.mean()), 4 * math.sqrt((a.var() + b.var()) / len(a)))

    def test_energy_with_medium_radiation(self):
        """
        All emissions conserve the energy in the fluid's rest frame if the hard scattering is at rest there too, whatever the shares
        of N_0 and N_1. If it is not, those without any N_0 still do.
        """
        use_spectrum(self, stub_spectrum)
        config.jet.tauf.VACUUM = True
        rng = np.random.default_rng(9)
        u = np.array([0.0, 0.4, 0.0])
        p_dot_u = lambda q: np.linalg.norm(q) - q @ u
        n_after_split = n_medium_only = n_both = 0
        for i in range(200):
            no_n0 = i % 4 == 0
            p = parton(E=60.0, direction=(1.0, 0.2, 0.1), kt_max=0.1 if no_n0 else math.inf,  # below the infrared cutoff: no N_0
                       source_frame=(0.0, 0.0, 0.0) if no_n0 else tuple(u))
            p0 = p.p3.copy()
            k, x, _ = parton_evolution.evolve_particle(p, BrickMedium(T=0.4, u=u, rmax=3.0), rng=rng)
            self.assertTrue(len(k) == len(x) == len(p.emission_info))
            self.assertTrue(np.all(np.diff([a[0] for a in x]) >= 0.0))
            n_after_split += p.rad_n_after_split
            split = any(not e["first"] for e in p.emission_info)
            final = sum(p_dot_u(q) for q in k) + (0.0 if split else p_dot_u(p.p3))
            if p.rad_n_after_split == 0:  # else the energy of what was dropped is not back in the quarks if it was released before
                self.assertAlmostEqual(final / p_dot_u(p0), 1.0, places=9)
            n_medium_only += no_n0 and len(k) > 0
            n_both += len({e["vacuum"] for e in p.emission_info}) == 2
        self.assertGreater(min(n_medium_only, n_both), 20)
        self.assertGreater(n_after_split, 0)  # the case where the history is cut back did occur

    def test_event_record(self):
        """
        A full vacuum cascade conserves flavour, and the energy in the rest frame of the hard scattering, whatever that is, and
        leaves every color tag with exactly one partner.
        """
        rng = np.random.default_rng(10)
        for i in range(10):
            source = ((0.0, 0.0, 0.0), (0.05, 0.1, 0.9))[i % 2]
            a = parton(21, 80.0, (1.0, 0.0, 2.0 * (i % 2)), source_frame=source)
            b = parton(21, 80.0, (-1.0, 0.1, 2.0 * (i % 2)), source_frame=source)
            a.col, a.acol, b.col, b.acol, b.tag = 101, 102, 102, 101, 1
            event = hard_particles.EventRecord(particles=[a, b])
            energy = lambda q: np.linalg.norm(q) - q @ np.array(source)
            total = energy(a.p3) + energy(b.p3)
            event.spawn_child_particles()
            parton_evolution.evolve_event_in_vacuum(event, TAU0, rng)
            final = [p for p in event if p.status > 0]
            self.assertGreater(len(final), 2)
            self.assertEqual([p.tag for p in event], list(range(len(event))))
            self.assertAlmostEqual(sum(energy(p.p3) for p in final) / total, 1.0, places=9)
            self.assertEqual(sum(np.sign(p.id) for p in final if p.isq), 0)
            col, acol = [p.col for p in final if p.col], [p.acol for p in final if p.acol]
            self.assertEqual(len(set(col)), len(col))
            self.assertEqual(sorted(col), sorted(acol))
            for p in final:
                self.assertTrue((p.col > 0) == (p.isg or p.id > 0) and (p.acol > 0) == (p.isg or p.id < 0))


class TestGenerations(VacuumCase):
    """jet.RAD_GENS: only partons of generation < RAD_GENS radiate, vacuum or medium-induced. Later ones only scatter."""

    def setUp(self):
        super().setUp()
        self._rad_gens = config.jet.RAD_GENS
        config.jet.tauf.VACUUM = True

    def tearDown(self):
        config.jet.RAD_GENS = self._rad_gens
        super().tearDown()

    def cascade(self, rad_gens, seed):
        config.jet.RAD_GENS = rad_gens
        a = parton(21, 80.0, (1.0, 0.0, 0.0), kt_max=80.0)
        b = parton(21, 80.0, (-1.0, 0.1, 0.0), kt_max=80.0)
        a.col, a.acol, b.col, b.acol, b.tag = 101, 102, 102, 101, 1
        event = hard_particles.EventRecord(particles=[a, b])
        event.spawn_child_particles()
        parton_evolution.evolve_event_in_vacuum(event, TAU0, np.random.default_rng(seed))
        return event

    def test_daughters_are_full_emitters(self):
        """What the shells emit starts with the N_0 of a parton from the hard process with the same momentum: nothing is inherited."""
        n = 0
        for seed in range(5):
            for p in self.cascade(1, seed):
                if p.generation == 1:
                    fresh = parton(p.id, np.linalg.norm(p.p3), p.p3)
                    of_daughter, of_fresh = (pi.ShellAccumulator(q, vacuum=True, tau0=0.0).n0 for q in (p, fresh))
                    np.testing.assert_allclose(of_daughter, of_fresh, rtol=1e-9)
                    n += of_fresh.sum() > 0.1
        self.assertGreater(n, 5)

    def test_vacuum_cascade(self):
        """One generation: the hard partons radiate, their emissions do not. No limit: a full cascade."""
        for seed in range(5):
            event = self.cascade(1, seed)
            generations = [p.generation for p in event if p.status > 0]
            self.assertEqual(max(generations), 1)
            for p in event:
                if p.generation == 1:
                    self.assertEqual(p.status, 23)  # never radiated, never split
            self.assertEqual(len(self.cascade(0, seed).particles), 4)  # live copies only
        self.assertGreater(max(p.generation for seed in range(10) for p in self.cascade(float("inf"), seed)), 1)

    def test_splitting(self):
        """In g -> q qbar the sampled quark is the emission, the other one continues the gluon's generation."""
        g = parton(21, 50.0, (1.0, 0.0, 0.0))
        g.generation = 2
        event = hard_particles.EventRecord(particles=[g])
        event.spawn_splitting(0, 2, [np.array([20.0, 1.0, 0.0]), np.array([30.0, -1.0, 0.0])], (0.5, 0.5, 0.0, 0.0))
        self.assertEqual([(p.id, p.generation) for p in event.particles[1:]], [(2, 3), (-2, 2)])
        event.spawn_radiation(0, 1, np.array([5.0, 1.0, 0.0]), (0.6, 0.6, 0.0, 0.0))
        self.assertEqual(event.particles[-1].generation, 4)

    def test_medium(self):
        """Beyond RAD_GENS a parton in the medium neither radiates nor showers in vacuum, but still scatters elastically."""
        use_spectrum(self, stub_spectrum)
        config.jet.COL_MODEL = "flow_sampled"
        medium = BrickMedium(T=0.4, rmax=3.0)
        n = {}
        for rad_gens in (0, 1):
            config.jet.RAD_GENS = rad_gens
            rng = np.random.default_rng(4)
            n[rad_gens] = 0
            for _ in range(10):
                p = parton(E=60.0, direction=(1.0, 0.2, 0.0), kt_max=60.0)
                p0 = p.p3.copy()
                k, x, _ = parton_evolution.evolve_particle(p, medium, rng=rng)
                n[rad_gens] += len(k)
                if rad_gens == 0:
                    self.assertGreater(np.linalg.norm(p.p3 - p0), 0.0)  # kicked
        self.assertEqual(n[0], 0)
        self.assertGreater(n[1], 0)


class TestHandover(unittest.TestCase):
    def test_limits_from_pythia(self):
        import pythia
        kw = dict(pThatmin=50.0, pThatmax=200.0, type="dijet", do_shower=True, y_min=0.0, y_max=1.0, boost_min=0.0,
                  boost_max=1.0, t=0.01, x=0.0, y=0.0, z=0.0)
        n_above = n_fsr = 0
        for seed in (1, 2, 3, 4):
            event, _ = pythia.scattering(seed=seed, fsr_tauf_veto=True, tau0=TAU0, **kw)
            for p in event:
                if p.status <= 0:
                    continue
                self.assertIn(p.ceiling_source, ("pythia_scale", "hard"))
                self.assertGreaterEqual(p.kt_max, p.scalein * (1 - 1e-9))  # the lineage starts at or above the last scale
                self.assertTrue(0.0 <= p.xi_max <= 2.0)
                n_above += p.kt_max > p.scalein * 1.001
                n_fsr += p.ceiling_source == "pythia_scale"
            event.spawn_child_particles()  # the live copies keep the limits
            for child in (p for p in event if p.status > 0):
                source = event[child.mother1]
                self.assertEqual((child.kt_max, child.xi_max, child.ceiling_source, child.source_frame),
                                 (source.kt_max, source.xi_max, source.ceiling_source, source.source_frame))
        self.assertGreater(n_above, 0)
        self.assertGreater(n_fsr, 0)

    def test_hard_process_only(self):
        """Without a shower, two partons from the hard vertex, limited by the scale of the hard process."""
        import pythia
        for seed in (1, 2, 3):
            event, _ = pythia.scattering(seed=seed, fsr_tauf_veto=True, tau0=TAU0, pThatmin=50.0, pThatmax=200.0, type="dijet",
                                         do_shower=False, y_min=0.0, y_max=1.0, boost_min=0.0, boost_max=1.0, t=0.01, x=1.0, y=2.0)
            final = [p for p in event if p.status > 0]
            self.assertEqual(len(final), 2)
            for p in final:
                self.assertAlmostEqual(p.kt_max, event.meta["pTHat"], places=6)
                self.assertEqual((p.t_0, p.x_0, p.y_0, p.z_0, p.ceiling_source), (0.01, 1.0, 2.0, 0.0, "hard"))
                self.assertEqual(p.source_frame, final[0].source_frame)
                self.assertLess(np.hypot(*p.source_frame[:2]), 1e-9)  # moves along the beam only
            at_rest = [pi.boost_momentum(p.p3, p.source_frame) for p in final]
            np.testing.assert_allclose(at_rest[0], -at_rest[1], atol=1e-3)  # Pythia's quarks have masses, boost_momentum neglects them

    def test_frame_of_every_scattering(self):
        """With ISR and MPI, every parton knows the scattering that it comes from. Emissions keep the frame of their emitter."""
        import pythia
        kw = dict(pThatmin=50.0, pThatmax=200.0, type="dijet", do_shower=True, y_min=0.0, y_max=1.0, boost_min=0.0, boost_max=1.0)
        n_frames = []
        for seed in (1, 2, 3, 4):
            event, _, record = pythia.scattering(seed=seed, fsr_tauf_veto=True, tau0=TAU0, isr=True, mpi=True, pythia_event=True, **kw)
            totals = {}
            for i in (i for i in range(record.size()) if record[i].status() > 0):
                key, outgoing = pythia.scattering_of(record, i)
                self.assertEqual(key is None, record[i].statusAbs() == 63)  # only beam remnants belong to none
                self.assertLess(np.linalg.norm(event[i].source_frame), 1.0)
                if key is None:
                    self.assertEqual(event[i].source_frame, (0.0, 0.0, 0.0))
                else:
                    self.assertIn(record[key].statusAbs(), (23, 33))
                    self.assertEqual(totals.setdefault(key, (event[i].source_frame, []))[0], event[i].source_frame)
                    if outgoing:
                        totals[key][1].append([record[i].e(), record[i].px(), record[i].py(), record[i].pz()])
            for frame, momenta in totals.values():
                P = np.sum(momenta, axis=0)
                np.testing.assert_allclose(P[1:] / P[0], frame, atol=1e-9)
            n_frames.append(len(totals))
        self.assertGreater(max(n_frames), 2)
        gluon = parton()
        gluon.source_frame = (0.1, 0.0, 0.5)
        event = hard_particles.EventRecord(particles=[gluon])
        event.spawn_radiation(0, 0, np.array([5.0, 1.0, 0.0]), (0.6, 0.6, 0.0, 0.0))
        event.spawn_splitting(0, 2, [np.array([20.0, 1.0, 0.0]), np.array([30.0, -1.0, 0.0])], (0.7, 0.7, 0.0, 0.0))
        self.assertEqual({p.source_frame for p in event}, {(0.1, 0.0, 0.5)})


if __name__ == "__main__":
    unittest.main()
