"""
Tests for the brick suite: its analytic references and its configs. The shower itself is compared by running the suite.

Run from the project root (needs user_config.yml):
    python -m unittest tests.test_brick_suite -v
"""
import os
import sys
import unittest
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import brick_reference  # noqa: E402
import brick_suite  # noqa: E402
import config  # noqa: E402
import coupling  # noqa: E402
import hard_particles  # noqa: E402
import media  # noqa: E402
import plasma_interaction as pi  # noqa: E402


def parton(pid, E=100.0):
    return hard_particles.Particle(id=pid, px=E, py=0.0, pz=0.0, t=0.01, col=101, acol=102, tag=0, status=23)


class TestReferences(unittest.TestCase):
    def test_vacuum_spectrum(self):
        """The spectrum written out in brick_reference is what the shells are filled with."""
        for soft in (False, True):
            with mock.patch.multiple(config.jet.tauf, N0_KT_MIN=max(0.5, config.constants.N0_KT_FLOOR), N0_ANGULAR_ORDERING=False, N0_GTOQQ=False, N0_SOFT=soft):
                for pid in (21, 1):
                    acc = pi.ShellAccumulator(parton(pid), vacuum=True, tau0=0.0)
                    n0 = brick_reference.n0(acc.k_edges, acc.w_edges, 100.0, pid, config.jet.tauf.N0_KT_MIN, soft=soft)
                    self.assertLess(abs(n0.sum() / acc.n0[0].sum() - 1), 0.005)
                    self.assertLess(np.abs(n0 - acc.n0[0]).max(), 0.02 * acc.n0[0].max())

    def test_medium_spectrum(self):
        """Two adjacent layers with equal temperature are one, and the sum is close to what the shells accumulate."""
        acc = pi.ShellAccumulator(parton(21))
        medium = media.brick(T=0.3, rmax=2.3, resolution=241, tau0=0.37)
        p = parton(21)
        for _ in range(36):
            p.prop(dt=0.01)
        for _ in range(15):
            acc.accumulate(p, medium, dt=0.1)
            p.prop(dt=0.1)
        steps = brick_reference.temperature_steps(p.history, medium)
        self.assertEqual(len(steps), 1)
        np.testing.assert_allclose(steps[0], (0.36, 1.86, 0.3), atol=1e-9)
        one = brick_reference.n1(acc.k_edges, acc.w_edges, 100.0, 21, steps, n_sub=24)
        two = brick_reference.n1(acc.k_edges, acc.w_edges, 100.0, 21, [(0.36, 1.0, 0.3), (1.0, 1.86, 0.3)], n_sub=24)
        np.testing.assert_allclose(one, two, atol=1e-10)
        self.assertLess(abs(acc.counts.sum() / one.sum() - 1), 0.07)  # the error of the shell grid: 6.2% with two loops

    def test_scattering(self):
        """The distribution of p_perp against sampled kicks, and its limits."""
        steps, rng = [(0.0, 1.0, 0.3), (1.0, 2.0, 0.25)], np.random.default_rng(1)
        edges = np.array([0.0, 0.3, 0.7, 1.5, 3.0, 6.0, 12.0, 50.0])
        with mock.patch.multiple(config.jet.elastic, Q_FACTOR=3.0, CUTOFF_FRAME="rest"):
            probability, mean_p2, number = brick_reference.elastic(edges, 100.0, 21, steps)
        self.assertLess(abs(probability.sum() - 1), 1e-3)
        n, p, sum_q2, happened = 40000, 0.0, 0.0, 0
        for z0, z1, T in steps:
            mu = pi.mu_DeBye(T=T)
            inside = 1.0 / (1.0 + mu / 300.0)
            k = rng.poisson((z1 - z0) * pi.inv_lambda(T, hard_pid=21) / brick_reference.HBARC * inside, n)
            r = rng.random(k.sum()) * inside
            q, phi, owner = mu * np.sqrt(r / (1 - r)), rng.uniform(0, 2 * np.pi, k.sum()), np.repeat(np.arange(n), k)
            q *= rng.random(q.size) < (coupling.exchange(q ** 2) / config.constants.ALPHA_MAX) ** 2  # trials at the largest coupling
            happened += (q > 0).sum() / n
            p = p + np.array([np.bincount(owner, q * f(phi), n) for f in (np.cos, np.sin)])
            sum_q2 += (q ** 2).sum() / n
        self.assertLess(abs(sum_q2 / mean_p2 - 1), 0.03)
        self.assertLess(abs(happened / number - 1), 0.01)
        observed = np.histogram(np.hypot(*p), edges)[0]
        self.assertLess((np.abs(observed - n * probability) / np.sqrt(n * probability)).max(), 4.5)


class TestConfigs(unittest.TestCase):
    def test_arms_are_valid(self):
        """Every arm only overrides options of base.yml (arm_config stops otherwise) and has a title."""
        arms = brick_suite.all_arms()
        self.assertIn("n1_fixed", arms)
        titles = [brick_suite.arm_config(arm)["suite"]["TITLE"] for arm in arms]
        self.assertEqual(len(set(titles)), len(arms))

    def test_options(self):
        cfg = brick_suite.arm_config("n1", ["jet.COL_MODEL=flow_sampled_exact", "mode.BRICK.T=0.4", "jet.RAD_GENS=null"])
        self.assertEqual((cfg["jet"]["COL_MODEL"], cfg["mode"]["BRICK"]["T"], cfg["jet"]["RAD_GENS"]), ("flow_sampled_exact", 0.4, None))
        with self.assertRaises(SystemExit):
            brick_suite.arm_config("n1", ["jet.tauf.RECOL=False"])


if __name__ == "__main__":
    unittest.main()
