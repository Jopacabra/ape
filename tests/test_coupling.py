"""
Tests for the running coupling (coupling.py).

Run from the project root (needs user_config.yml, as for the other tests):
    python -m unittest tests.test_coupling -v
"""
import copy
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config  # noqa: E402
import coupling  # noqa: E402
import plasma_interaction as pi  # noqa: E402
from tests.fixed_coupling import fixed_coupling  # noqa: E402


class TestRunning(unittest.TestCase):
    def test_one_loop(self):
        """d(1 / alpha_s) / d ln(Q^2) = (33 - 2 n_f) / (12 pi), and the value at M_Z."""
        self.assertAlmostEqual(float(coupling.alpha_s(coupling.M_Z ** 2)), coupling.ALPHAS_MZ, places=14)
        for Q, n_f in ((0.6, 3), (1.4, 3), (1.6, 4), (4.7, 4), (4.9, 5), (300.0, 5)):
            slope = (1 / coupling.alpha_s(Q ** 2 * 1.001) - 1 / coupling.alpha_s(Q ** 2)) / np.log(1.001)
            self.assertAlmostEqual(slope, (33 - 2 * n_f) / (12 * np.pi), places=9)

    def test_exchange(self):
        """Frozen at ALPHA_MAX below the freezing scale, alpha_s above, down to q = 0. The slope is the derivative."""
        q2 = np.concatenate([[0.0, 1e-9, 0.1], np.geomspace(0.12, 1e5, 400)])
        for alpha_max in (0.16, 0.27, 0.5, 2.0):
            with mock.patch.object(config.constants, "ALPHA_MAX", alpha_max):
                q0 = coupling.freezing_scale()
                alpha, (squared, slope) = coupling.exchange(q2), coupling.exchange_squared(q2)
                self.assertAlmostEqual(float(coupling.alpha_s(q0 ** 2)), alpha_max, places=12)
                np.testing.assert_allclose(alpha[q2 < q0 ** 2], alpha_max, rtol=1e-14)
                np.testing.assert_allclose(alpha[q2 > q0 ** 2], coupling.alpha_s(q2[q2 > q0 ** 2]), rtol=1e-14)
                np.testing.assert_allclose(squared, alpha ** 2, rtol=1e-14)
                np.testing.assert_array_equal(slope[q2 < q0 ** 2], 0.0)
                q = np.array([1.2, 3.0, 20.0]) * q0 * 1.01
                numeric = np.log(coupling.exchange(q ** 2 * 1.0001) / coupling.exchange(q ** 2 / 1.0001)) / np.log(1.0001)
                np.testing.assert_allclose(coupling.exchange_squared(q ** 2)[1], numeric, rtol=1e-3)

    def test_emission_and_debye(self):
        with mock.patch.object(config.jet.tauf, "N0_KT_MIN", 0.5), mock.patch.object(config.constants, "ALPHA_MAX", 0.4):
            np.testing.assert_allclose(coupling.emission(np.array([0.0, 0.1, 0.25, 9.0])), coupling.alpha_s(np.array([0.25, 0.25, 0.25, 9.0])))
            self.assertEqual(coupling.debye(0.2), 0.4)  # 2 pi T = 1.3 GeV, alpha_s = 0.53
            self.assertAlmostEqual(coupling.debye(0.5), float(coupling.alpha_s(np.pi ** 2)), places=14)

    def test_screening(self):
        """mu follows ALPHA_MAX only until alpha_s(2 pi T) is reached, 0.44 at T = 0.25 GeV."""
        mu = []
        for alpha_max in (0.2, 0.3, 0.5, 0.8):
            with mock.patch.object(config.constants, "ALPHA_MAX", alpha_max):
                mu.append(pi.mu_DeBye(0.25))
        limit = float(coupling.alpha_s((2 * np.pi * 0.25) ** 2))
        np.testing.assert_allclose(mu, 0.25 * np.sqrt(4 * np.pi * np.minimum([0.2, 0.3, 0.5, 0.8], limit) * 4 / 3), rtol=1e-12)
        self.assertTrue(0.3 < limit < 0.5)

    def test_fixed_coupling(self):
        """The helper of the tests replaces every function, and only while it is used."""
        q2 = np.array([0.0, 1.0, 1e4])
        with fixed_coupling(0.3):
            for function in (coupling.emission, coupling.exchange, coupling.debye, lambda q2: np.sqrt(coupling.exchange_squared(q2)[0])):
                np.testing.assert_allclose(function(q2), 0.3)
            np.testing.assert_array_equal(coupling.exchange_squared(q2)[1], 0.0)
            self.assertEqual((config.constants.ALPHA_MAX, coupling.freezing_scale()), (0.3, np.inf))
        self.assertLess(coupling.exchange(1e4), 0.2)


class TestConfig(unittest.TestCase):
    """What config.py refuses, each in its own process."""

    def load(self, change):
        with open(os.path.join(ROOT, "config.yml")) as f:
            cfg = copy.deepcopy(yaml.safe_load(f))
        change(cfg)
        with tempfile.NamedTemporaryFile("w", suffix=".yml") as f:
            yaml.safe_dump(cfg, f)
            f.flush()
            return subprocess.run([sys.executable, "-c", "import config; print(config.constants.ALPHA_MAX)"], cwd=ROOT, capture_output=True,
                                  text=True, env=dict(os.environ, APE_CONFIG=f.name))

    def test_refused(self):
        self.assertEqual(self.load(lambda c: None).returncode, 0)
        for change, message in ((lambda c: c["global_constants"].update(G=2.1), "replaced by global_constants.ALPHA_MAX"),
                                (lambda c: c["global_constants"].update(ALPHA_MAX=0.0), "must be positive"),
                                (lambda c: c["jet"].update(RAD_MODEL="iso_analytic"), "Unknown jet.RAD_MODEL"),
                                (lambda c: c["jet"].update(COL_MODEL="flow_lla"), "Unknown jet.COL_MODEL")):
            done = self.load(change)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn(message, done.stderr)


if __name__ == "__main__":
    unittest.main()
