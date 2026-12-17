"""
Tests for single-point lookups in the medium (plasma.plasma), against scipy's RegularGridInterpolator.

Run from the project root with:
    python -m unittest tests.test_plasma -v
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import plasma  # noqa: E402


class TestSinglePoint(unittest.TestCase):
    FIELDS = ("temp", "x_vel", "y_vel", "z_vel", "temp_grad_x")

    def compare(self, medium, points):
        for point in points:
            for name in self.FIELDS:  # arrays of points still go through RegularGridInterpolator
                field = getattr(medium, name)
                np.testing.assert_array_equal(np.ravel(field(point)), field(np.array([point, point]))[:1], err_msg=f"{name} {point}")

    def test_equals_scipy(self):
        """Bit for bit: inside, on grid points, outside (extrapolated), and nan."""
        rng = np.random.default_rng(1)
        t, x, eta = np.linspace(0.37, 10.0, 12), np.linspace(-8.0, 8.0, 15), np.linspace(-3.0, 3.0, 7)
        points = rng.uniform((0.0, -9.0, -9.0, -3.5), (11.0, 9.0, 9.0, 3.5), (200, 4))
        points = np.vstack([points, [(t[0], x[0], x[-1], eta[-1]), (t[-1], x[3], x[4], 0.0), (np.nan, 0.0, 0.0, 0.0)]])
        self.compare(plasma.tabulated_plasma(t, x, *rng.random((3, 12, 15, 15))), points)
        T, ux, uy, uz = rng.random((4, 12, 15, 15, 7))
        self.compare(plasma.tabulated_plasma(t, x, T, ux, uy, boost_invariant=False, etas_space=eta, z_vel_values=uz), points)


if __name__ == "__main__":
    unittest.main()
