"""
Tests for the plots of hard events (plotting.py, mode.PLOTS). Fast, without windows and without a medium.

Run from the project root:
    python -m unittest tests.test_plotting -v
"""
import os
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
try:
    import matplotlib
except ImportError:  # optional
    raise unittest.SkipTest("needs matplotlib")
matplotlib.use("agg")
import plotting  # noqa: E402
import run_setup  # noqa: E402


def event():
    """Two partons back to back, one of which starts on the light cone."""
    partons = []
    for sign, z in ((1, 0.0), (-1, 1.0)):
        steps = [(t, sign * (t - 1.0), 0.0, z, sign * 10.0, 0.0, 0.0, 0.0) for t in (1.0, 2.0, 3.0)]
        partons.append(SimpleNamespace(id=21, status=1, rap=0.0, history=steps, x_0=0.0, y_0=0.0, px=sign * 10.0, py=0.0, thermalized=sign < 0))
    return SimpleNamespace(particles=partons, event_x0=0.0, event_y0=0.0)


class TestPlotEvent(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = run_setup.RunDirectory(self.tmp.name, "run", 0)
        self.run.make()

    def reserve(self, *plots):
        return {plot: self.run.reserve_plot(f"1_{plot}.png", 10) for plot in plots}

    def test_every_plot_saved_and_closed(self):
        with mock.patch.object(plotting.plt, "show") as show:
            plotting.plot_event(event(), None, None, "event", save=self.reserve(*run_setup.PLOTS))
        show.assert_not_called()
        self.assertEqual(plotting.plt.get_fignums(), [])  # else they fill the memory
        for plot in run_setup.PLOTS:
            image = matplotlib.image.imread(self.run.plots / f"1_{plot}.png")
            self.assertGreater(image[..., :3].std(), 0.0)
            self.assertEqual(image[0, 0].tolist(), [1.0] * 4)  # white, not transparent

    def test_shown_together_after_saving(self):
        def show(block):
            self.assertTrue(block)
            self.assertEqual(len(plotting.plt.get_fignums()), 2)  # not the one that is only saved
            self.assertGreater((self.run.plots / "1_3Dz.png").stat().st_size, 0)
        with mock.patch.object(plotting.plt, "show", side_effect=show) as shown, \
                mock.patch("matplotlib.backend_bases.FigureManagerBase.set_window_title"):
            plotting.plot_event(event(), None, None, "event", show=["2D", "3Detas"], save=self.reserve("3Dz"))
        shown.assert_called_once()
        self.assertEqual(plotting.plt.get_fignums(), [])

    def test_failed_plot_frees_its_place(self):
        with mock.patch.object(plotting, "event_figure", side_effect=ValueError), self.assertRaises(ValueError):
            plotting.plot_event(event(), None, None, "event", save=self.reserve("2D"))
        self.assertEqual(self.run.count_plots(), 0)

    def test_show_needs_windows(self):
        with self.assertRaisesRegex(RuntimeError, "cannot be shown"):
            plotting.select_backend(show=True)  # agg here


class Hadrons:
    """Stands in for a Pythia event."""
    def __init__(self, phis):
        self.hadrons = [SimpleNamespace(isFinal=lambda: True, y=lambda: 0.0, phi=lambda phi=phi: phi, pT=lambda: 1.0) for phi in phis]

    def size(self):
        return len(self.hadrons)

    def __getitem__(self, i):
        return self.hadrons[i]


class TestPartonHadron(unittest.TestCase):
    X0, Y0 = 3.0, -2.0

    def setUp(self):
        self.addCleanup(plotting.plt.close, "all")
        self.event = event()
        self.event.event_x0, self.event.event_y0 = self.X0, self.Y0
        for p in self.event.particles:
            p.history = [(t, x + self.X0, y + self.Y0, *rest) for t, x, y, *rest in p.history]
            p.x_0, p.y_0 = self.X0 + 1.0, self.Y0  # born away from the hard scattering, which does not matter
        far = event().particles[0]  # formed far outside, never propagated: does not set the size
        far.history = [(100.0, 80.0, 60.0, 0.0, 8.0, 6.0, 0.0, 0.0)]
        self.event.particles.append(far)

    def test_axes_aligned(self):
        """A point has the same place in both axes, for any shape of the window, and nothing is cut off."""
        fig = plotting.plot_parton_hadron(self.event, Hadrons([0.1, 0.1, 2.0]), rap_max=1.5)
        polar, cartesian = fig.axes
        self.assertEqual(polar.name, "polar")
        for size in ((20, 20), (12, 7), (6, 9)):
            fig.set_size_inches(*size)
            fig.canvas.draw()
            for r, phi in ((0.0, 0.0), (2.0, 0.0), (3.0, 1.0), (4.0, 4.0)):
                np.testing.assert_allclose(polar.transData.transform((phi, r)),
                                           cartesian.transData.transform((r * np.cos(phi), r * np.sin(phi))), atol=0.01)
        rings = sorted(c.radius for c in cartesian.patches)
        self.assertAlmostEqual(rings[0], 2.0)  # the trajectories end 2 fm from the hard scattering
        tops = [bar.get_y() + bar.get_height() for bar in polar.patches]
        self.assertAlmostEqual(min(bar.get_y() for bar in polar.patches), rings[1])
        self.assertLess(max(tops), polar.get_rmax())

    def test_thermalized_parton(self):
        """X where it thermalized, dotted from there to the end of the medium, and an x for its final direction on the ring."""
        fig = plotting.plot_parton_hadron(self.event, None, rap_max=1.5)
        lines = fig.axes[0].lines
        path = {line.get_linestyle(): line.get_xdata().tolist() for line in lines if len(line.get_xdata()) > 1 and line.get_xdata()[-1] < 0}
        self.assertEqual(path, {"-": [0.0, -1.0], ":": [-1.0, -2.0]})  # moves by -1 fm per step, the last one with the fluid
        self.assertEqual(sorted(float(line.get_xdata()[0]) for line in lines if line.get_marker() == "x"), [-2.0, -1.0])

    def test_calorimeter_covers_all_angles(self):
        fig = plotting.plot_parton_hadron(self.event, Hadrons(np.linspace(0.01, 2 * np.pi - 0.01, 400)), rap_max=1.5)
        bars = fig.axes[0].patches
        self.assertAlmostEqual(sum(bar.get_width() for bar in bars), 2 * np.pi)
        self.assertGreater(min(bar.get_height() for bar in bars), 0.0)

    def test_medium_at_the_time_of_the_partons(self):
        """The medium at z = 0 and t = distance from the hard scattering, within its lifetime."""
        points = []

        def field(value):
            return lambda x: (points.append(x.copy()), np.full(x.shape[:-1], value))[1]
        medium = SimpleNamespace(tau0=0.5, tauf=1.5, temp=field(0.3), x_vel=field(0.1), y_vel=field(0.2), max_temp=lambda: 0.4)
        plotting.plot_parton_hadron(self.event, None, rap_max=1.5, plasma_object=medium)
        self.assertEqual(len(points), 3)
        for x in points:
            distance = np.hypot(x[..., 1] - self.X0, x[..., 2] - self.Y0)
            self.assertGreater(distance.max(), 1.5)
            np.testing.assert_allclose(x[..., 0], np.clip(distance, 0.5, 1.5))
            self.assertFalse(x[..., 3].any())


class TestConfig(unittest.TestCase):
    """mode.PLOTS, each case in its own process."""

    def load(self, plots, code):
        with open(os.path.join(ROOT, "config.yml")) as f:
            cfg = yaml.safe_load(f)
        cfg["mode"].pop("PLOTS")
        if plots is not None:
            cfg["mode"]["PLOTS"] = plots
        with tempfile.NamedTemporaryFile("w", suffix=".yml") as f:
            yaml.safe_dump(cfg, f)
            f.flush()
            return subprocess.run([sys.executable, "-c", f"from config import mode; p = mode.PLOTS; {code}"], cwd=ROOT,
                                  capture_output=True, text=True, env=dict(os.environ, APE_CONFIG=f.name))

    def test_accepted(self):
        for plots, expected in ((None, ((), (), 100)), ({"SHOW": "2D"}, (("2D",), (), 100)),
                                ({"SAVE": ["3Dz", "3Detas"], "MAX_SAVED": 5}, ((), ("3Dz", "3Detas"), 5))):
            done = self.load(plots, f"assert (p.SHOW, p.SAVE, p.MAX_SAVED) == {expected!r}")
            self.assertEqual(done.returncode, 0, done.stderr)

    def test_refused(self):
        for plots, message in (({"SHOW": ["4D"]}, "must be lists of 2D"), ({"MAX_SAVED": -1}, "must be 0 or more")):
            done = self.load(plots, "")
            self.assertNotEqual(done.returncode, 0)
            self.assertIn(message, done.stderr)


if __name__ == "__main__":
    unittest.main()
