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
