"""
Tests for media.py: the analytic media, the choice by name, and the directories for kept hydro events.

Run from the project root (needs user_config.yml):
    python -m unittest tests.test_media -v
"""
import os
import pickle
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import media  # noqa: E402


def at(x, y, tau=1.0):
    return np.array([tau, x, y, 0.0])


class TestAnalyticMedia(unittest.TestCase):
    def test_brick(self):
        medium = media.brick(T=0.4, rmax=3.0)
        self.assertAlmostEqual(medium.temp(at(0.0, 0.0)).item(), 0.4)
        self.assertEqual(medium.temp(at(4.0, 0.0)).item(), 0.0)
        for velocity in (medium.x_vel, medium.y_vel, medium.z_vel):
            self.assertEqual(velocity(at(0.0, 0.0)).item(), 0.0)
        self.assertEqual(medium.tau0, media.TAU0)
        pickle.dumps(medium)  # sent to worker processes

    def test_slab_with_gradients(self):
        medium = media.slab(T=0.3, u=0.5, gradT=0.02, gradu=-0.04, rmax=5.0)
        x = 1.0
        self.assertAlmostEqual(medium.temp(at(x, 0.0)).item(), 0.3 + 0.02 * x)
        self.assertAlmostEqual(medium.x_vel(at(x, 0.0)).item(), 0.5 - 0.04 * x)
        self.assertAlmostEqual(medium.y_vel(at(x, 0.0)).item(), -0.04 * x)
        self.assertAlmostEqual(medium.z_vel(at(x, 0.0)).item(), -0.04 * x)

    def test_by_name(self):
        brick = media.make_medium("brick")
        self.assertTrue(np.array_equal(brick._T, media.brick(T=0.5)._T))
        self.assertAlmostEqual(media.make_medium("BI-brick").temp(np.array([1.0, 0.0, 0.0])).item(), 0.4)
        with self.assertRaises(ValueError):
            media.make_medium("no such medium or file")


class TestStoredEventDirectories(unittest.TestCase):
    def test_lowest_free_number(self):
        with tempfile.TemporaryDirectory() as root:
            first = media.new_stored_event_dir(root, "Duke_avg")
            self.assertEqual(first, os.path.join(root, "stored_events", "Duke_avg", "event_00/"))
            os.makedirs(os.path.join(root, "stored_events", "Duke_avg", "event_02"))
            os.makedirs(os.path.join(root, "stored_events", "Duke_avg", "event_xx"))
            self.assertTrue(media.new_stored_event_dir(root, "Duke_avg").endswith("event_01/"))
            self.assertTrue(media.new_stored_event_dir(root, "Duke_avg").endswith("event_03/"))
            self.assertTrue(os.path.isdir(first))


if __name__ == "__main__":
    unittest.main()
