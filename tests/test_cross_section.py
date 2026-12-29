"""
Tests for the cross section of the hard process: cross_section.py and pythia.cross_section_counts. In a window of rapidity wider than that of production,
where Pythia is fast.
"""
import contextlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cross_section  # noqa: E402
import pythia  # noqa: E402

WINDOW = dict(pThatmin=20.0, pThatmax=300.0, type="dijet", do_shower=False, y_min=0.0, y_max=1.5, boost_min=0.0, boost_max=1.5)


def changed_settings(**process):
    py, hooks = pythia.hard_pythia(tau0=0.37, **process)
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "settings.cmnd")
        py.settings.writeFile(path, False)
        with open(path) as f:
            return set(f.read().splitlines()), {k: v for k, v in vars(hooks).items() if k not in ("_pythia", "this")}


class TestOneDefinition(unittest.TestCase):
    def test_only_the_bias_and_the_seed_differ(self):
        """The events and the cross section have the same Pythia and the same hooks."""
        events, event_hooks = changed_settings(seed=1)
        sigma, sigma_hooks = changed_settings(seed=2, biased=False)
        names = {line.split("=")[0].strip() for line in events ^ sigma}
        self.assertEqual(names, {"Random:seed", "PhaseSpace:bias2Selection"} | ({"PhaseSpace:bias2SelectionPow"} & names))
        self.assertEqual({k: v for k, v in event_hooks.items()}, sigma_hooks)

    def test_cross_section_uses_the_settings_of_the_events(self):
        """scattering() and cross_section_counts() ask hard_pythia for the same process."""
        with mock.patch.object(pythia, "hard_pythia", wraps=pythia.hard_pythia) as made, \
                mock.patch.object(pythia, "_initialized_hard_pythia", pythia._initialized_hard_pythia.__wrapped__):
            pythia.scattering(seed=3, tau0=0.37, **WINDOW)
            pythia.cross_section_counts(5, 3, tau0=0.37, **WINDOW)
        events, _, sigma = ({k: v for k, v in call.kwargs.items() if k != "seed"} for call in made.call_args_list)
        self.assertIs(sigma.pop("biased"), False)
        self.assertEqual(events, sigma)

    def test_process_settings(self):
        """They tell processes apart, except by what has no influence on the cross section."""
        ref = pythia.process_settings(**WINDOW)
        self.assertEqual(ref, json.loads(json.dumps(ref)))  # as it is stored
        for same in (dict(biased=False), dict(selection_power=2), dict(tau0=0.6), dict(seed=9)):
            self.assertEqual(pythia.process_settings(**{**WINDOW, **same}), ref, same)
        for other in (dict(pThatmin=10.0), dict(y_max=0.1), dict(boost_max=0.1), dict(type="gamma-jet"), dict(do_shower=True, tau0=0.6)):
            self.assertNotEqual(pythia.process_settings(**{**WINDOW, **other}), ref, other)

    def test_shower_needs_tau0(self):
        with self.assertRaises(ValueError):
            pythia.process_settings(**{**WINDOW, "do_shower": True, "fsr_tauf_veto": True})


class TestEstimate(unittest.TestCase):
    def test_combine(self):
        batches = [dict(tried=100, sigma_total=2.0, sigma_total_err=0.0, selected=50, accepted=10, allowed=9),
                   dict(tried=300, sigma_total=4.0, sigma_total_err=0.0, selected=150, accepted=10, allowed=11 - 2)]
        r = cross_section.combine(batches)
        self.assertAlmostEqual(r["sigma_mb"], 3.5 * 18 / 200)
        self.assertAlmostEqual(r["sigma_accepted_mb"], 3.5 * 20 / 200)
        self.assertAlmostEqual(r["relative_error"], math.sqrt(1 / 18 - 1 / 200))
        self.assertEqual(cross_section.combine([dict(batches[0], allowed=0)])["error_mb"], math.inf)

    def test_agrees_with_reweighted_events(self):
        """
        Against the biased Pythia of the events, with its selected and accepted scatterings counted by their weights. sigmaGen counts them alike,
        and is too large: the reason for a cross section without the bias.
        """
        class Counting(pythia.ApeUserHooks):
            passed, weights = [], []

            def doVetoProcessLevel(self, process):
                veto = super().doVetoProcessLevel(process)
                self.weights.append(self._pythia().infoPython().pTHat() ** -4)
                self.passed.append(not veto)
                return veto

        with mock.patch.object(pythia, "ApeUserHooks", Counting):
            py, hooks = pythia.hard_pythia(seed=4, tau0=0.0, selection_power=4, **WINDOW)
        py.init()
        w, w_allowed = [], []
        for _ in range(40000):
            _, bad = pythia.next_hard_event(py)
            w.append(hooks.weights[-1])
            w_allowed.append(w[-1] * (bad is None))
        info, all_w = py.infoPython(), np.array(hooks.weights)
        n_selected, w_allowed = len(all_w), np.array(w_allowed)
        self.assertEqual((info.nSelected(), info.nAccepted()), (n_selected, len(w)))
        total = info.sigmaGen() * n_selected / len(w)  # without the cuts
        reweighted = total * w_allowed.sum() / all_w.sum()
        error = math.sqrt((w_allowed ** 2).sum()) / w_allowed.sum()

        result = cross_section.measure(0.01, 5, batch=4000, **WINDOW)
        self.assertLess(result["relative_error"], 0.01)
        self.assertLess(abs(reweighted / result["sigma_mb"] - 1), 4 * math.hypot(error, result["relative_error"]))
        self.assertGreater(info.sigmaGen(), 1.2 * result["sigma_accepted_mb"])

    def test_error_is_the_scatter(self):
        results = [cross_section.combine([pythia.cross_section_counts(400, 100 + i, tau0=0.0, **WINDOW)]) for i in range(25)]
        pulls = np.array([r["sigma_mb"] for r in results])
        pulls = (pulls - pulls.mean()) / np.mean([r["error_mb"] for r in results])
        self.assertTrue(0.6 < pulls.std(ddof=1) < 1.45, pulls.std(ddof=1))  # +- 0.14 expected

    def test_workers_do_not_matter(self):
        one, two = (cross_section.measure(0.04, 6, workers=n, batch=300, **WINDOW) for n in (1, 2))
        self.assertEqual(one, two)
        self.assertGreater(one["accepted"], 300)  # several batches

    def test_batch_seeds(self):
        self.assertEqual(len({cross_section.batch_seed(s, i) for s in (1, 2) for i in range(500)}), 1000)


class TestFile(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.run_dir = Path(directory.name) / "x"
        (self.run_dir / "tasks").mkdir(parents=True)
        self.process = {"PhaseSpace:pTHatMin": "10.", "cuts": {"y_max": "0.1"}}
        self.content = {"sigma_mb": 2e-3, "error_mb": 1e-5, "hard_process": self.process}

    def task(self, n, *processes):
        (self.run_dir / "tasks" / f"task_{n}.jsonl").write_text("".join(json.dumps(p) + "\n" for p in processes))

    def test_missing(self):
        with self.assertRaisesRegex(cross_section.CrossSectionError, "python cross_section.py --config .*--run-name x"):
            cross_section.load(self.run_dir)

    def test_round_trip(self):
        cross_section.save(self.run_dir, self.content)
        self.task(0, {"hard_process": self.process})
        self.assertEqual(cross_section.load(self.run_dir), self.content)
        self.assertEqual([p.name for p in self.run_dir.iterdir() if p.is_file()], [cross_section.FILE_NAME])

    def test_other_process_refused(self):
        cross_section.save(self.run_dir, self.content)
        self.task(0, {"hard_process": self.process})
        self.task(1, {"hard_process": self.process}, {"hard_process": {**self.process, "PhaseSpace:pTHatMin": "2."}})
        with self.assertRaisesRegex(cross_section.CrossSectionError, "task_1.*pTHatMin: 10. / 2."):
            cross_section.load(self.run_dir)

    def test_old_tasks_unchecked(self):
        cross_section.save(self.run_dir, self.content)
        self.task(0, {"seed": 1})
        with self.assertLogs(level="WARNING"):
            self.assertEqual(cross_section.load(self.run_dir), self.content)

    def test_hard_per_collision(self):
        features = {"run_dir": np.array(str(self.run_dir))}
        with self.assertRaisesRegex(cross_section.CrossSectionError, "include_soft = False"):
            cross_section.hard_per_collision(features, 70.0, 700.0)
        with self.assertRaisesRegex(cross_section.CrossSectionError, "stage 1"):
            cross_section.hard_per_collision({}, 70.0, 700.0)
        cross_section.save(self.run_dir, self.content)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertAlmostEqual(cross_section.hard_per_collision(features, 70.0, 700.0), 0.02)


class TestScript(unittest.TestCase):
    def run_script(self, directory, **settings):
        with open(ROOT / "config.yml") as f:
            cfg = yaml.safe_load(f)
        cfg["mode"]["SEED"] = 3
        cfg["jet"]["pythia"].update(PTHATMIN=20, RAP_MAX=1.5, BOOST_MAX=1.5, **settings)
        config = Path(directory) / "wide.yml"
        config.write_text(yaml.safe_dump(cfg))
        return subprocess.run([sys.executable, "cross_section.py", "--config", str(config), "--results-dir", directory, "--precision", "0.05", "--workers", "2"],
                              cwd=ROOT, capture_output=True, text=True, timeout=100)

    def test_run(self):
        with tempfile.TemporaryDirectory() as directory:
            done = self.run_script(directory)
            self.assertEqual(done.returncode, 0, done.stderr)
            run_dir = Path(directory) / "wide"
            content = cross_section.load(run_dir)
            self.assertTrue(content["relative_error"] <= 0.05 and content["sigma_mb"] > 0 and content["seed"] == 3)
            self.assertTrue((run_dir / "config.yml").exists())  # as evolve_jet.py has it
            self.assertNotEqual(self.run_script(directory, BOOST_MIN=0.1).returncode, 0)  # another configuration under the same name

    def test_shower_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            done = self.run_script(directory, SHOWER=True)
            self.assertNotEqual(done.returncode, 0)
            self.assertEqual([p.name for p in Path(directory).iterdir()], ["wide.yml"])


if __name__ == "__main__":
    unittest.main()
