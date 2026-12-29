"""
Tests for run_setup.py: the command line, run directory and seeds of the tasks of evolve_jet.py. Fast, no medium.

Run from the project root:
    python -m unittest tests.test_run_setup -v
"""
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import run_setup  # noqa: E402

PROJECT = Path(__file__).resolve().parent.parent


class TestParseArgs(unittest.TestCase):
    def test_defaults(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SLURM_ARRAY_TASK_ID", None)
            args = run_setup.parse_args([])
        self.assertEqual((args.config, args.run_name, args.results_dir, args.task), (None, None, "results", 0))

    def test_task_from_slurm(self):
        with mock.patch.dict(os.environ, {"SLURM_ARRAY_TASK_ID": "17"}):
            self.assertEqual(run_setup.parse_args([]).task, 17)
            self.assertEqual(run_setup.parse_args(["--task", "3"]).task, 3)  # the command line wins

    def test_bad_values(self):
        for argv in (["--task", "-1"], ["--run-name", "a/b"], ["--run-name", ".."], ["--run-name", ""]):
            with self.subTest(argv=argv), mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                run_setup.parse_args(argv)

    def test_plots(self):
        args = run_setup.parse_args([])
        self.assertEqual((args.show_plots, args.save_plots, args.max_plots), (None, None, None))  # mode.PLOTS decides
        args = run_setup.parse_args(["--show-plots", "--save-plots", "3Dz", "3Detas", "--max-plots", "0"])
        self.assertEqual((args.show_plots, args.save_plots, args.max_plots), (["2D"], ["3Dz", "3Detas"], 0))
        for argv in (["--show-plots", "4D"], ["--save-plots", "2d"], ["--max-plots", "-1"]):
            with self.subTest(argv=argv), mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                run_setup.parse_args(argv)

    def test_default_run_name(self):
        self.assertEqual(run_setup.default_run_name("/x/runs/tauf_g2.yml"), "tauf_g2")


class TestRunSeed(unittest.TestCase):
    def test_config_seed_wins(self):
        self.assertEqual(run_setup.run_seed(42, True, {"SLURM_ARRAY_JOB_ID": "1000"}), (42, "config"))

    def test_from_array_job(self):
        """Shared by the tasks of an array; arrays with close job ids get far apart seeds."""
        seeds = [run_setup.run_seed(7, False, {"SLURM_ARRAY_JOB_ID": str(job)}) for job in (1000, 1000, 1001)]
        self.assertEqual(seeds[0], seeds[1])
        self.assertEqual(seeds[0][1], "slurm_array_job")
        self.assertGreater(abs(seeds[0][0] - seeds[2][0]), 10 ** 6)
        self.assertTrue(all(0 <= s < run_setup.PYTHIA_MAX_SEED for s, _ in seeds))

    def test_random_without_array(self):
        self.assertEqual(run_setup.run_seed(7, False, {"SLURM_JOB_ID": "5"}), (7, "random"))


class TestEventFailures(unittest.TestCase):
    def run_events(self, outcomes, **kwargs):
        failures = run_setup.EventFailures(**kwargs)
        for n, failed in enumerate(outcomes):
            failures.record(failed)
            if failures.too_many:
                return n + 1, failures
        return None, failures

    def test_systematic_error_ends_the_task(self):
        stop, failures = self.run_events([True] * 100)
        self.assertEqual((stop, failures.failed), (10, 10))

    def test_rare_failures_are_skipped(self):
        stop, failures = self.run_events(([True] + [False] * 19) * 50)  # 5%
        self.assertIsNone(stop)
        self.assertEqual((failures.finished, failures.failed), (1000, 50))

    def test_fraction_after_the_minimum(self):
        stop, _ = self.run_events([False] * 200 + [True] * 100)  # k failures: k > (200 + k) / 10 first at k = 23
        self.assertEqual(stop, 223)


class TestTaskSeeds(unittest.TestCase):
    def test_pythia_seeds_distinct_in_a_run(self):
        num_hard = 50
        seeds = [run_setup.TaskSeeds(12345, t, num_hard).pythia_seed(i) for t in range(20) for i in range(num_hard)]
        self.assertEqual(len(set(seeds)), len(seeds))
        self.assertTrue(all(1 <= s <= run_setup.PYTHIA_MAX_SEED for s in seeds))

    def test_pythia_seed_as_before_for_task_0(self):
        """Task 0 keeps the old SEED + i inside Pythia's range; outside it wraps, and never gives 0 (a seed from the clock)."""
        self.assertEqual(run_setup.TaskSeeds(12345, 0, 10).pythia_seed(3), 12348)
        self.assertEqual(run_setup.TaskSeeds(0, 0, 10).pythia_seed(0), run_setup.PYTHIA_MAX_SEED)
        self.assertEqual(run_setup.TaskSeeds(run_setup.PYTHIA_MAX_SEED, 0, 10).pythia_seed(1), 1)

    def test_tasks_differ_and_repeat(self):
        a, b, a_again = (run_setup.TaskSeeds(7, t, 10) for t in (0, 1, 0))
        labels = {t: [s.new_label() for _ in range(5)] for t, s in (("a", a), ("b", b), ("a_again", a_again))}
        self.assertEqual(labels["a"], labels["a_again"])
        self.assertFalse(set(labels["a"]) & set(labels["b"]))
        self.assertNotEqual(a.module_state, b.module_state)
        self.assertEqual(a.module_state, a_again.module_state)
        self.assertNotEqual(a.hadronizer_seed, b.hadronizer_seed)
        self.assertEqual((a.medium_seed, b.medium_seed), (7, 8))
        worker_a, worker_b = a.worker_seeds(3), b.worker_seeds(3)
        states = {tuple(s.generate_state(4)) for s in worker_a + worker_b}
        self.assertEqual(len(states), 6)

    def test_generators_of_events(self):
        """The same for a repeated task, and different for every event, purpose and task, and from the other generators of the task."""
        def first(task, i, purpose):
            return run_setup.TaskSeeds(7, task, 10).event_rng(i, purpose).integers(2 ** 63)
        self.assertEqual(first(1, 3, "pp"), first(1, 3, "pp"))
        s = run_setup.TaskSeeds(7, 0, 10)
        others = [np.random.default_rng(w).integers(2 ** 63) for w in s.worker_seeds(5)]
        draws = [first(t, i, p) for t in (0, 1) for i in range(5) for p in ("point", "pp")] + others
        self.assertEqual(len(set(draws)), len(draws))
        with self.assertRaises(ValueError):
            s.event_rng(0, "other")

    def test_labels_in_range(self):
        s = run_setup.TaskSeeds(1, 0, 1)
        for _ in range(1000):
            label = s.new_label()
            self.assertTrue(run_setup.LABEL_RANGE[0] <= label < run_setup.LABEL_RANGE[1])
            self.assertLess(label, 2 ** 63)  # the i8 of the analysis features


class TestRunDirectory(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = self.root / "run.yml"
        self.config.write_text("mode:\n  NUM_HARD: 2  # per task\n  SEED: 5\n")

    def tearDown(self):
        self.tmp.cleanup()

    def directory(self, task=0):
        run = run_setup.RunDirectory(self.root / "results", "run", task)
        run.make()
        return run

    def test_layout(self):
        run = self.directory(4)
        for kind in "mvs":
            self.assertTrue((self.root / "results/run/hepmc" / kind).is_dir())
        self.assertEqual(run.log, self.root / "results/run/logs/task_4.log")
        self.assertEqual(run.task_info, self.root / "results/run/tasks/task_4.jsonl")

    def test_control_shares_pp_and_soft_events(self):
        run = self.directory()
        (run.hepmc["v"] / "vac_1.dat").write_text("pp")
        for _ in range(2):  # also when another task has made it
            m = run.make_control("keep")
        self.assertEqual(m, run.path / "hepmc_keep" / "m")
        self.assertEqual(list(m.iterdir()), [])
        self.assertEqual((run.path / "hepmc_keep" / "v" / "vac_1.dat").read_text(), "pp")
        self.assertTrue((run.path / "hepmc_keep" / "s").is_dir())

    def test_plot_limit(self):
        run = self.directory()
        self.assertFalse(run.plots.exists())  # only made for the first plot
        self.assertIsNone(run.reserve_plot("1_2D.png", 0))
        paths = [run.reserve_plot(f"{label}_2D.png", 2) for label in (1, 2, 3)]
        self.assertEqual(paths, [run.plots / "1_2D.png", run.plots / "2_2D.png", None])
        self.assertEqual(run.reserve_plot("1_2D.png", 2), paths[0])  # the same event again: replaced
        self.assertIsNone(self.directory(1).reserve_plot("4_2D.png", 2))  # shared by the tasks of the run
        self.assertEqual(run.count_plots(), 2)

    def test_plot_limit_concurrent(self):
        """Never more than the limit, also when many save at the same time."""
        granted, start = [], threading.Barrier(16)

        def reserve(task):
            run = self.directory(task)
            start.wait()
            granted.extend(p for p in (run.reserve_plot(f"{task}_{n}.png", 20) for n in range(10)) if p is not None)
        threads = [threading.Thread(target=reserve, args=(t,)) for t in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertLessEqual(len(granted), 20)
        self.assertGreater(len(granted), 0)
        self.assertEqual(set(granted), set(self.directory().plots.iterdir()))

    def test_config_same_content_accepted(self):
        run = self.directory()
        run.install_config(self.config)
        other = self.root / "other.yml"
        other.write_text("# the same, differently written\nmode: {SEED: 5, NUM_HARD: 2}\n")
        self.directory(1).install_config(other)
        self.assertEqual(run.config.read_text(), self.config.read_text())  # the first copy stays
        self.assertEqual([p.name for p in run.path.iterdir() if p.name.startswith(".")], [])  # no temporary left

    def test_config_conflict(self):
        self.directory().install_config(self.config)
        other = self.root / "other.yml"
        other.write_text("mode:\n  NUM_HARD: 3\n  SEED: 5\n")
        with self.assertRaises(run_setup.RunConflict):
            self.directory(1).install_config(other)

    def test_config_concurrent(self):
        """Tasks starting together: one copy wins, all agree, none fails."""
        errors = []

        def install(task):
            try:
                self.directory(task).install_config(self.config)
            except Exception as e:  # noqa: BLE001
                errors.append(e)
        threads = [threading.Thread(target=install, args=(t,)) for t in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])

    def test_task_info(self):
        run = self.directory(2)
        with mock.patch.dict(os.environ, {"SLURM_JOB_ID": "99"}):
            info = run.write_task_info(run_setup.TaskSeeds(5, 2, 2), self.config, PROJECT, "slurm_array_job", {"cuts": {}})
        self.assertEqual(json.loads(run.task_info.read_text()), info)
        self.assertEqual((info["task"], info["seed"], info["seed_source"], info["pythia_seeds"], info["slurm"]),
                         (2, 5, "slurm_array_job", [9, 10], {"SLURM_JOB_ID": "99"}))
        self.assertEqual(info["hard_process"], {"cuts": {}})
        self.assertEqual(info["git_diff"] is not None, info["git_dirty"])
        if info["git_diff"]:
            self.assertTrue((run.task_info.parent / info["git_diff"]).exists())

    def test_task_info_kept_when_started_again(self):
        """A task started again appends: the seed of the first start (random, e.g. locally) is not lost."""
        run = self.directory(0)
        run.write_task_info(run_setup.TaskSeeds(111, 0, 2), self.config, self.root, "random")
        run.write_task_info(run_setup.TaskSeeds(222, 0, 2), self.config, self.root, "random")
        lines = [json.loads(line) for line in run.task_info.read_text().splitlines()]
        self.assertEqual([line["seed"] for line in lines], [111, 222])
        self.assertEqual((lines[0]["git_commit"], lines[0]["git_dirty"], lines[0]["git_diff"]), (None, False, None))


if __name__ == "__main__":
    unittest.main()
