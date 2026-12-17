"""
Tests for the automatic coupling fit (coupling_fit/). No hydro event needed.

Run from the project root (needs user_config.yml):
    python -m unittest tests.test_coupling_fit -v
"""
import argparse
import gc
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [PROJECT, os.path.join(PROJECT, "coupling_fit")]
import fit as fitting  # noqa: E402
import pool  # noqa: E402
import run as workflow  # noqa: E402
import config  # noqa: E402
import hard_particles  # noqa: E402
import parton_evolution  # noqa: E402

DATA = os.path.join(PROJECT, "coupling_fit", "data", "CMS_PbPb_5020_30_50_RAA_Table11.csv")


def misbehave(directory, name, how):
    """A task for the pool: leaves a file, or fails in some way."""
    if how == "raise":
        raise ValueError("on purpose")
    if how == "crash":
        os.kill(os.getpid(), signal.SIGSEGV)
    if how == "hang":
        time.sleep(60)
    if how == "crash once" and not os.path.exists(os.path.join(directory, "crashed")):
        open(os.path.join(directory, "crashed"), "w").close()
        os._exit(3)
    open(os.path.join(directory, name), "w").close()


class TestPool(unittest.TestCase):
    def run_pool(self, hows, **kw):
        with tempfile.TemporaryDirectory() as d:
            tasks, done, failed = [(d, str(i), how) for i, how in enumerate(hows)], [], {}
            pool.run_tasks(misbehave, tasks, 3, on_done=lambda t: done.append(t[1]),
                           on_failed=lambda t, reason: failed.update({t[1]: reason}), **{"timeout": 30, **kw})
            return sorted(done), failed, sorted(f for f in os.listdir(d) if f != "crashed")

    def test_all_tasks_done(self):
        done, failed, files = self.run_pool(["ok"] * 20)
        self.assertEqual((len(done), failed, len(files)), (20, {}, 20))

    def test_failures_cost_only_their_own_task(self):
        done, failed, files = self.run_pool(["ok", "raise", "ok", "crash", "hang", "ok", "crash once", "ok"], timeout=1.5)
        self.assertEqual(done, ["0", "2", "5", "6", "7"])
        self.assertEqual(files, done)
        self.assertIn("on purpose", failed["1"])
        self.assertIn("-11", failed["3"])
        self.assertIn("killed", failed["4"])

    def test_workers_die_with_main_process(self):
        """Also if it is killed and cannot clean up."""
        code = ("import sys, time; sys.path.insert(0, 'coupling_fit'); import pool\n"
                "def f(i):\n    import os; print(os.getpid(), flush=True); time.sleep(60)\n"
                "pool.run_tasks(f, [(i,) for i in range(3)], 3, timeout=99)")
        for kill in (signal.SIGKILL, signal.SIGINT):
            main = subprocess.Popen([sys.executable, "-c", code], cwd=PROJECT, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            pids = [int(main.stdout.readline()) for _ in range(3)]
            main.send_signal(kill)
            main.wait(10)
            main.stdout.close()
            time.sleep(0.5)
            for pid in pids:
                self.assertFalse(os.path.exists(f"/proc/{pid}") and "Z" not in open(f"/proc/{pid}/stat").read().split()[2], pid)


def smooth_loss(data):
    """-ln R_AA, close to that of the data."""
    return 0.31 * (np.sqrt(data["lo"] * data["hi"]) / 50.0) ** -0.7


def toy_chunks(directory, g_true, data, couplings, n_chunks=40, size=50, power=5.4, seed=0, yield_pp=5.0):
    """Chunks with -ln R_AA = smooth_loss (g / g_true)^power, and Poisson noise."""
    loss = smooth_loss(data)
    for chunk in range(n_chunks):
        rng = np.random.default_rng([seed, chunk])
        event = np.arange(chunk * size, (chunk + 1) * size)
        weight = rng.uniform(0.5, 1.5, size)
        common = dict(event=event, weight=weight, pTHat=weight, n_ok=np.ones(size), edges=0, n_errors=0, last_error="")
        for case, g in [("pp", 0.0)] + [(fitting.case_name(g), g) for g in couplings]:
            path = fitting.chunk_path(directory, case, chunk)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            mean = yield_pp * np.exp(-loss * (g / g_true) ** power)
            np.savez(path, yields=rng.poisson(mean, (size, len(mean))) / 1.0, **common)


class TestFit(unittest.TestCase):
    def setUp(self):
        self.data = fitting.load_data(DATA, 19.2, 165.0)
        self.settings = {"fit": {"PT_RANGE": [19.2, 165.0], "PT_RANGE_CROSS_CHECK": [48.0, 165.0], "SYS_CORRELATION_LENGTH": 1.0,
                                 "OTHER_CORRELATION_LENGTHS": [0, float("inf")], "BOOTSTRAP_REPLICAS": 300}}

    def test_data(self):
        self.assertEqual(len(self.data["R"]), 12)
        self.assertEqual(tuple(fitting.bin_edges(self.data)[[0, -1]]), (19.2, 165.0))
        self.assertAlmostEqual(self.data["R"][0], 0.5569)
        self.assertAlmostEqual(self.data["taa"][0], 0.0303 / 0.5569)

    def test_covariance(self):
        for length in (0, 0.3, 1.0, np.inf):
            C = fitting.data_covariance(self.data, length)
            np.testing.assert_allclose(np.diag(C), sum(self.data[k] ** 2 for k in ("stat", "sys", "taa", "lumi")))
            self.assertGreater(np.linalg.eigvalsh(C).min(), 0.0)

    def toy_fits(self, g_true, nodes, n_chunks, yield_pp, n_seeds):
        """Fits of toy simulations to data that the toy model describes exactly at g_true."""
        data, results = {**self.data, "R": np.exp(-smooth_loss(self.data))}, []
        for seed in range(n_seeds):
            with tempfile.TemporaryDirectory() as d:
                toy_chunks(d, g_true, data, nodes, n_chunks=n_chunks, seed=seed, yield_pp=yield_pp)
                w, y, _ = fitting.load_chunks(d, ["pp"] + [fitting.case_name(n) for n in nodes], n_chunks)
            surface = fitting.Surface(data, nodes, *fitting.simulated_RAA(w, y, 60, np.random.default_rng(1)))
            results.append(fitting.fit(data, surface, 1.0))
        return np.array([r["g"] for r in results]), np.array([r["error_simulation"] for r in results])

    def test_no_bias_and_right_error_of_simulation(self):
        """Also if g is outside of the simulated couplings. The bootstrap error agrees with the spread of independent simulations."""
        for g_true, yield_pp in ((2.07, 0.4), (2.07, 4.0), (2.35, 0.4)):
            g, error = self.toy_fits(g_true, [1.8, 2.0, 2.2], 20, yield_pp, 16)
            self.assertLess(abs(g.mean() - g_true), 3.5 * g.std(ddof=1) / 4 + 0.005, (g_true, yield_pp))
            self.assertLess(abs(np.log(g.std(ddof=1) / error.mean())), 0.6, (g_true, yield_pp))  # 3 sigma for 16 samples

    def test_fit_all_and_plot(self):
        with tempfile.TemporaryDirectory() as d:
            toy_chunks(d, 2.07, self.data, (1.8, 2.0, 2.2))
            result, plot_data = fitting.fit_all(d, [1.8, 2.0, 2.2], 40, self.settings, DATA)
            for r in (result["main"], result["cross_check"], *result["other_lengths"].values()):
                self.assertLess(abs(r["g"] - 2.07), 0.1)  # smooth_loss is only close to the data
                self.assertTrue(r["interpolated"])
                self.assertLess(r["error_simulation"], r["error_data"])
            self.assertLess(result["surface"]["chi2"] / result["surface"]["ndf"], 2.0)
            fitting.plot(os.path.join(d, "fit.png"), result, plot_data, self.settings)
            self.assertTrue(os.path.exists(os.path.join(d, "fit.png")))

    def test_error_of_data(self):
        """Fits to data that fluctuate by their covariance spread by error_data. The simulation is nearly exact here."""
        nodes, loss = np.array([1.8, 2.0, 2.2]), smooth_loss(self.data)
        R = np.exp(-loss * (nodes[:, None] / 2.0) ** 5.4)
        surface = fitting.Surface(self.data, nodes, R, R * np.exp(1e-4 * np.random.default_rng(1).normal(size=(50, *R.shape))))
        shifts = np.random.default_rng(2).multivariate_normal(np.zeros(12), fitting.data_covariance(self.data, 1.0), 200)
        fits = [fitting.fit({**self.data, "R": np.exp(-loss + 0.3 * shift)}, surface, 1.0) for shift in shifts]
        # A part of the fluctuations, to stay in the linear range
        self.assertLess(abs(np.std([r["g"] for r in fits]) / 0.3 / np.mean([r["error_data"] for r in fits]) - 1.0), 0.2)

    def test_different_hard_events_are_noticed(self):
        with tempfile.TemporaryDirectory() as d:
            toy_chunks(d, 2.0, self.data, (2.0,), n_chunks=2)
            path = fitting.chunk_path(d, "g2.000", 1)
            with np.load(path) as f:
                content = dict(f)
            content["weight"] = content["weight"][::-1]
            np.savez(path, **content)
            with self.assertRaises(RuntimeError):
                fitting.load_chunks(d, ["pp", "g2.000"], 2)


class TestWorkflow(unittest.TestCase):
    def test_couplings_follow_the_fit(self):
        limits, nodes = [1.0, 3.0], [1.8, 2.0, 2.2]
        self.assertEqual(workflow.next_couplings(nodes, 1.85, 0.05, limits), nodes)
        self.assertEqual(workflow.next_couplings(nodes, 2.24, 0.05, limits), nodes)  # Not significant
        self.assertEqual(workflow.next_couplings(nodes, 2.3, 0.05, limits), [2.0, 2.2, 2.4])
        self.assertEqual(workflow.next_couplings(nodes, 1.7, 0.05, limits), [1.6, 1.8, 2.0])
        self.assertIsNone(workflow.next_couplings([2.6, 2.8, 3.0], 3.1, 0.05, limits))

    def test_whole_loop(self):
        """With toy events at g = 2.2: moves the couplings, adds events until the error is small enough, and can be repeated."""
        data, calls = fitting.load_data(DATA, 19.2, 165.0), []

        def toy_generate(out, cases, n_chunks, settings, edges, medium, workers):
            calls.append((cases, n_chunks))
            if len(calls) == 2:
                raise KeyboardInterrupt
            toy_chunks(out.path, 2.2, data, [float(c[1:]) for c in cases[1:]], n_chunks, settings["generation"]["EVENTS_PER_CHUNK"], yield_pp=0.2)

        saved_config = os.environ.get("APE_CONFIG")
        try:
            with (tempfile.TemporaryDirectory() as d, mock.patch.object(workflow, "generate", toy_generate), mock.patch("plasma.plasma"),
                  mock.patch.object(workflow, "fingerprint", lambda *a: {"code": {}}), mock.patch.object(workflow.Output, "say")):
                args = argparse.Namespace(out=d, workers=1, status=False, fit_only=False, retry_failed=False, accept_code_change=False)
                with self.assertRaises(KeyboardInterrupt):
                    workflow.run(args)
                gc.collect()  # Releases the lock, as the end of the process does
                self.assertEqual(workflow.Output(d).read("state.json")["couplings"], [1.7, 2.0, 2.3])
                workflow.run(args)
                gc.collect()
                state, result = workflow.Output(d).read("state.json"), workflow.Output(d).read("result.json")
                self.assertTrue(state["finished"])
                self.assertEqual(state["couplings"], [1.7, 2.0, 2.3])
                self.assertLess(result["main"]["error_simulation"], 0.03)
                self.assertLess(abs(result["main"]["g"] - 2.2), 0.12)
                self.assertGreater(calls[-1][1], calls[0][1])  # More events than at first
                n = len(calls)
                workflow.run(args)
                self.assertEqual(len(calls), n + 1)
        finally:
            if saved_config is None:
                os.environ.pop("APE_CONFIG", None)

    def test_only_missing_chunks_are_made(self):
        with tempfile.TemporaryDirectory() as d:
            out = workflow.Output(d)
            for path in (out.chunk("pp", 0), out.failure("g2.000", 1), out.chunk("pp", 1) + ".123.tmp"):
                os.makedirs(os.path.dirname(path), exist_ok=True)
                open(path, "w").close()
            self.assertEqual(out.open_tasks(["pp", "g2.000"], 2), [("g2.000", 0), ("pp", 1)])

    def test_changes_are_noticed(self):
        with tempfile.TemporaryDirectory() as d:
            out = workflow.Output(d)
            old = {"settings": 1, "code": dict.fromkeys(workflow.PHYSICS_CODE, "a")}
            changed_code = {"settings": 1, "code": {**old["code"], "radiation.py": "b"}}
            workflow.check_fingerprint(out, old, False)
            workflow.check_fingerprint(out, old, False)
            with self.assertRaises(workflow.Stop):
                workflow.check_fingerprint(out, {**old, "settings": 2}, True)
            with self.assertRaises(workflow.Stop):
                workflow.check_fingerprint(out, changed_code, False)
            workflow.check_fingerprint(out, changed_code, True)

    def test_one_run_per_directory(self):
        with tempfile.TemporaryDirectory() as d:
            first, second = workflow.Output(d), workflow.Output(d)
            first.lock()
            with self.assertRaises(workflow.Stop):
                second.lock()
            first._lock.close()
            second._lock.close()


class TestMediumEvolution(unittest.TestCase):
    def test_only_soft_partons_is_the_vacuum_shower(self):
        """With all partons below pT_min, evolve_event_in_medium is evolve_event_in_vacuum."""
        def event():
            partons = [hard_particles.Particle(id=21, px=s * 80.0, py=0.0, pz=5.0, t=0.01, col=101 + i, acol=102 - i, tag=i, status=23)
                       for i, s in enumerate((1, -1))]
            e = hard_particles.EventRecord(particles=partons)
            e.spawn_child_particles()
            return e

        class Medium:
            tau0 = 0.37

        saved, config.jet.tauf.VACUUM = config.jet.tauf.VACUUM, True
        try:
            a, b = event(), event()
            parton_evolution.evolve_event_in_vacuum(a, Medium.tau0, np.random.default_rng(3))
            parton_evolution.evolve_event_in_medium(b, Medium(), np.random.default_rng(3), pT_min=1e9)
        finally:
            config.jet.tauf.VACUUM = saved
        self.assertGreater(len(a.particles), 4)
        self.assertEqual([(p.id, p.px, p.py, p.pz, p.t, p.status) for p in a.particles],
                         [(p.id, p.px, p.py, p.pz, p.t, p.status) for p in b.particles])


if __name__ == "__main__":
    unittest.main()
