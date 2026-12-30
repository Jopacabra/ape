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
import yaml

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [PROJECT, os.path.join(PROJECT, "coupling_fit")]
import fit as fitting  # noqa: E402
import generate  # noqa: E402
import jet_data  # noqa: E402
import pool  # noqa: E402
import run as workflow  # noqa: E402
import config  # noqa: E402
import event_pipeline  # noqa: E402
import hard_particles  # noqa: E402

NODES = [0.16, 0.22, 0.28, 0.34]  # ALPHA_MAX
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


def jet_loss(pT):
    """-ln R_AA of jets, within a few percent of the data of ATLAS, CMS and ALICE (R = 0.4) at 30-50%."""
    return 0.37 * (pT / 120.0) ** -0.5


def scaling(alpha, true):
    """-ln R_AA at alpha over that at the true ALPHA_MAX: a power that falls from 1.6 at 0.16 to 1.0 at 0.34, as the energy loss in a brick."""
    f = lambda a: 1.4 * np.log(a / 0.22) - 0.4 * np.log(a / 0.22) ** 2  # noqa: E731
    return np.exp(f(alpha) - f(true)) if alpha else 0.0


def toy_chunks(directory, true, data, couplings, n_chunks=40, size=50, seed=0, yield_pp=5.0, jets=True, jet_yield=0.02, loss=None):
    """Chunks with -ln R_AA = smooth_loss * scaling, and Poisson noise. Jets the same, with jet_loss, in all JET_RADII."""
    loss = smooth_loss(data) if loss is None else loss
    fine = generate.JET_PT_EDGES
    jet_mean = jet_yield * np.exp(-jet_loss(0.5 * (fine[1:] + fine[:-1])))  # per 1 GeV bin and event, pp
    for chunk in range(n_chunks):
        rng = np.random.default_rng([seed, chunk])
        event = np.arange(chunk * size, (chunk + 1) * size)
        weight = rng.uniform(0.5, 1.5, size)
        common = dict(event=event, weight=weight, pTHat=weight, n_ok=np.ones(size), edges=0, n_errors=0, last_error="")
        for case, alpha in [("pp", 0.0)] + [(fitting.case_name(alpha), alpha) for alpha in couplings]:
            path = fitting.chunk_path(directory, case, chunk)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            mean = yield_pp * np.exp(-loss * scaling(alpha, true))
            yields = rng.poisson(mean, (size, len(mean))) / 1.0  # Before the jets: the same hadrons as without them
            extra = {}
            if jets:
                mean_jets = jet_yield * np.exp(-jet_loss(0.5 * (fine[1:] + fine[:-1])) * scaling(alpha, true))
                extra = {generate.jet_key(kind, R): rng.poisson(mean_jets, (size, len(mean_jets))).astype(np.float32)
                         for kind, R in generate.jet_keys([0.4, 0.6, 0.75, 1.0])}
                extra["jet_edges"] = fine
            np.savez(path, yields=yields, **common, **extra)


class TestConfigurations(unittest.TestCase):
    def test_no_flow_differs_only_in_the_flow(self):
        """ape_config_no_flow.yml is ape_config.yml with jet.FLOW "none": a change of the model has to be made in both."""
        def read(name):
            with open(os.path.join(PROJECT, "coupling_fit", name)) as f:
                return yaml.safe_load(f)
        standard, no_flow = read("ape_config.yml"), read("ape_config_no_flow.yml")
        self.assertEqual(no_flow["jet"].pop("FLOW"), "none")
        self.assertNotIn("FLOW", standard["jet"])
        self.assertEqual(no_flow, standard)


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

    def toy_fits(self, true, nodes, n_chunks, yield_pp, n_seeds):
        """Fits of toy simulations to data that the toy model describes exactly at the value `true`."""
        data, results = {**self.data, "R": np.exp(-smooth_loss(self.data))}, []
        for seed in range(n_seeds):
            with tempfile.TemporaryDirectory() as d:
                toy_chunks(d, true, data, nodes, n_chunks=n_chunks, seed=seed, yield_pp=yield_pp)
                w, y, _ = fitting.load_chunks(d, ["pp"] + [fitting.case_name(n) for n in nodes], n_chunks)
            surface = fitting.Surface(data, nodes, *fitting.simulated_RAA(w, y, 60, np.random.default_rng(1)))
            results.append(fitting.fit(data, surface, 1.0))
        return np.array([r["alpha_max"] for r in results]), np.array([r["error_simulation"] for r in results])

    def test_no_bias_and_right_error_of_simulation(self):
        """Also if ALPHA_MAX is outside of the simulated couplings. The bootstrap error agrees with the spread of independent simulations."""
        for true, yield_pp in ((0.26, 2.0), (0.26, 20.0), (0.37, 2.0)):
            alpha, error = self.toy_fits(true, NODES, 20, yield_pp, 16)
            self.assertLess(abs(alpha.mean() - true), 3.5 * alpha.std(ddof=1) / 4 + 0.002, (true, yield_pp))
            self.assertLess(abs(np.log(alpha.std(ddof=1) / error.mean())), 0.6, (true, yield_pp))  # 3 sigma for 16 samples

    def test_fit_all_and_plot(self):
        with tempfile.TemporaryDirectory() as d:
            toy_chunks(d, 0.26, self.data, NODES, yield_pp=20.0)
            result, plot_data = fitting.fit_all(d, NODES, 40, self.settings, DATA)
            for r in (result["main"], result["cross_check"], *result["other_lengths"].values()):
                self.assertLess(abs(r["alpha_max"] - 0.26), 0.06)  # smooth_loss is only close to the data: 0.06 is 28% in -ln R_AA
                self.assertTrue(r["interpolated"])
                self.assertLess(r["error_simulation"], r["error_data"])
            self.assertLess(result["surface"]["chi2"] / result["surface"]["ndf"], 2.0)
            fitting.plot(os.path.join(d, "fit.png"), result, plot_data, self.settings)
            self.assertTrue(os.path.exists(os.path.join(d, "fit.png")))

    def test_error_of_data(self):
        """Fits to data that fluctuate by their covariance spread by error_data. The simulation is nearly exact here."""
        nodes, loss = np.array(NODES), smooth_loss(self.data)
        R = np.exp(-loss * np.array([[scaling(alpha, 0.25)] for alpha in nodes]))
        surface = fitting.Surface(self.data, nodes, R, R * np.exp(1e-4 * np.random.default_rng(1).normal(size=(50, *R.shape))))
        shifts = np.random.default_rng(2).multivariate_normal(np.zeros(12), fitting.data_covariance(self.data, 1.0), 200)
        fits = [fitting.fit({**self.data, "R": np.exp(-loss + 0.2 * shift)}, surface, 1.0) for shift in shifts]
        # A part of the fluctuations, to stay in the linear range
        self.assertLess(abs(np.std([r["alpha_max"] for r in fits]) / 0.2 / np.mean([r["error_data"] for r in fits]) - 1.0), 0.2)

    def test_different_hard_events_are_noticed(self):
        with tempfile.TemporaryDirectory() as d:
            toy_chunks(d, 0.28, self.data, (0.28,), n_chunks=2)
            path = fitting.chunk_path(d, "a0.280", 1)
            with np.load(path) as f:
                content = dict(f)
            content["weight"] = content["weight"][::-1]
            np.savez(path, **content)
            with self.assertRaises(RuntimeError):
                fitting.load_chunks(d, ["pp", "a0.280"], 2)


class FakeParticle:
    """What jet_counts reads of a Pythia particle."""
    def __init__(self, pT, eta, phi, charged=True, final=True):
        self._pT, self._eta, self.charged, self.final = pT, eta, charged, final
        self.p = (pT * np.cos(phi), pT * np.sin(phi), pT * np.sinh(eta), pT * np.cosh(eta))

    def isFinal(self): return self.final
    def isVisible(self): return True
    def isCharged(self): return self.charged
    def pT(self): return self._pT
    def eta(self): return self._eta
    def px(self): return self.p[0]
    def py(self): return self.p[1]
    def pz(self): return self.p[2]
    def e(self): return self.p[3]


class TestJets(unittest.TestCase):
    def setUp(self):
        self.settings = {"fit": {"SYS_CORRELATION_LENGTH": 1.0, "OTHER_CORRELATION_LENGTHS": [0], "BOOTSTRAP_REPLICAS": 100,
                                 "JETS": {"ATLAS_0.4": [79, 199], "CMS_0.4": [250, 400], "ALICE_0.6": [30, 120]}}}

    def test_data(self):
        """Every data set loads, its bins are made of the 1 GeV bins of the jets, and ATLAS is the T_AA-weighted mean."""
        for name in ("ATLAS_0.4", "CMS_0.4", "CMS_0.6", "CMS_1.0", "ALICE_0.4", "ALICE_0.6"):
            data, kind, R = jet_data.load(name, 0, 1e9)
            self.assertEqual(kind, "charged" if name.startswith("ALICE") else "full")
            fitting.rebin(np.zeros((1, len(generate.JET_PT_EDGES) - 1)), generate.JET_PT_EDGES, data["lo"], data["hi"])
            for key in ("stat", "sys", "taa", "lumi"):
                self.assertTrue(np.all((data[key] >= 0) & (data[key] < 0.5)), (name, key))
        atlas = jet_data.load("ATLAS_0.4", 0, 1e9)[0]
        self.assertEqual((atlas["lo"][0], atlas["hi"][-1]), (79, 199))
        self.assertAlmostEqual(atlas["R"][0], (4.94 * 0.606 + 2.63 * 0.702) / (4.94 + 2.63), places=3)  # Tables 22, 23 at 79 - 89 GeV
        self.assertEqual(len(jet_data.load("CMS_0.4", 250, 400)[0]["R"]), 2)
        with self.assertRaises(ValueError):
            jet_data.load("ATLAS_0.6", 0, 1e9)

    def test_rebin(self):
        fine = np.zeros((1, len(generate.JET_PT_EDGES) - 1))
        fine[0, [59, 68, 69, 178, 179]] = 1, 2, 4, 8, 16  # Bins starting at 79, 88, 89, 198, 199 GeV
        np.testing.assert_array_equal(fitting.rebin(fine, generate.JET_PT_EDGES, np.array([79., 89]), np.array([89., 199])), [[3, 12]])
        with self.assertRaises(ValueError):
            fitting.rebin(fine, generate.JET_PT_EDGES, np.array([79.5]), np.array([89.]))

    def test_jet_counts(self):
        """Two close particles make one jet; neutral ones and those at |eta| > 0.9 are not in charged jets."""
        event = [FakeParticle(50.0, 0.1, 0.0), FakeParticle(30.0, 0.15, 0.1, charged=False), FakeParticle(40.0, 0.0, 3.0),
                 FakeParticle(25.0, 1.5, -1.5), FakeParticle(99.0, 0.0, 1.5, final=False)]
        self.assertEqual(sorted(generate.jet_counts(event, [0.4, 0.6, 0.75, 1.0])),
                         sorted(["jets_full_0.4", "jets_full_0.6", "jets_full_0.75", "jets_full_1", "jets_charged_0.4", "jets_charged_0.6"]))
        counts = generate.jet_counts(event, [0.4])
        pT_of = lambda c: sorted(generate.JET_PT_EDGES[:-1][np.repeat(np.arange(len(c)), c.astype(int))])
        self.assertEqual(pT_of(counts["jets_full_0.4"]), [25.0, 40.0, 79.0])
        self.assertEqual(pT_of(counts["jets_charged_0.4"]), [40.0, 50.0])  # The jet at eta 1.5 is outside, the neutral one missing

    def test_few_bins(self):
        """With two bins the surface has four parameters, and ALPHA_MAX comes out right."""
        data = jet_data.load("CMS_0.4", 250, 400)[0]
        nodes, loss = np.array(NODES), jet_loss(np.sqrt(data["lo"] * data["hi"]))
        R = np.exp(-loss * np.array([[scaling(alpha, 0.26)] for alpha in nodes]))
        surface = fitting.Surface(data, nodes, R, R * np.exp(1e-3 * np.random.default_rng(1).normal(size=(50, *R.shape))))
        self.assertEqual(surface.ndf, 4)
        self.assertLess(abs(fitting.fit({**data, "R": np.exp(-loss)}, surface, 1.0)["alpha_max"] - 0.26), 0.003)

    def test_fit_jets_difference_and_plot(self):
        hadron_data = fitting.load_data(DATA, 19.2, 165.0)
        settings = {"fit": {**self.settings["fit"], "PT_RANGE": [19.2, 165.0], "PT_RANGE_CROSS_CHECK": [48.0, 165.0]}}
        with tempfile.TemporaryDirectory() as d:
            toy_chunks(d, 0.26, hadron_data, NODES, n_chunks=20, yield_pp=20.0)
            hadrons, _ = fitting.fit_all(d, NODES, 20, settings, DATA)
            jets, plots, info = fitting.fit_jets(d, NODES, 20, settings)
            self.assertEqual(info["events"], 1000)
            comparison = {name: fitting.difference(r["main"], hadrons["main"]) for name, r in jets.items()}
            for name, r in jets.items():
                self.assertLess(abs(r["main"]["alpha_max"] - 0.26), 0.08, name)  # jet_loss is only close to the data
                self.assertEqual(len(r["main"]["replicas"]), 100)
                self.assertGreater(comparison[name]["error_simulation"], 0)
            fitting.plot_jets(os.path.join(d, "fit_jets.png"), hadrons["main"], jets, plots, comparison)
            self.assertTrue(os.path.exists(os.path.join(d, "fit_jets.png")))

    def test_chunks_without_jets_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            toy_chunks(d, 0.28, fitting.load_data(DATA, 19.2, 165.0), (0.28,), n_chunks=1, jets=False)
            with self.assertRaises(RuntimeError):
                fitting.fit_jets(d, NODES, 1, self.settings)


def workflow_settings():
    import yaml
    with open(os.path.join(PROJECT, "coupling_fit", "settings.yml")) as f:
        return yaml.safe_load(f)


class TestWorkflow(unittest.TestCase):
    def test_couplings_follow_the_fit(self):
        limits, nodes = [0.1, 0.5], NODES
        self.assertEqual(workflow.next_couplings(nodes, [(0.17, 0.01)], limits), nodes)
        self.assertEqual(workflow.next_couplings(nodes, [(0.348, 0.01)], limits), nodes)  # Not significant
        self.assertEqual(workflow.next_couplings(nodes, [(0.36, 0.01)], limits), [0.22, 0.28, 0.34, 0.40])
        self.assertEqual(workflow.next_couplings(nodes, [(0.14, 0.01)], limits), [0.10, 0.16, 0.22, 0.28])
        self.assertIsNone(workflow.next_couplings([0.28, 0.34, 0.40, 0.46], [(0.49, 0.01)], limits))
        # Hadrons and jets: the couplings enclose both
        self.assertEqual(workflow.next_couplings(nodes, [(0.20, 0.01), (0.345, 0.01)], limits), nodes)
        self.assertEqual(workflow.next_couplings(nodes, [(0.18, 0.01), (0.38, 0.01)], limits), [0.16, 0.22, 0.28, 0.34, 0.40])
        self.assertEqual(workflow.next_couplings(nodes, [(0.40, 0.03), (0.36, 0.01)], limits), [0.22, 0.28, 0.34, 0.40])
        self.assertEqual(workflow.next_couplings(nodes, [(0.42, 0.01), (0.44, 0.01)], limits), [0.28, 0.34, 0.40, 0.46])

    def test_whole_loop(self):
        """With toy events that agree with the data at ALPHA_MAX = 0.38: moves the couplings, adds events until the error is small enough, and can be repeated."""
        data, calls = fitting.load_data(DATA, 19.2, 165.0), []

        def toy_generate(out, cases, n_chunks, settings, edges, medium, workers):
            calls.append((cases, n_chunks))
            if len(calls) == 2:
                raise KeyboardInterrupt
            toy_chunks(out.path, 0.38, data, [float(c[1:]) for c in cases[1:]], n_chunks, settings["generation"]["EVENTS_PER_CHUNK"],
                       yield_pp=4.0, jet_yield=0.1, loss=-np.log(data["R"]))

        real_load = workflow.yaml.safe_load

        def fewer_fits(f):
            """settings.yml with fewer replicas and jet data sets: each one costs a surface per replica in every fit."""
            content = real_load(f)
            if isinstance(content, dict) and "fit" in content:
                content["fit"].update(BOOTSTRAP_REPLICAS=100, OTHER_CORRELATION_LENGTHS=[0],
                                      JETS={key: content["fit"]["JETS"][key] for key in (content["fit"]["JETS_MAIN"], "CMS_0.4")})
                content["run"].update(COUPLINGS=NODES, TARGET_ERROR=0.0125, TARGET_ERROR_JETS=0.03, MAX_EVENTS=5000)  # Little disk space and time
            return content

        saved_config = os.environ.get("APE_CONFIG")
        try:
            with (tempfile.TemporaryDirectory() as d, mock.patch.object(workflow, "generate", toy_generate), mock.patch("plasma.plasma"),
                  mock.patch.object(workflow, "fingerprint", lambda *a: {"code": {}}), mock.patch.object(workflow.Output, "say"),
                  mock.patch.object(workflow.yaml, "safe_load", fewer_fits)):
                args = argparse.Namespace(out=d, workers=1, status=False, fit_only=False, retry_failed=False, accept_code_change=False,
                                          ape_config=os.path.join(PROJECT, "coupling_fit", "ape_config.yml"), max_events=None)
                with self.assertRaises(KeyboardInterrupt):
                    workflow.run(args)
                gc.collect()  # Releases the lock, as the end of the process does
                self.assertEqual(workflow.Output(d).read("state.json")["couplings"], [0.22, 0.28, 0.34, 0.40])
                workflow.run(args)
                gc.collect()
                state, result = workflow.Output(d).read("state.json"), workflow.Output(d).read("result.json")
                self.assertTrue(state["finished"])
                self.assertEqual(state["couplings"], [0.22, 0.28, 0.34, 0.40])
                self.assertLess(result["main"]["error_simulation"], 0.0125)
                self.assertLess(abs(result["main"]["alpha_max"] - 0.38), 0.05)
                main = result["jets"][workflow_settings()["fit"]["JETS_MAIN"]]["main"]
                self.assertLess(main["error_simulation"], 0.03)
                self.assertLess(abs(main["alpha_max"] - 0.38), 0.05)
                self.assertTrue(os.path.exists(os.path.join(d, "fit_jets.png")))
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
            for path in (out.chunk("pp", 0), out.failure("a0.280", 1), out.chunk("pp", 1) + ".123.tmp"):
                os.makedirs(os.path.dirname(path), exist_ok=True)
                open(path, "w").close()
            self.assertEqual(out.open_tasks(["pp", "a0.280"], 2), [("a0.280", 0), ("pp", 1)])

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
        """With all partons below pT_min, the evolution in the medium is the vacuum shower."""
        def event():
            partons = [hard_particles.Particle(id=21, px=s * 80.0, py=0.0, pz=5.0, t=0.01, col=101 + i, acol=102 - i, tag=i, status=23)
                       for i, s in enumerate((1, -1))]
            return hard_particles.EventRecord(particles=partons)

        class Medium:
            tau0 = 0.37

        saved, config.jet.tauf.VACUUM = config.jet.tauf.VACUUM, True
        try:
            a = event_pipeline.pp_reference(event(), Medium.tau0, np.random.default_rng(3))
            b = event()
            event_pipeline.evolve_in_medium(b, Medium(), np.random.default_rng(3), pT_min=1e9)
        finally:
            config.jet.tauf.VACUUM = saved
        self.assertGreater(len(a.particles), 4)
        self.assertEqual([(p.id, p.px, p.py, p.pz, p.t, p.status) for p in a.particles],
                         [(p.id, p.px, p.py, p.pz, p.t, p.status) for p in b.particles])


if __name__ == "__main__":
    unittest.main()
