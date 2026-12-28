"""
Tests for event_pipeline.py: the bookkeeping of the evolution in rounds, and the shared hadronization loop. No medium needed.

Run from the project root (needs user_config.yml and pythia8):
    python -m unittest tests.test_event_pipeline -v
"""
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
import event_pipeline  # noqa: E402
import hard_particles  # noqa: E402
import pythia  # noqa: E402


class Medium:
    tau0 = 0.37


def dijet(acol=None, **record):
    """A q qbar pair at 80 GeV, color connected unless acol says otherwise, behind Pythia's 'event as a whole' entry."""
    particles = [hard_particles.Particle(id=90, px=0.0, py=0.0, pz=0.0, t=0.01, col=0, acol=0, tag=0, status=-11),
                 hard_particles.Particle(id=2, px=80.0, py=0.0, pz=5.0, t=0.01, col=101, acol=0, tag=1, status=23),
                 hard_particles.Particle(id=-2, px=-80.0, py=0.0, pz=-5.0, t=0.01, col=0, acol=acol or 101, tag=2, status=23)]
    return hard_particles.EventRecord(particles=particles, **record)


def momenta(event):
    return [(event[i].id(), event[i].px(), event[i].py(), event[i].pz()) for i in range(event.size())]


class TestHardAxis(unittest.TestCase):
    def test_angle(self):
        """Any angle in radians, as a number or as an expression, which YAML reads as a string."""
        for value, expected in ((0, 0.0), (0.3, 0.3), (-7, -7.0), ("3.14/2", 3.14 / 2), ("pi/4", np.pi / 4), ("-3*pi/4", -3 * np.pi / 4),
                                (" 2*(pi - 1.5e-1) ", 2 * (np.pi - 0.15)), (None, None), ("None", None)):
            with self.subTest(value=value):
                self.assertEqual(config.angle(value), expected)
        for value in ("along", "", "1/0", "3.14/", "2**3", "abs(1)", "1e999", True, [1.0], float("nan")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                config.angle(value)

    def test_from_the_config_file(self):
        """mode.HARD_AXIS of a file as a user writes it. Without the line: None, a random azimuth."""
        with open(config.CONFIG_PATH) as f:
            lines = [line for line in f if not line.lstrip().startswith("HARD_AXIS")]
        first = next(i for i, line in enumerate(lines) if line.startswith("mode:")) + 1
        indent = lines[first][:len(lines[first]) - len(lines[first].lstrip())]
        for text, expected in (("HARD_AXIS: 3.14/2  # comment", 3.14 / 2), ("HARD_AXIS: -0.3", -0.3), ("HARD_AXIS: null", None), ("", None)):
            with self.subTest(text=text), tempfile.TemporaryDirectory() as directory:
                path = os.path.join(directory, "test.yml")
                with open(path, "w") as f:
                    f.writelines(lines[:first] + [indent + text + "\n"] + lines[first:])
                out = subprocess.run([sys.executable, "-c", "import config; print(repr(config.mode.HARD_AXIS))"], check=True, text=True,
                                     cwd=os.path.dirname(os.path.abspath(config.__file__)), env=dict(os.environ, APE_CONFIG=path),
                                     stdout=subprocess.PIPE).stdout
                self.assertEqual(out.split()[-1], repr(expected))

    def test_reaches_pythia(self):
        medium = mock.Mock(tau0=0.37)
        medium.temp.return_value = np.array([0.3])
        for phi_axis in (3.14 / 2, 0.3):
            record, _ = event_pipeline.make_hard_event(medium, pythia_seed=3, vary_point=False, phi_axis=phi_axis)
            hard = [p for p in record.particles if abs(p.status) == 23]
            self.assertEqual(len(hard), 2)
            for p in hard:
                self.assertAlmostEqual((p.px * np.sin(phi_axis) - p.py * np.cos(phi_axis)) / p.pT, 0.0, places=9)


class TestHadronization(unittest.TestCase):
    def test_repeated_is_hadronize_again(self):
        """hadronize_repeated gives the hadrons of successive calls of ape_to_pythia, the first one with the same seed."""
        record = dijet()
        repeated = [momenta(e) for e in event_pipeline.hadronize_repeated(record, 3, seed=17)]
        single = []
        for seed in (17, 0, 0):  # 0: go on with the random numbers of the last call
            event, success = pythia.ape_to_pythia(record, seed=seed)
            self.assertTrue(success)
            single.append(momenta(event))
        self.assertEqual(len(repeated), 3)
        self.assertGreater(len(repeated[0]), 10)
        self.assertNotEqual(repeated[0], repeated[1])
        self.assertEqual(repeated, single)

    def test_hadronize_n_is_hadronize_again(self):
        """hadronize_n gives the hadrons of successive calls of hadronize, from the same random numbers."""
        record = dijet()
        hadronizer = pythia._initialized_hadronizer(True)
        hadronizer.rndm.init(11)
        repeated = [momenta(e) for e in event_pipeline.hadronize_n(record, 3)]
        hadronizer.rndm.init(11)
        single = [momenta(event_pipeline.hadronize(record)[0]) for _ in range(3)]
        self.assertEqual(len(repeated), 3)
        self.assertNotEqual(repeated[0], repeated[1])
        self.assertEqual(repeated, single)

    def test_gives_up_on_records_that_never_succeed(self):
        attempts = []
        original = pythia.hadronizations

        def counted(*args, **kwargs):
            for result in original(*args, **kwargs):
                attempts.append(result[0])
                yield result

        with mock.patch.object(pythia, "hadronizations", counted):
            self.assertEqual(list(event_pipeline.hadronize_repeated(dijet(acol=102), 100, seed=5)), [])
        self.assertEqual(attempts, [False] * 3)
        event, success = pythia.ape_to_pythia(dijet(acol=102), seed=5, max_attempts=4)
        self.assertFalse(success)


class TestEvolution(unittest.TestCase):
    def setUp(self):
        self.saved = config.jet.tauf.VACUUM
        config.jet.tauf.VACUUM = True

    def tearDown(self):
        config.jet.tauf.VACUUM = self.saved

    def test_pp_reference_keeps_the_record(self):
        record = dijet(event_x0=1.5, event_y0=-2.0, event_tau0=0.01, meta={"pTHat": 80.0})
        vacuum = event_pipeline.pp_reference(record, Medium.tau0, np.random.default_rng(1))
        self.assertEqual(len(record.particles), 3)  # not modified
        self.assertGreater(len(vacuum.particles), 5)
        self.assertEqual((vacuum.event_x0, vacuum.event_y0, vacuum.event_tau0, vacuum.meta), (1.5, -2.0, 0.01, {"pTHat": 80.0}))

    def test_rounds_in_any_order(self):
        """Results of a round that come back in any order, as from a pool, keep tag == index and evolve every parton once."""
        rng = np.random.default_rng(2)
        evolved = []

        def backwards(partons):
            evolved.extend(p.tag for p in partons)
            results = [event_pipeline.evolve_parton(p.copy(), Medium(), rng, pT_min=1e9) for p in partons]  # copies, as from a pool
            return reversed(results)

        record = dijet()
        event_pipeline.evolve_in_medium(record, Medium(), rng, evolve_round=backwards)
        self.assertGreater(len(record.particles), 10)
        self.assertEqual([p.tag for p in record.particles], list(range(len(record.particles))))
        self.assertEqual(sorted(evolved), list(range(3, len(record.particles))))  # all live copies and emissions, once
        with self.assertRaises(ValueError):
            event_pipeline.evolve_in_medium(dijet(), Medium(), rng, pT_min=1.0, evolve_round=backwards)


    def test_rad_gens(self):
        """With RAD_GENS = 1 only the partons of the hard event radiate, in the medium and in the pp reference."""
        saved = config.jet.RAD_GENS
        self.addCleanup(setattr, config.jet, "RAD_GENS", saved)
        config.jet.RAD_GENS = 1
        rng = np.random.default_rng(5)
        record = dijet()
        vacuum = event_pipeline.pp_reference(record, Medium.tau0, rng)
        event_pipeline.evolve_in_medium(record, Medium(), rng, pT_min=1e9)
        for r in (record, vacuum):
            generations = [p.generation for p in r.particles if p.status > 0]
            self.assertEqual(max(generations), 1)
            self.assertGreater(generations.count(1), 2)

class TestThermalDirection(unittest.TestCase):
    """The controls for the flow of thermalized partons."""
    def setUp(self):
        self.record = dijet()
        for i in range(3, 403):  # Gluons on the color line between the quarks, every second one thermalized
            self.record.particles.append(hard_particles.Particle(
                id=21, px=0.3, py=0.4, pz=1.2, t=1.0, col=100 + i, acol=101 if i == 3 else 99 + i, tag=i, status=23))
        self.record.particles[2].acol = 100 + 402
        for p in self.record.particles[3::2]:
            p.thermalized, p.p_unthermalized = True, (-2.0, 1.0, 0.5)

    def check_the_rest(self, changed):
        """Same pT of every parton, the others and the original untouched."""
        self.assertEqual(len(changed.particles), len(self.record.particles))
        for new, old in zip(changed.particles, self.record.particles):
            self.assertAlmostEqual(new.pT, old.pT, places=12)
            self.assertEqual((new.col, new.acol, new.status), (old.col, old.acol, old.status))
            if old.thermalized:
                np.testing.assert_array_equal(old.p3, [0.3, 0.4, 1.2])
            else:
                np.testing.assert_array_equal(new.p3, old.p3)

    def test_uniform(self):
        changed = event_pipeline.thermal_direction(self.record, "uniform", np.random.default_rng(4))
        self.check_the_rest(changed)
        p = np.array([q.p3 for q in changed.particles if q.thermalized])
        np.testing.assert_array_equal(p[:, 2], 1.2)  # rapidity of the flow
        phi = np.arctan2(p[:, 1], p[:, 0])
        for n in (1, 2, 3):
            self.assertLess(abs(np.exp(1j * n * phi).mean()), 4 / np.sqrt(len(phi)))

    def test_keep(self):
        """The direction before, azimuth and rapidity, with the thermal pT."""
        changed = event_pipeline.thermal_direction(self.record, "keep")
        self.check_the_rest(changed)
        before = np.array([-2.0, 1.0, 0.5])
        for q in changed.particles:
            if q.thermalized:
                np.testing.assert_allclose(q.p3 / np.linalg.norm(q.p3), before / np.linalg.norm(before), rtol=1e-12)

    def test_unknown(self):
        with self.assertRaises(ValueError):
            event_pipeline.thermal_direction(self.record, "flow")

    def test_same_hadrons_without_thermalized_partons(self):
        """With one seed, the versions of an event differ only through the thermalized partons."""
        rng = np.random.default_rng(6)
        for record, same in ((dijet(), True), (self.record, False)):
            flow = event_pipeline.hadronize_n(record, 2, seed=23)
            self.assertEqual(len(flow), 2)
            for name in ("uniform", "keep"):
                control = event_pipeline.hadronize_n(event_pipeline.thermal_direction(record, name, rng), 2, seed=23)
                self.assertEqual([momenta(e) for e in control] == [momenta(e) for e in flow], same)


if __name__ == "__main__":
    unittest.main()
