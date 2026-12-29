"""
Tests for event_output.py (the HepMC files of evolve_jet.py) and combine_events.py, on a synthetic afterburner output and a
hadronized dijet. No medium needed.

Run from the project root (needs user_config.yml, pythia8 and pyhepmc):
    python -m unittest tests.test_event_output -v
"""
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pyhepmc

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import collision  # noqa: E402
import combine_events  # noqa: E402
import config  # noqa: E402
import event_output  # noqa: E402
import event_pipeline  # noqa: E402
import pythia  # noqa: E402
from tests.test_event_pipeline import dijet  # noqa: E402

META = {"medium_id": "testmedium", "b": 8.0, "npart": 101, "ncoll": 300.0, "e2": 0.3, "psi_e2": 0.1,
        "seed": 12345678901234, "dNch_deta": 400.0, "proj1": "Pb", "proj2": "Pb", "root_s_nn": config.constants.ROOT_S}
COUNTS = (40, 0, 25)  # particles per oversample: one empty in UrQMD's output is possible in principle
MASSES = {211: 0.13957, -211: 0.13957, 111: 0.13498, 2212: 0.93827, 321: 0.49368}
CHARGES = {211: 1, -211: -1, 111: 0, 2212: 1, 321: 1}


def write_urqmd(path, rng):
    """An afterburner output file with the oversamples of COUNTS. Returns the particles (ID, px, py, pz) of each one."""
    samples = []
    with open(path, "w") as f:
        for n, count in enumerate(COUNTS):
            print(f"# event {n:5d}  particles {count:7d}", file=f)
            rows = []
            for _ in range(count):
                pid = int(rng.choice(list(MASSES)))
                px, py, pz = rng.normal(0, 1, 3)
                m = MASSES[pid]
                pt, p = np.hypot(px, py), np.sqrt(px ** 2 + py ** 2 + pz ** 2)
                e = np.sqrt(p ** 2 + m ** 2)
                print(f"{pid:8d}{CHARGES[pid]:3d}", *(f"{x:24.16E}" for x in (
                    pt, e * pt / p, np.sqrt(m ** 2 + pt ** 2), np.arctan2(py, px), 0.5 * np.log((e + pz) / (e - pz)),
                    0.5 * np.log((p + pz) / (p - pz)))), file=f)
                rows.append((pid, px, py, pz))
            samples.append(rows)
    return samples


def read(path):
    with pyhepmc.open(path) as f:
        return list(f)


class SyntheticOutput(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.urqmd = os.path.join(self.dir.name, "particles_out.dat")
        self.samples = write_urqmd(self.urqmd, np.random.default_rng(3))

    def tearDown(self):
        self.dir.cleanup()


class TestSoftEvents(SyntheticOutput):
    def test_read_urqmd_output(self):
        parts = collision.read_urqmd_output(self.urqmd)
        # Empty oversamples are skipped by the reader, as in collision.generate_event
        self.assertEqual([np.count_nonzero(parts["sample"] == s) for s in (1, 2)], [40, 25])
        px, py, pz, e, m = event_output.urqmd_momenta(parts)
        expected = np.array([r for rows in self.samples for r in rows])
        np.testing.assert_array_equal(parts["ID"], expected[:, 0])
        np.testing.assert_allclose(np.stack([px, py, pz], axis=1), expected[:, 1:], atol=1e-12)
        np.testing.assert_allclose(m, [MASSES[int(i)] for i in expected[:, 0]], atol=1e-9)

    def test_soft_file(self):
        path = event_output.write_soft_file(self.dir.name, self.urqmd, META)
        self.assertEqual(os.path.basename(path), "testmedium" + event_output.extension())
        events = read(path)
        self.assertEqual(len(events), 2)
        for k, event in enumerate(events):
            p = event.numpy.particles
            # Exactly two beams for Rivet (HepMC3's beams(): the particles without a production vertex): lead nuclei
            self.assertEqual([b.pid for b in event.beams], [1000822080, 1000822080])
            self.assertAlmostEqual(event.beams[0].momentum.e, 208 * config.constants.ROOT_S / 2)
            self.assertEqual(np.count_nonzero(p.status == event_output.FIREBALL_STATUS), 1)
            self.assertEqual(np.count_nonzero(p.status == 1), (40, 25)[k])
            self.assertEqual(event.momentum_unit, pyhepmc.Units.GEV)
            self.assertEqual(combine_events.attribute(event, "sample", int), k + 1)
            self.assertEqual(combine_events.attribute(event, "n_samples", int), 2)
            self.assertEqual(combine_events.attribute(event, "medium_id"), "testmedium")
            self.assertEqual(combine_events.attribute(event, "medium_seed"), "12345678901234")  # too large for an int
            self.assertEqual(combine_events.attribute(event, "medium_proj1"), "Pb")
            self.assertAlmostEqual(event.heavy_ion.impact_parameter, 8.0)
            self.assertEqual((event.heavy_ion.Npart_proj, event.heavy_ion.Npart_targ, event.heavy_ion.Ncoll), (51, 50, 300))
            n_flow = combine_events.attribute(event, "sample_flow_N", int)
            q2 = complex(combine_events.attribute(event, "sample_Q2_re", float),
                         combine_events.attribute(event, "sample_Q2_im", float))
            self.assertAlmostEqual(combine_events.attribute(event, "sample_v2", float), abs(q2) / n_flow)

    def test_soft_file_written_once(self):
        event_output.write_soft_file(self.dir.name, self.urqmd, META)
        with mock.patch.object(event_output, "soft_events") as soft_events:
            event_output.write_soft_file(self.dir.name, self.urqmd, META)
        soft_events.assert_not_called()
        self.assertEqual([f for f in os.listdir(self.dir.name) if f.startswith(".")], [])  # no temporary file left

    def lock(self, age):
        lock = os.path.join(self.dir.name, ".testmedium.lock")
        with open(lock, "w") as f:
            f.write("othernode 123\n")
        os.utime(lock, (os.path.getmtime(lock) - age,) * 2)
        return lock

    def test_soft_file_locked_by_another_task(self):
        """A fresh lock: another task writes the file, this one skips the work."""
        lock = self.lock(age=60)
        with mock.patch.object(event_output, "soft_events") as soft_events:
            path = event_output.write_soft_file(self.dir.name, self.urqmd, META)
        soft_events.assert_not_called()
        self.assertFalse(os.path.exists(path))
        self.assertTrue(os.path.exists(lock))  # not ours to remove

    def test_soft_file_stale_lock_taken_over(self):
        lock = self.lock(age=event_output.SOFT_LOCK_STALE + 60)
        with self.assertLogs(level="WARNING"):
            path = event_output.write_soft_file(self.dir.name, self.urqmd, META)
        self.assertEqual(len(read(path)), 2)
        self.assertFalse(os.path.exists(lock))

    def test_soft_file_lock_released_on_failure(self):
        with mock.patch.object(event_output, "soft_events", side_effect=RuntimeError("bad output")):
            with self.assertRaises(RuntimeError):
                event_output.write_soft_file(self.dir.name, self.urqmd, META)
        self.assertEqual([f for f in os.listdir(self.dir.name) if f.startswith(".")], [])
        event_output.write_soft_file(self.dir.name, self.urqmd, META)  # a later task writes it
        self.assertTrue(os.path.exists(os.path.join(self.dir.name, "testmedium" + event_output.extension())))


class TestHardEvents(SyntheticOutput):
    @classmethod
    def setUpClass(cls):
        cls.record = dijet(event_x0=1.5, event_y0=-2.0, event_tau0=0.01,
                           meta={"pTHat": 80.0})
        pythia._initialized_hadronizer(True).rndm.init(11)
        cls.hadronizations = event_pipeline.hadronize_n(cls.record, 3)

    def test_weights_and_beams(self):
        for nuclear, beam in ((True, 1000822080), (False, 2212)):
            events = event_output.hard_events(self.hadronizations, self.record, 6.0, META, 1234567890, nuclear=nuclear)
            path = os.path.join(self.dir.name, "hard.dat")
            event_output.write_events(path, events)
            events = read(path)
            self.assertEqual(len(events), 3)
            self.assertAlmostEqual(sum(e.weight("pythia") for e in events), 6.0)  # the hard event counts once
            for i, event in enumerate(events):
                self.assertEqual([b.pid for b in event.beams], [beam, beam])
                self.assertEqual(event.momentum_unit, pyhepmc.Units.GEV)
                self.assertEqual(combine_events.attribute(event, "hadronization", int), i)
                self.assertEqual(combine_events.attribute(event, "hard_label"), "1234567890")
                self.assertNotIn("GenCrossSection", event.attributes)  # cross_section.py makes it
                self.assertEqual(event.heavy_ion is not None, nuclear)
                self.assertEqual("jet_flow" in event.attributes, nuclear)
                if nuclear:
                    self.assertEqual(combine_events.attribute(event, "jet_flow"), config.jet.FLOW)
                self.assertAlmostEqual(event.event_pos().x / event_output.MM_PER_FM, 1.5)  # 1.5 fm, in mm
                self.assertEqual(event.length_unit, pyhepmc.Units.MM)


class TestCombine(SyntheticOutput):
    def setUp(self):
        super().setUp()
        for sub in "smv":
            os.makedirs(os.path.join(self.dir.name, sub))
        event_output.write_soft_file(os.path.join(self.dir.name, "s"), self.urqmd, META)
        record = dijet(meta={"pTHat": 80.0})
        pythia._initialized_hadronizer(True).rndm.init(5)
        self.n_had = 3
        self.labels = (1000000007, 1000000008)
        for label in self.labels:
            events = event_output.hard_events(event_pipeline.hadronize_n(record, self.n_had), record, 2.0, META, label)
            event_output.write_events(os.path.join(self.dir.name, "m", f"{label}.dat"), events)
        self.hard_final = {}
        for label in self.labels:
            for event in read(os.path.join(self.dir.name, "m", f"{label}.dat")):
                key = (label, combine_events.attribute(event, "hadronization", int))
                self.hard_final[key] = np.count_nonzero(event.numpy.particles.status == 1)

    def check(self, pairing, n_expected):
        out = os.path.join(self.dir.name, f"aa_{pairing}.hepmc")
        n = combine_events.write_stream(combine_events.stream(self.dir.name, "aa", pairing), out, centrality=30.0)
        events = read(out)
        self.assertEqual(n, n_expected)
        self.assertEqual(len(events), n_expected)
        self.assertAlmostEqual(sum(e.weight("pythia") for e in events), 2.0 * len(self.labels))
        chosen = {}
        for event in events:
            p = event.numpy.particles
            label = combine_events.attribute(event, "hard_label", int)
            i = combine_events.attribute(event, "hadronization", int)
            j = combine_events.attribute(event, "soft_sample", int)
            chosen.setdefault(label, []).append(j)
            self.assertEqual([b.pid for b in event.beams], [1000822080, 1000822080])
            self.assertEqual(np.count_nonzero(p.status == 1), self.hard_final[label, i] + (40, 25)[j - 1])
            self.assertEqual(np.count_nonzero(p.status == event_output.FIREBALL_STATUS), 1)
            self.assertEqual(event.heavy_ion.centrality, 30.0)
        self.assertEqual(list(range(len(events))), [e.event_number for e in events])
        return chosen

    def test_all(self):
        chosen = self.check("all", len(self.labels) * self.n_had * 2)
        for samples in chosen.values():
            self.assertEqual(sorted(samples), [1, 1, 1, 2, 2, 2])

    def test_one(self):
        chosen = self.check("one", len(self.labels) * self.n_had)
        for label, samples in chosen.items():
            self.assertEqual(sorted(samples), sorted((label + i) % 2 + 1 for i in range(self.n_had)))
        self.assertNotEqual(*chosen.values())  # different hard events start from different samples

    def test_truth_and_soft_streams(self):
        truth = os.path.join(self.dir.name, "truth.hepmc")
        self.assertEqual(combine_events.write_stream(combine_events.stream(self.dir.name, "truth"), truth),
                         len(self.labels) * self.n_had)
        self.assertEqual(np.count_nonzero(read(truth)[0].numpy.particles.status == event_output.FIREBALL_STATUS), 0)
        # With the cross section of the run. One that the events have already is replaced, or dropped
        sigma = os.path.join(self.dir.name, "sigma.hepmc")
        combine_events.write_stream(combine_events.stream(self.dir.name, "truth"), sigma, sigma={"sigma_mb": 2e-3, "error_mb": 1e-5})
        self.assertAlmostEqual(read(sigma)[-1].cross_section.xsec(), 2e-3 * 1e9)  # mb -> pb
        combine_events.write_stream(combine_events.read_events(sigma), truth)
        self.assertNotIn("GenCrossSection", read(truth)[0].attributes)
        soft = os.path.join(self.dir.name, "soft.hepmc")
        self.assertEqual(combine_events.write_stream(combine_events.stream(self.dir.name, "soft"), soft), 2)


if __name__ == "__main__":
    unittest.main()
