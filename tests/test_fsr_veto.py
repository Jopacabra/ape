"""
Tests for the formation-time veto on Pythia's final-state radiation (jet.pythia.FSR_TAUF_VETO).

An emission a -> b c forms at x_birth^mu + 2 c1 hbar c p_a^mu / Q^2 and is vetoed if that point lies at proper time
sqrt(t^2 - z^2) > tau0. The emitted parton is born there; the continuing (harder) parton keeps its birth point.

Run from the project root (needs user_config.yml and pythia8):
    python -m unittest tests.test_fsr_veto -v
"""
import inspect
import math
import os
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
import event_pipeline  # noqa: E402
import hard_particles  # noqa: E402
import plasma_interaction  # noqa: E402
import pythia  # noqa: E402
import vacuum_shower  # noqa: E402

HBARC = 0.1973269804
ORIGIN = (0.0, 0.0, 0.0, 0.0)


def massless(px, py, pz):
    return math.sqrt(px * px + py * py + pz * pz), px, py, pz


def boost_z(v, y):
    t, x, yy, z = v
    return t * math.cosh(y) + z * math.sinh(y), x, yy, z * math.cosh(y) + t * math.sinh(y)


class FakeParticle:
    def __init__(self, id, status, p=(0.0, 0.0, 0.0, 0.0), m1=0, m2=0, scale=1.0):
        self._id, self._status, self._p, self._m1, self._m2, self._scale = id, status, p, m1, m2, scale

    def id(self): return self._id
    def status(self): return self._status
    def mother1(self): return self._m1
    def mother2(self): return self._m2
    def scale(self): return self._scale
    def e(self): return self._p[0]
    def px(self): return self._p[1]
    def py(self): return self._p[2]
    def pz(self): return self._p[3]


class TestFormationPoint(unittest.TestCase):
    def test_matches_shell_tauf_for_collinear_pair(self):
        """2 E / Q^2 equals the shells' 2 omega (1 - x) / k_perp^2 for a collinear massless pair."""
        E, k = 100.0, 0.1  # k << omega: the two forms differ by ~theta^2 / 4 at wide angle
        for x in (0.02, 0.1, 0.3, 0.5):
            omega = x * E
            p_c = massless(math.sqrt(omega ** 2 - k ** 2), k, 0.0)
            p_b = massless(math.sqrt((E - omega) ** 2 - k ** 2), -k, 0.0)
            t = pythia.formation_point(ORIGIN, p_b, p_c)[0]
            self.assertAlmostEqual(t / (2.0 * omega * (1.0 - x) / k ** 2 * HBARC), 1.0, delta=0.005)

    def test_point_moves_along_parent(self):
        birth = (1.0, 2.0, 3.0, 0.5)
        p_b, p_c = massless(20.0, 1.0, 5.0), massless(4.0, -2.0, 1.0)
        P = np.add(p_b, p_c)
        d1 = np.subtract(pythia.formation_point(birth, p_b, p_c, 1.0), birth)
        d2 = np.subtract(pythia.formation_point(birth, p_b, p_c, 2.0), birth)
        np.testing.assert_allclose(d2, 2.0 * d1, rtol=1e-10)
        np.testing.assert_allclose(d1 / d1[0], P / P[0], rtol=1e-10)

    def test_cut_is_boost_invariant(self):
        birth = (0.1, 0.0, 0.0, 0.03)
        p_b, p_c = massless(20.0, 1.0, 5.0), massless(4.0, -2.0, 1.0)
        tau = pythia.proper_time(pythia.formation_point(birth, p_b, p_c))
        for y in (-3.0, 0.7, 2.5):
            boosted = pythia.formation_point(boost_z(birth, y), boost_z(p_b, y), boost_z(p_c, y))
            self.assertAlmostEqual(pythia.proper_time(boosted), tau, places=8)


class TestLineage(unittest.TestCase):
    """Drive the hook with hand-built event records."""

    def setUp(self):
        # Two successive branchings with a recoil copy of the emitted gluon in between
        self.p_hard, self.p_soft = massless(90.0, -3.0, 0.0), massless(10.0, 3.0, 0.0)

    def hook(self, **kw):
        kw.setdefault("tau0", 1e9)
        kw.setdefault("c1", 1.0)  # that of formation_point: these tests are about lineages, not about c_1
        return pythia.ApeUserHooks(fsr_mode="veto", **kw)

    def branch(self, id_mother, id_b, p_b, id_c, p_c):
        event = [FakeParticle(90, -11), FakeParticle(id_mother, -23)]
        event += [FakeParticle(id_b, 51, p_b, 1, 0), FakeParticle(id_c, 51, p_c, 1, 0), FakeParticle(21, 52, m1=1, m2=1)]
        return event

    def test_one_c1(self):
        """The veto, the positions of Pythia's emissions and the shells take the same c_1."""
        c1 = config.jet.tauf.C1
        self.assertEqual(pythia.ApeUserHooks(fsr_mode="veto", tau0=0.37).c1, c1)
        self.assertEqual(inspect.signature(pythia.make_hard_hooks).parameters["fsr_tauf_c1"].default, c1)
        parton = hard_particles.Particle(id=21, px=50.0, py=0.0, pz=0.0, t=0.01, col=101, acol=102, tag=0, status=23)
        self.assertEqual(plasma_interaction.radiation_shells(parton, vacuum=True, tau0=0.37).c1, c1)

    def test_continuing_parton_keeps_birth_time(self):
        point = pythia.formation_point(ORIGIN, self.p_hard, self.p_soft)
        # (mother, b, p_b, c, p_c, index of the continuing daughter or None)
        cases = [
            (21, 21, self.p_hard, 21, self.p_soft, 2),
            (21, 21, self.p_soft, 21, self.p_hard, 3),
            (1, 1, self.p_hard, 21, self.p_soft, 2),
            (1, 1, self.p_soft, 21, self.p_hard, 2),  # The quark continues even if it is the softer one
            (21, 2, self.p_hard, -2, self.p_soft, None),
        ]
        for m, b, p_b, c, p_c, continuing in cases:
            h = self.hook()
            event = self.branch(m, b, p_b, c, p_c)
            self.assertFalse(h.doVetoFSREmission(2, event, 0))
            for i in (2, 3):
                expected = ORIGIN if i == continuing else point
                np.testing.assert_allclose(h.birth_point(event, i), expected, err_msg=f"{m}->{b} {c}, entry {i}")

    def test_times_add_along_lineage_through_recoil_copies(self):
        h = self.hook()
        event = self.branch(21, 21, self.p_hard, 21, self.p_soft)
        h.doVetoFSREmission(2, event, 0)
        first = h.birth_point(event, 3)
        event.append(FakeParticle(21, 52, self.p_soft, 3, 3))  # entry 5: recoil copy of the emitted gluon
        p_b, p_c = massless(8.0, 2.0, 0.3), massless(2.0, 1.0, -0.3)
        event += [FakeParticle(21, 51, p_b, 5, 0), FakeParticle(21, 51, p_c, 5, 0)]
        h.doVetoFSREmission(6, event, 0)
        np.testing.assert_allclose(h.birth_point(event, 6), first)
        np.testing.assert_allclose(h.birth_point(event, 7), pythia.formation_point(first, p_b, p_c))

    def test_veto_threshold_and_flavours(self):
        tau = pythia.proper_time(pythia.formation_point(ORIGIN, self.p_hard, self.p_soft))
        for ids in ((21, 21, 21), (21, 1, -1), (1, 1, 21)):
            event = self.branch(ids[0], ids[1], self.p_hard, ids[2], self.p_soft)
            for iSys in (0, 3):  # Hard system and MPI are treated alike
                self.assertTrue(self.hook(tau0=0.99 * tau).doVetoFSREmission(2, event, iSys))
                self.assertFalse(self.hook(tau0=1.01 * tau).doVetoFSREmission(2, event, iSys))

    def test_hadron_decay_showers_are_left_alone(self):
        h = self.hook(tau0=0.0)
        event = [FakeParticle(90, -11), FakeParticle(21, -91)]
        event += [FakeParticle(21, 51, self.p_hard, 1, 0), FakeParticle(21, 51, self.p_soft, 1, 0)]
        self.assertFalse(h.doVetoFSREmission(2, event, 0))

    def test_tau0_is_required(self):
        with self.assertRaises(ValueError):
            pythia.ApeUserHooks(fsr_mode="veto")


class TestSpecies(unittest.TestCase):
    """What pythia.scattering accepts: light quarks, gluons, photons, and diquarks as beam remnants only."""

    def test_entries(self):
        beams = [FakeParticle(90, -11), FakeParticle(2212, -12), FakeParticle(2212, -12)]
        light = [FakeParticle(21, -21), FakeParticle(-3, -21), FakeParticle(21, 23), FakeParticle(-3, 23)]
        self.assertIsNone(pythia.disallowed(beams + light))
        for pid in (2101, -2101, 3303):
            self.assertIsNone(pythia.disallowed(beams + light + [FakeParticle(pid, 63)]))
            self.assertEqual(pythia.disallowed(beams + light + [FakeParticle(pid, 33)]), pid)
        for pid in (4, -5, 11, 443, 4101, 9940003):
            self.assertEqual(pythia.disallowed(beams + light + [FakeParticle(pid, 63)]), pid)
        # c cbar -> g g: only the incoming partons are heavy
        self.assertEqual(pythia.disallowed(beams + [FakeParticle(4, -21), FakeParticle(-4, -21), FakeParticle(21, 23), FakeParticle(21, 23)]), 4)

    def test_same_flavours_as_the_shells(self):
        """The veto takes g -> q qbar from Pythia, and the shells refill it: both need the same flavours."""
        self.assertEqual(vacuum_shower.FLAVOURS, tuple(range(1, len(vacuum_shower.FLAVOURS) + 1)))
        for f in vacuum_shower.FLAVOURS:
            self.assertTrue(hard_particles.allowed_in_event(f, 23) and hard_particles.allowed_in_event(-f, 23))
        py = pythia.make_hard_pythia(pythia.ApeUserHooks(), do_shower=True)
        self.assertEqual(py.settings.mode("TimeShower:nGluonToQuark"), len(vacuum_shower.FLAVOURS))


class TestInPythia(unittest.TestCase):
    KW = dict(pThatmin=50.0, pThatmax=200.0, type="dijet", do_shower=True, y_min=0.0, y_max=1.0, boost_min=0.0,
              boost_max=1.0, t=0.0, x=1.0, y=-2.0, z=0.0)

    @staticmethod
    def rows(event):
        return [(p.id, p.status, p.px, p.py, p.pz, p.col, p.acol, p.mother1, p.mother2) for p in event.particles]

    def test_remnants_and_no_heavy_quarks(self):
        """Diquarks from the protons are kept as spectators, with ISR and MPI on or off, and nothing heavier than s appears."""
        for switches in (dict(isr=False, mpi=False), dict(isr=True, mpi=True)):
            diquarks = 0
            for seed in range(1, 31):
                ev, _ = pythia.scattering(seed=seed, fsr_tauf_veto=True, tau0=0.37, **dict(self.KW, **switches))
                for p in ev.particles:
                    self.assertIn(abs(p.id), (1, 2, 3, 21, 22, 90, 2212) if abs(p.status) != 63 else
                                  (1, 2, 3, 21, 1103, 2101, 2103, 2203, 3101, 3103, 3201, 3203, 3303))
                    if abs(p.id) > 1000 and abs(p.id) != 2212:
                        diquarks += 1
                        self.assertFalse(event_pipeline.should_evolve(p))
            self.assertGreater(diquarks, 0)

    def test_infinite_tau0_reproduces_unvetoed_shower(self):
        for seed in (1, 2, 3):
            ref, _ = pythia.scattering(seed=seed, fsr_tauf_veto=False, **self.KW)
            ev, _ = pythia.scattering(seed=seed, fsr_tauf_veto=True, tau0=1e30, **self.KW)
            self.assertEqual(self.rows(ref), self.rows(ev))
            self.assertFalse(any(k.startswith("late") for k in ev.meta["fsr_tauf_counts"]))

    def test_zero_tau0_keeps_no_fsr(self):
        ev, _ = pythia.scattering(seed=4, fsr_tauf_veto=True, tau0=0.0, **self.KW)
        self.assertFalse(any(abs(p.status) == 51 for p in ev.particles))
        self.assertTrue(any(k.startswith("late") for k in ev.meta["fsr_tauf_counts"]))

    def test_partons_start_at_their_birth_points(self):
        tau0 = 0.37
        n_moved = 0
        for seed in (5, 6, 7):
            ev, _ = pythia.scattering(seed=seed, fsr_tauf_veto=True, tau0=tau0, **self.KW)
            for p in ev.particles:
                self.assertGreaterEqual(p.t, 0.0)
                self.assertLessEqual(p.tau, tau0 * (1.0 + 1e-9))
                self.assertEqual((p.t, p.x, p.y, p.z), (p.t_0, p.x_0, p.y_0, p.z_0))
                if p.t > 0.0:
                    n_moved += 1
                else:
                    self.assertEqual((p.x, p.y, p.z), (1.0, -2.0, 0.0))
        self.assertGreater(n_moved, 0)

    def test_isr_and_mpi_switches(self):
        """
        Each removes its own partons only. The hard process of a seed stays the same, except without ISR but with MPI, where
        Pythia gives up on 1 - 2% of the events and the next one is taken.
        """
        def kinds(**switches):
            events = [pythia.scattering(seed=seed, fsr_tauf_veto=True, tau0=0.37, **dict(self.KW, **switches))[0] for seed in (1, 2, 3)]
            status = {abs(p.status) for ev in events for p in ev.particles}
            hard = [[(p.id, p.px, p.py, p.pz) for p in ev.particles if abs(p.status) == 23] for ev in events]
            return bool(status & set(range(41, 50))), bool(status & set(range(31, 40))), hard
        isr, mpi, hard = kinds(isr=True, mpi=True)
        self.assertTrue(isr and mpi)
        self.assertEqual(kinds(isr=False, mpi=True)[:2], (False, True))
        self.assertEqual(kinds(isr=True, mpi=False), (True, False, hard))
        self.assertEqual(kinds(isr=False, mpi=False), (False, False, hard))
        self.assertEqual(kinds(do_shower=False), (False, False, hard))

    def test_fixed_axis(self):
        """
        phi_axis turns the event of the same seed as a whole about the beam, birth points included, by at most pi / 2: the
        hard partons are on the axis, and either of them is at either end.
        """
        ends = set()
        for do_shower in (True, False):
            kw = dict(self.KW, do_shower=do_shower, fsr_tauf_veto=True, tau0=0.37)
            for phi_axis in (0.0, 3.14 / 2, -2.5, 7.0):  # any angle, also beyond pi
                for seed in range(1, 9):
                    ref, ref_weight = pythia.scattering(seed=seed, **kw)
                    ev, weight = pythia.scattering(seed=seed, phi_axis=phi_axis, **kw)
                    hard, ref_hard = ([p for p in e.particles if abs(p.status) == 23] for e in (ev, ref))
                    self.assertEqual(len(hard), 2)
                    for p in hard:
                        self.assertAlmostEqual((p.px * np.sin(phi_axis) - p.py * np.cos(phi_axis)) / p.pT, 0.0, places=9)
                    ends.add((phi_axis, hard[0].px * np.cos(phi_axis) + hard[0].py * np.sin(phi_axis) > 0.0))
                    turn = complex(hard[0].px, hard[0].py) / complex(ref_hard[0].px, ref_hard[0].py)
                    self.assertGreaterEqual(turn.real, -1e-9)  # at most pi / 2
                    self.assertEqual(weight, ref_weight)
                    self.assertEqual(len(ev.particles), len(ref.particles))
                    for p, q in zip(ev.particles, ref.particles):
                        self.assertEqual((p.id, p.status, p.col, p.acol, p.mother1, p.t, p.z, p.kt_max),
                                         (q.id, q.status, q.col, q.acol, q.mother1, q.t, q.z, q.kt_max))
                        for a, b in ((complex(p.px, p.py), complex(q.px, q.py)),
                                     (complex(p.x - 1.0, p.y + 2.0), complex(q.x - 1.0, q.y + 2.0)),
                                     (complex(*p.source_frame[:2]), complex(*q.source_frame[:2]))):
                            self.assertAlmostEqual(abs(a - turn * b), 0.0, places=7)
                        self.assertAlmostEqual(p.pz, q.pz, places=9)
                        self.assertAlmostEqual(p.xi_max, q.xi_max, places=7)
        self.assertEqual(len(ends), 8)

    def test_reused_pythia_gives_the_same_events(self):
        """Pythia is initialized once. An event depends on its seed, not on the events before it."""
        seeds, kw = (8, 9, 10, 8), dict(self.KW, fsr_tauf_veto=True, tau0=0.37)
        reused = [pythia.scattering(seed=seed, **kw) for seed in seeds]
        hadrons = [pythia.ape_to_pythia(ev, seed=11) for ev, _ in reused]  # returned events are not overwritten
        for seed, (ev, weight), (had, ok) in zip(seeds, reused, hadrons):
            with mock.patch.object(pythia, "_initialized_hard_pythia", pythia._initialized_hard_pythia.__wrapped__), \
                    mock.patch.object(pythia, "_initialized_hadronizer", pythia._initialized_hadronizer.__wrapped__):
                ref, ref_weight = pythia.scattering(seed=seed, **kw)
                ref_had, ref_ok = pythia.ape_to_pythia(ref, seed=11)
            self.assertEqual((self.rows(ev), weight, ok), (self.rows(ref), ref_weight, ref_ok))
            self.assertEqual(*([(h[i].id(), h[i].px(), h[i].pz()) for i in range(h.size())] for h in (had, ref_had)))


if __name__ == "__main__":
    unittest.main()
