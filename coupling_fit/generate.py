"""
Data generation for the coupling fit: yields of high-pT charged hadrons for one chunk of hard events and one case.

A case is "pp" (the same hard events in vacuum) or a coupling, e.g. "g2.000". Everything random is seeded with (SEED, event
number), so every case sees the same hard events at the same production points, in any order and after any interruption. Couplings
can be added later without redoing anything.

Import only after APE_CONFIG has been set (run.py does).
"""
import logging
import os

import numpy as np

import collision
import config
import parton_evolution
import pythia
import utilities

MAX_SEED = 900_000_000  # of Pythia


class ErrorCounter(logging.Handler):
    """Counts logged errors. Errors in evolve_particle are logged, not raised: without this, they would go unnoticed."""
    def __init__(self):
        super().__init__(level=logging.ERROR)
        self.n, self.last = 0, ""

    def emit(self, record):
        self.n += 1
        self.last = record.getMessage()[:200]


def rng_for(seed, event, stream):
    return np.random.default_rng(np.random.SeedSequence([seed, event, stream]))


def hard_event(event, seed, medium):
    """Hard scattering number `event` with its shower up to tau_0, at a production point sampled in the medium."""
    # The sampling of the production point and of some colors uses the module's generator. Restart it for every event.
    utilities.rng.bit_generator.state = rng_for(seed, event, 0).bit_generator.state
    x, y = collision.generate_jet_seed_point(medium)[:2]
    record, weight = pythia.scattering(t=config.jet.TAU_PROD, x=x, y=y, z=0.0, seed=1 + (seed + event) % (MAX_SEED - 1),
                                       tau0=medium.tau0)
    if config.jet.hadronization.STRING and not config.jet.hadronization.COLOR_FLOW:
        record.proximity_color()
    record.spawn_child_particles()
    return record, weight


def hadron_yields(record, n_hadronizations, edges, eta_max, seed):
    """
    Mean number of charged hadrons per pT bin over many hadronizations of the same partons, and how many succeeded.

    Same as calling pythia.ape_to_pythia many times, but the event record is built only once, which takes longer than to hadronize it.
    Some events never succeed, because of their color connections: give up on them early.
    """
    partons = pythia.ape_to_pythia(record, seed=seed, hadronize=False)  # a copy. Also sets the seed of the hadronizer
    hadronizer = pythia._initialized_hadronizer(True)
    counts, n_ok = np.zeros(len(edges) - 1), 0
    for i in range(n_hadronizations):
        hadronizer.event = partons
        if hadronizer.next():
            n_ok += 1
            pT = [p.pT() for p in hadronizer.event if p.isFinal() and p.isCharged() and abs(p.eta()) < eta_max]
            counts += np.histogram(pT, edges)[0]
        elif n_ok == 0 and i >= 2:
            break
    return (counts / n_ok if n_ok else np.full(len(counts), np.nan)), n_ok


def run_event(event, case, gen, edges, medium):
    """Returns (weight, pTHat, yields per bin, number of successful hadronizations)."""
    if case == "pp":
        showers, n_had, stream = gen["SHOWERS_PP"], gen["HADRONIZATIONS_PP"], 2
    else:
        showers, n_had, stream = 1, gen["HADRONIZATIONS_AA"], int(round(1000 * float(case[1:])))
        config.constants.G = float(case[1:])  # Read at every use, see plasma_interaction.py
    seeds = rng_for(gen["SEED"], event, stream).integers(1, MAX_SEED, showers)

    results = []
    for i in range(showers):  # pp: several showers of the same hard event, because they are cheap and a large part of the fluctuations
        record, weight = hard_event(event, gen["SEED"], medium)
        rng = rng_for(gen["SEED"], event, 1 if i == 0 else 1_000_000 + i)
        if case == "pp":
            parton_evolution.evolve_event_in_vacuum(record, medium.tau0, rng)
        else:
            pT_min = max(gen["PARTON_PT_MIN"], gen["PARTON_PT_MIN_OVER_PTHAT"] * record.meta["pTHat"])
            parton_evolution.evolve_event_in_medium(record, medium, rng, pT_min=pT_min)
        results.append(hadron_yields(record, n_had, edges, gen["ETA_MAX"], int(seeds[i])))
    good = [yields for yields, n_ok in results if n_ok]
    return (weight, record.meta["pTHat"], np.mean(good, axis=0) if good else np.full(len(edges) - 1, np.nan),
            sum(n_ok for _, n_ok in results))


def save_atomically(path, **arrays):
    """A file with the final name is always complete, also after a crash or power failure."""
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def run_chunk(path, case, chunk, gen, edges, medium):
    """Generate events [chunk, chunk + 1) * EVENTS_PER_CHUNK of one case, and save them to `path`."""
    counter = ErrorCounter()
    root = logging.getLogger()
    root.handlers = [counter]
    root.setLevel(logging.ERROR)

    first = chunk * gen["EVENTS_PER_CHUNK"]
    events = np.arange(first, first + gen["EVENTS_PER_CHUNK"])
    rows = [run_event(int(i), case, gen, edges, medium) for i in events]
    weight, pTHat, yields, n_ok = (np.array(column) for column in zip(*rows))
    save_atomically(path, event=events, weight=weight, pTHat=pTHat, yields=yields, n_ok=n_ok, edges=edges,
                    n_errors=counter.n, last_error=counter.last)
