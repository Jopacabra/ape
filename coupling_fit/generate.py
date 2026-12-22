"""
Data generation for the coupling fit: yields of high-pT charged hadrons for one chunk of hard events and one case.

A case is "pp" (the same hard events in vacuum) or a coupling, e.g. "g2.000". Everything random is seeded with (SEED, event
number), so every case sees the same hard events at the same production points, in any order and after any interruption. Couplings
can be added later without redoing anything.

The steps of an event are those of event_pipeline.py, which evolve_jet.py also uses. Import only after APE_CONFIG has been set
(run.py does).

Jets: anti-kT, E-scheme, at truth level (no soft background; the data are corrected for it), as in analysis/RAA_jet_stage1.py:
    full      all visible final particles, jets with |y| < FULL_JET_YMAX              (ATLAS, CMS)
    charged   charged particles with pT > 0.15 GeV and |eta| < 0.9, jets with |eta| < 0.9 - R, R <= 0.6    (ALICE)
They are counted in 1 GeV bins of JET_PT_EDGES, which contain the bin edges of all data, so the fit can choose its bins later.
"""
import logging
import os
import sys

import numpy as np

import config
import event_pipeline

MAX_SEED = 900_000_000  # of Pythia
JET_PT_EDGES = np.arange(20.0, 701.0)  # [GeV]
FULL_JET_YMAX = 2.0  # CMS has |eta| < 2, ATLAS |y| < 2.8. The hard scatterings here are central (|y| < ~0.2), so this hardly matters.
TRACK_PT_MIN, TRACK_ETA_MAX = 0.15, 0.9  # ALICE
CHARGED_R_MAX = 0.6  # Charged-particle jets only up to ALICE's largest R: their acceptance |eta| < 0.9 - R shrinks to nothing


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
    return event_pipeline.make_hard_event(medium, pythia_seed=1 + (seed + event) % (MAX_SEED - 1),
                                          restart_rng=rng_for(seed, event, 0))


def jet_key(kind, R):
    return f"jets_{kind}_{R:g}"


def jet_keys(radii):
    """(kind, R) of the jets made for JET_RADII: full jets for all R, charged-particle jets up to CHARGED_R_MAX."""
    return [(kind, R) for R in radii for kind in ("full", "charged") if kind == "full" or R <= CHARGED_R_MAX + 1e-9]


def _fastjet():
    """The fastjet module, imported only where jets are made. Its banner goes to /dev/null instead of every worker's output."""
    import fastjet
    if not getattr(fastjet, "_banner_done", False):
        sys.stdout.flush()
        saved, null = os.dup(1), os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(null, 1)
            # The banner comes with the first clustering. Python has no other way to switch it off.
            fastjet.ClusterSequence([fastjet.PseudoJet(1.0, 0.0, 0.0, 1.0)], fastjet.JetDefinition(fastjet.antikt_algorithm, 0.4))
            sys.stdout.flush()
        finally:
            os.dup2(saved, 1)
            os.close(saved)
            os.close(null)
        fastjet._banner_done = True
    return fastjet


def jet_counts(event, radii):
    """{jet_key: number of jets per bin of JET_PT_EDGES} of one hadronized event."""
    fastjet = _fastjet()
    full, charged = [], []
    for p in event:
        if p.isFinal() and p.isVisible():
            four = fastjet.PseudoJet(p.px(), p.py(), p.pz(), p.e())
            full.append(four)
            if p.isCharged() and p.pT() > TRACK_PT_MIN and abs(p.eta()) < TRACK_ETA_MAX:
                charged.append(four)
    counts = {}
    for kind, R in jet_keys(radii):
        particles, accept = ((full, lambda j: abs(j.rap()) < FULL_JET_YMAX) if kind == "full"
                             else (charged, lambda j: abs(j.eta()) < TRACK_ETA_MAX - R))
        sequence = fastjet.ClusterSequence(particles, fastjet.JetDefinition(fastjet.antikt_algorithm, R))  # Alive while its jets are used
        pT = [j.pt() for j in sequence.inclusive_jets(JET_PT_EDGES[0]) if accept(j)]
        counts[jet_key(kind, R)] = np.histogram(pT, JET_PT_EDGES)[0]
    return counts


def hadron_yields(record, n_hadronizations, edges, eta_max, seed, n_jet_hadronizations=0, radii=()):
    """
    Mean number of charged hadrons per pT bin over many hadronizations of the same partons, and how many succeeded. Also the mean
    number of jets per bin ({jet_key: array}) over the first n_jet_hadronizations of them that succeeded, and their number.
    """
    counts, n_ok = np.zeros(len(edges) - 1), 0
    jets, n_jet = {jet_key(kind, R): np.zeros(len(JET_PT_EDGES) - 1) for kind, R in jet_keys(radii)}, 0
    for event in event_pipeline.hadronize_repeated(record, n_hadronizations, seed=seed):
        n_ok += 1
        pT = [p.pT() for p in event if p.isFinal() and p.isCharged() and abs(p.eta()) < eta_max]
        counts += np.histogram(pT, edges)[0]
        if n_jet < n_jet_hadronizations and radii:
            n_jet += 1
            for key, c in jet_counts(event, radii).items():
                jets[key] += c
    nan = lambda n: np.full(n, np.nan)
    return ((counts / n_ok if n_ok else nan(len(counts))), n_ok,
            {key: (c / n_jet if n_jet else nan(len(c))) for key, c in jets.items()}, n_jet)


def run_event(event, case, gen, edges, medium):
    """
    Returns (weight, pTHat, hadron yields per bin, number of successful hadronizations, {jet_key: jet yields per bin}, number of
    hadronizations with jets). Jets only if gen has JET_RADII.
    """
    radii = gen.get("JET_RADII", ())
    if case == "pp":
        showers, n_had, n_jet, stream = gen["SHOWERS_PP"], gen["HADRONIZATIONS_PP"], gen.get("JET_HADRONIZATIONS_PP", 0), 2
    else:
        showers, n_had, n_jet = 1, gen["HADRONIZATIONS_AA"], gen.get("JET_HADRONIZATIONS_AA", 0)
        stream = int(round(1000 * float(case[1:])))
        config.constants.ALPHA_MAX = float(case[1:]) ** 2 / (4.0 * np.pi)  # Read at every use, see plasma_interaction.py
    seeds = rng_for(gen["SEED"], event, stream).integers(1, MAX_SEED, showers)

    results = []
    for i in range(showers):  # pp: several showers of the same hard event, because they are cheap and a large part of the fluctuations
        record, weight = hard_event(event, gen["SEED"], medium)
        rng = rng_for(gen["SEED"], event, 1 if i == 0 else 1_000_000 + i)
        if case == "pp":
            record = event_pipeline.pp_reference(record, medium.tau0, rng)
        else:
            pT_min = max(gen["PARTON_PT_MIN"], gen["PARTON_PT_MIN_OVER_PTHAT"] * record.meta["pTHat"])
            event_pipeline.evolve_in_medium(record, medium, rng, pT_min=pT_min)
        results.append(hadron_yields(record, n_had, edges, gen["ETA_MAX"], int(seeds[i]), n_jet, radii))
    mean = lambda arrays, n: np.mean(arrays, axis=0) if arrays else np.full(n, np.nan)
    hadrons = mean([r[0] for r in results if r[1]], len(edges) - 1)
    jets = {key: mean([r[2][key] for r in results if r[3]], len(JET_PT_EDGES) - 1) for key in results[0][2]}
    return (weight, record.meta["pTHat"], hadrons, sum(r[1] for r in results), jets, sum(r[3] for r in results))


def save_atomically(path, **arrays):
    """A file with the final name is always complete, also after a crash or power failure."""
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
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
    weight, pTHat, yields, n_ok = (np.array([row[k] for row in rows]) for k in range(4))
    jets = {key: np.array([row[4][key] for row in rows], dtype=np.float32) for key in rows[0][4]}
    extra = dict(jet_edges=JET_PT_EDGES, n_jet_ok=np.array([row[5] for row in rows]), **jets) if jets else {}
    save_atomically(path, event=events, weight=weight, pTHat=pTHat, yields=yields, n_ok=n_ok, edges=edges,
                    n_errors=counter.n, last_error=counter.last, **extra)
