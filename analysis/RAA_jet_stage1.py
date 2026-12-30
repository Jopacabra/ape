# usage: python RAA_jet_stage1.py [nproc]
"""
Stage 1 of the inclusive jet R_AA: the jets of the pp references (v/) and of the hard events after the medium (m/), from
the HepMC output of evolve_jet.py (event_output.py).

Truth level: the hard events alone, without the soft particles of the medium. The data are corrected for the background
and unfolded to particle level, so this is what they compare with; there is no embedded mode.

Jets are anti-kT with E-scheme recombination, as in the measurements (the other jet analyses here use the WTA axis):
    full      all final particles but neutrinos                              (ATLAS, CMS)
    charged   charged particles, pT > track_ptmin, |eta| < track_etamax      (ALICE)

Output in out_dir/<tag>/, per case (v, m):
    events_<case>.npy               one row per hard event, also those without jets: they normalize the yields.
                                    label, w (sum of the weights of its hadronizations = hard_weight), ncoll
    jets_<case>_<kind>_<R>.npy      one row per jet above loose_jet_minpt, no rapidity cut: pt, eta, y,
                                    w (weight of its hadronization), event (row in events_<case>.npy)
    stats_<case>.json
"""
import os, sys, json, contextlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pyhepmc
import fastjet
sys.path.insert(0, '..')
import observables
from combine_events import hepmc_files

# ---------------- settings ----------------
# run_analysis.py sets the APE_* variables, for its run; without them the values here apply
runs = {   # tag -> hepmc dir
    "tauf_shower": os.environ.get("APE_HEPMC_DIR", "../results/hepmc/"),      # "../results/<run name>/hepmc/"
}
out_dir = os.environ.get("APE_FEATURE_DIR", "features_raa_jet/")
cases = ["v", "m"]
chunk_size = 50
max_files = None             # None = all

R_lists = {"full": [0.2, 0.4, 0.6, 0.8, 1.0], "charged": [0.2, 0.4, 0.6]}   # must cover the panels of stage 2
loose_jet_minpt = 10.0       # stage 2 may bin from here up, never below

full_rapmax = 3.4            # |y| of the particles of full jets: covers jets of R = 1 up to |y| ~ 2.4
track_ptmin = 0.15           # charged jets: ALICE's track acceptance
track_etamax = 0.9
# ------------------------------------------

NEUTRINOS = (12, 14, 16)
CHARGED = observables.CHARGED_HADRONS + (11, 13)

EVENT_DT = np.dtype([("label", "i8"), ("w", "f8"), ("ncoll", "f8")])
JET_DT = np.dtype([("pt", "f4"), ("eta", "f4"), ("y", "f4"), ("w", "f8"), ("event", "i8")])
KEYS = [(kind, R) for kind, Rs in R_lists.items() for R in Rs]


@contextlib.contextmanager
def suppress_fd_output():
    null_fds = [os.open(os.devnull, os.O_RDWR) for _ in range(2)]
    saved_fds = [os.dup(1), os.dup(2)]
    try:
        os.dup2(null_fds[0], 1)
        os.dup2(null_fds[1], 2)
        yield
    finally:
        os.dup2(saved_fds[0], 1)
        os.dup2(saved_fds[1], 2)
        for fd in null_fds + saved_fds:
            os.close(fd)


def jet_inputs(event):
    """{kind: PseudoJets} of the final particles of one event."""
    p = event.numpy.particles
    final = np.asarray(p.status) == 1
    px, py, pz, e, pid = (np.asarray(a)[final] for a in (p.px, p.py, p.pz, p.e, p.pid))
    pid, pt = np.abs(pid), np.hypot(px, py)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = 0.5 * np.log((e + pz) / (e - pz))
        eta = np.arcsinh(pz / pt)
    select = {"full": (np.abs(y) < full_rapmax) & ~np.isin(pid, NEUTRINOS),
              "charged": (np.abs(eta) < track_etamax) & (pt > track_ptmin) & np.isin(pid, CHARGED)}
    return {kind: [fastjet.PseudoJet(*q) for q in zip(*(a[select[kind]].tolist() for a in (px, py, pz, e)))]
            for kind in R_lists}


def process_file(path):
    """(event row, {key: jet rows}) of one hard event; the jets' event index is filled in later."""
    jets, w_event, first = {key: [] for key in KEYS}, 0.0, None
    with pyhepmc.open(path) as f:
        for event in f:
            w = event.weight("pythia")
            w_event += w
            if first is None:
                first = (event.attributes["hard_label"].astype(int), event.attributes["medium_ncoll"].astype(float))
            particles = jet_inputs(event)
            for kind, R in KEYS:
                # Keep the cluster sequence alive while its jets are used
                seq = fastjet.ClusterSequence(particles[kind], fastjet.JetDefinition(fastjet.antikt_algorithm, R))
                jets[kind, R] += [(j.pt(), j.eta(), j.rap(), w, -1) for j in seq.inclusive_jets(loose_jet_minpt)]
    if first is None:
        raise ValueError("no events")
    return (first[0], w_event, first[1]), jets


def process_chunk(files):
    """A file counts as a whole or, if it fails, not at all: neither its jets nor its weight."""
    events, jets, stats = [], {key: [] for key in KEYS}, Counter()
    with suppress_fd_output():
        for path in files:
            stats["files"] += 1
            try:
                row, file_jets = process_file(path)
            except Exception as ex:
                stats["failed"] += 1
                stats[f"exc_{type(ex).__name__}"] += 1
                continue
            for key in KEYS:
                jets[key] += [r[:-1] + (len(events),) for r in file_jets[key]]
            events.append(row)
    return np.array(events, EVENT_DT), {key: np.array(rows, JET_DT) for key, rows in jets.items()}, stats


def main(nproc):
    for tag, hdir in runs.items():
        os.makedirs(os.path.join(out_dir, tag), exist_ok=True)
        for case in cases:
            files = hepmc_files(os.path.join(hdir, case))[:max_files]
            if not files:
                raise FileNotFoundError(f"[{tag}/{case}] no HepMC files in {os.path.join(hdir, case)}")
            chunks = [files[i:i + chunk_size] for i in range(0, len(files), chunk_size)]
            print(f"[{tag}/{case}] {len(files)} files, {nproc} procs", flush=True)
            events, jets, stats, n_events = [], {key: [] for key in KEYS}, Counter(), 0
            with ProcessPoolExecutor(nproc) as ex:
                for k, (ev, chunk_jets, st) in enumerate(ex.map(process_chunk, chunks), 1):
                    for key in KEYS:
                        chunk_jets[key]["event"] += n_events
                        jets[key].append(chunk_jets[key])
                    events.append(ev)
                    n_events += len(ev)
                    stats.update(st)
                    if k % 20 == 0 or k == len(chunks):
                        print(f"[{tag}/{case}] {k}/{len(chunks)}", flush=True)
            np.save(os.path.join(out_dir, tag, f"events_{case}.npy"), np.concatenate(events))
            for (kind, R), parts in jets.items():
                rows = np.concatenate(parts)
                stats[f"jets_{kind}_{R}"] = len(rows)
                np.save(os.path.join(out_dir, tag, f"jets_{case}_{kind}_{R}.npy"), rows)
            with open(os.path.join(out_dir, tag, f"stats_{case}.json"), "w") as fh:
                json.dump(dict(stats, loose_jet_minpt=loose_jet_minpt, full_rapmax=full_rapmax,
                               track_ptmin=track_ptmin, track_etamax=track_etamax), fh, indent=1)
            print(f"[{tag}/{case}] done: {dict(stats)}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else (os.cpu_count() or 1))
