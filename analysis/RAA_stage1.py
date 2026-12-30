# usage: python RAA_stage1.py [nproc]
"""
Stage 1 of R_AA: per-event pT spectra from the HepMC output of evolve_jet.py (event_output.py).

    v   pp references (v/vac_<label>.dat)   one row per hard event
    m   hard events after the medium (m/)   one row per hard event: the "truth level"
    s   soft events of the media (s/)       one row per oversample

A hard event's row is the mean over its hadronizations (each has the weight "pythia" = hard_weight / n_hadronizations),
with weight hard_weight, so that the bootstrap of stage 2 resamples hard events, not hadronizations of one.
The soft background is not added event by event here: the spectrum is additive, so stage 2 adds the mean soft spectrum
of each medium with the right number of hard scatterings per collision (see RAA_stage2.py).
"""
import os, sys, json, contextlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pyhepmc
sys.path.insert(0, '..')
import cross_section
import observables

# ---------------- settings ----------------
# run_analysis.py sets the APE_* variables, for its run; without them the values here apply
runs = {   # tag -> hepmc dir
    "g2_0": os.environ.get("APE_HEPMC_DIR", "../results/hepmc/"),  #"../results_saved/PbPb_DukeAvg_30_50_g2_0/hepmc/",
}
out_dir = os.environ.get("APE_FEATURE_DIR", "features_raa_tauf/")
cases = ["v", "m", "s"]
chunk_size = 200
max_files = None            # None = all

pids = observables.CHARGED_HADRONS   # as CMS (arXiv:1611.01664); [211] for charged pions
pseudorapidity = True                # window in |eta| (CMS), else in |y|
pTmin_RAA, pTmax_RAA = 1.0, 200.0
rapmin_RAA, rapmax_RAA = 0.0, 1.0
num_pt_bins = 6
pT_bins = np.logspace(np.log10(pTmin_RAA), np.log10(pTmax_RAA), num_pt_bins + 1)
# ------------------------------------------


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


def attr(event, name, type_=str, default=None):
    try:
        return event.attributes[name].astype(type_)
    except Exception:
        return default


def spectrum(event):
    counts, _, sums = observables.hepmc_N(
        hepmc_event=event, rap_min=rapmin_RAA, rap_max=rapmax_RAA,
        pTmin=pTmin_RAA, pTmax=pTmax_RAA, pT_bins=pT_bins, include=pids, pseudorapidity=pseudorapidity)
    return counts.astype(np.float64), sums.astype(np.float64)


def hard_row(path):
    """Mean spectrum over the hadronizations of one hard event, and its metadata."""
    C, S, W, first = [], [], [], None
    with pyhepmc.open(path) as f:
        for event in f:
            c, s = spectrum(event)
            C.append(c); S.append(s); W.append(event.weight("pythia"))
            if first is None:
                first = dict(medium_id=attr(event, "medium_id", default=""),
                             ncoll=attr(event, "medium_ncoll", float, np.nan),
                             label=attr(event, "hard_label", default=""))
    if not W:
        raise ValueError("no events")
    W = np.array(W)
    return W @ np.array(C) / W.sum(), W @ np.array(S) / W.sum(), W.sum(), first


def soft_rows(path):
    """One row per oversample of a medium's soft event."""
    rows = []
    with pyhepmc.open(path) as f:
        for event in f:
            c, s = spectrum(event)
            rows.append((c, s, 1.0, dict(medium_id=attr(event, "medium_id", default=""),
                                         ncoll=attr(event, "medium_ncoll", float, np.nan),
                                         label="")))
    return rows


def process_chunk(args):
    case, files = args
    rows, st = [], Counter()
    with suppress_fd_output():
        for path in files:
            st["files"] += 1
            try:
                rows += soft_rows(path) if case == "s" else [hard_row(path)]
            except Exception as ex:
                st["failed"] += 1
                st[f"exc_{type(ex).__name__}"] += 1
    return rows, st


def hepmc_files(directory):
    return sorted(e.path for e in os.scandir(directory) if e.is_file() and not e.name.startswith(".")
                  and (e.name.endswith(".dat") or e.name.endswith(".dat.gz")))


if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else (os.cpu_count() or 1)
    nb = len(pT_bins) - 1
    for tag, hdir in runs.items():
        os.makedirs(os.path.join(out_dir, tag), exist_ok=True)
        for case in cases:
            cdir = os.path.join(hdir, case)
            if not os.path.isdir(cdir):
                print(f"[{tag}/{case}] missing, skipping"); continue
            files = hepmc_files(cdir)
            if max_files:
                files = files[:max_files]
            chunks = [(case, files[i:i + chunk_size]) for i in range(0, len(files), chunk_size)]
            print(f"[{tag}/{case}] {len(files)} files, {nproc} procs", flush=True)
            rows, tot = [], Counter()
            with ProcessPoolExecutor(nproc) as ex:
                for k, (r, st) in enumerate(ex.map(process_chunk, chunks), 1):
                    rows += r; tot.update(st)
                    if k % 10 == 0 or k == len(chunks):
                        print(f"[{tag}/{case}] {k}/{len(chunks)}", flush=True)
            meta = [r[3] for r in rows]
            np.savez(os.path.join(out_dir, tag, f"{case}.npz"),
                     counts=np.array([r[0] for r in rows]).reshape(-1, nb),
                     sums=np.array([r[1] for r in rows]).reshape(-1, nb),
                     w=np.array([r[2] for r in rows], dtype=np.float64),
                     medium_id=np.array([m["medium_id"] for m in meta], dtype=str),
                     ncoll=np.array([m["ncoll"] for m in meta], dtype=np.float64),
                     label=np.array([m["label"] for m in meta], dtype=str),
                     run_dir=str(cross_section.run_dir_of(hdir)),  # for the cross section, in stage 2
                     pT_bins=pT_bins)
            with open(os.path.join(out_dir, tag, f"stats_{case}.json"), "w") as fh:
                json.dump(dict(tot), fh, indent=1)
            print(f"[{tag}/{case}] done: {dict(tot)}")
