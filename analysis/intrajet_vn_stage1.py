# stage1_extract.py   usage: python stage1_extract.py [nproc]
import os, sys, json, contextlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pyhepmc
import fastjet
sys.path.insert(0, '..')
import observables

# ---------------- settings ----------------
flow = "x"
# run_analysis.py sets the APE_* variables, for its run; without them the values here apply
hepmc_dir = os.environ.get("APE_HEPMC_DIR", "../results/hepmc/")
out_dir = os.environ.get("APE_FEATURE_DIR", f"intrajet_vn_{flow}_features_tauf_shower/")
cases = ["v", "m"]
chunk_size = 200              # files per task

R_list = [0.4, 0.75, 1.0]    # must cover R_list in stage 2
pTmin_jet_finder = 1.0
rap_min_jet_finder = 0.0
rap_max_jet_finder = 2
gamma_min_pt = 3.0
loose_jet_minpt = 10.0        # stage 2 can cut tighter, never looser
pt_weighting = 0
refaxis = "jet"
event_type = "dijet"          # dijet or gammajet
# ------------------------------------------

DT = np.dtype([("pt", "f4"), ("y", "f4"), ("phi", "f4"), ("nconst", "i4"),
               ("w", "f8"), ("gamma_pt", "f4"),
               ("v1", "f4"), ("v2", "f4"), ("v3", "f4")])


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


def vns(jet, gamma):
    out = []
    for n in (1, 2, 3):
        if refaxis == "jet" or event_type == "dijet":
            v = observables.fastjet_intrajetvnish_total(
                jet=jet, flow=flow, n=n, pt_weighting=pt_weighting)
        else:
            v = observables.fastjet_intrajetvnish_total_gammaref(
                jet=jet, gamma=gamma, flow=flow, n=n, pt_weighting=pt_weighting)
        out.append(float(v))
    return out


def process_chunk(files):
    """Worker. Returns {R: (structured array, Counter)}. No PseudoJets leave here."""
    acc = {R: ([], Counter()) for R in R_list}
    with suppress_fd_output():                      # once per chunk
        for path in files:
            if os.path.isdir(path):
                continue
            try:                                    # read once, cluster for every R
                with pyhepmc.open(path) as f:
                    event = f.read()
                weight = event.weight("pythia")
            except Exception as ex:
                for _, stats in acc.values():
                    stats["files"] += 1
                    stats["failed"] += 1
                    stats[f"exc_{type(ex).__name__}"] += 1
                continue

            for R, (rows, stats) in acc.items():
                stats["files"] += 1
                try:
                    if event_type == "gammajet":
                        gamma, jet = observables.hepmc_to_fastjet_gamma_jet_pairs(
                            hepmc_event=event, R=R, rap_min=rap_min_jet_finder,
                            rap_max=rap_max_jet_finder, pTmin=pTmin_jet_finder,
                            scheme=fastjet.WTA_pt_scheme, min_gamma_pt=gamma_min_pt)
                        if jet is None:
                            stats["no_trigger"] += 1
                            continue
                        jets, gammas = [jet], [gamma]
                    else:
                        jets = observables.hepmc_to_fastjet(
                            hepmc_event=event, R=R, rap_min=rap_min_jet_finder,
                            rap_max=rap_max_jet_finder, pTmin=pTmin_jet_finder,
                            scheme=fastjet.WTA_pt_scheme)
                        gammas = [None] * len(jets)
                        if len(jets) == 0:
                            stats["no_trigger"] += 1
                            continue

                    for jet, gamma in zip(jets, gammas):
                        if jet.pt() < loose_jet_minpt:
                            stats["below_loose_pt"] += 1
                            continue
                        nconst = len(jet.constituents())      # once
                        v1, v2, v3 = vns(jet, gamma)
                        rows.append((jet.pt(), jet.rap(), np.arctan2(jet.py(), jet.px()),
                                     nconst, weight,
                                     gamma.pt() if gamma is not None else np.nan,
                                     v1, v2, v3))
                except Exception as ex:
                    stats["failed"] += 1
                    stats[f"exc_{type(ex).__name__}"] += 1
    return {R: (np.array(rows, dtype=DT), stats) for R, (rows, stats) in acc.items()}


if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else (os.cpu_count() or 1)
    os.makedirs(out_dir, exist_ok=True)
    for case in cases:
        case_dir = os.path.join(hepmc_dir, case)
        files = sorted(e.path for e in os.scandir(case_dir) if e.is_file())
        chunks = [files[i:i + chunk_size] for i in range(0, len(files), chunk_size)]
        print(f"[{case}] {len(files)} files, {len(chunks)} chunks, {nproc} procs", flush=True)

        acc = {R: ([], Counter()) for R in R_list}
        with ProcessPoolExecutor(nproc) as ex:
            for k, out in enumerate(ex.map(process_chunk, chunks), 1):
                for R, (arr, st) in out.items():
                    arrays, total = acc[R]
                    arrays.append(arr)
                    total.update(st)
                if k % 10 == 0 or k == len(chunks):
                    print(f"[{case}] {k}/{len(chunks)} chunks", flush=True)

        for R, (arrays, total) in acc.items():
            table = np.concatenate(arrays) if arrays else np.empty(0, dtype=DT)
            np.save(os.path.join(out_dir, f"jets_{case}_R{R}.npy"), table)
            with open(os.path.join(out_dir, f"stats_{case}_R{R}.json"), "w") as fh:
                json.dump(dict(total), fh, indent=1)
            print(f"[{case}] R={R}: saved {len(table)} jets; stats: {dict(total)}")
