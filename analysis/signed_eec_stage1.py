# usage: python stage1_extract_eec.py [nproc]
import os, sys, json, contextlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pyhepmc
import fastjet
sys.path.insert(0, '..')
import observables

# ---------------- settings ----------------
hepmc_dir = "../results/hepmc/"  #"../results_saved/PbPb_DukeAvg_30_50_g2_0/hepmc/"
out_dir = "eec_features_taufshower/"
cases = ["v", "m"]
chunk_size = 200

R = 0.75
pTmin_jet_finder = 1.0
rap_min_jet_finder = 0.0
rap_max_jet_finder = 2.0
loose_jet_minpt = 10.0       # stage 2 may cut tighter, never looser

event_type = "dijet"         # dijet or gammajet
# NOTE: no deflection_dir here -- signs are computed in stage 2, so one extraction serves phi and eta
# ------------------------------------------

JET_DT = np.dtype([("pt", "f4"), ("eta", "f4"), ("phi", "f4"), ("x", "f4"),
                   ("w", "f8"), ("n", "i4")])
CONS_DT = np.dtype([("pt", "f4"), ("y", "f4"), ("phi", "f4")])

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

def process_chunk(files):
    """Worker. Returns (jet table, flat constituent table, Counter). No PseudoJets leave."""
    rows, cons_out, stats = [], [], Counter()
    with suppress_fd_output():
        for path in files:
            if os.path.isdir(path):
                continue
            stats["files"] += 1
            try:
                with pyhepmc.open(path) as f:
                    event = f.read()
                weight = event.weight("pythia")
                gamma = None
                if event_type == "gammajet":
                    gamma, jet = observables.hepmc_to_fastjet_gamma_jet_pairs(
                        hepmc_event=event, R=R, rap_min=rap_min_jet_finder,
                        rap_max=rap_max_jet_finder, pTmin=pTmin_jet_finder,
                        scheme=fastjet.WTA_pt_scheme)
                    jets = [jet]
                else:
                    jets = observables.hepmc_to_fastjet(
                        hepmc_event=event, R=R, rap_min=rap_min_jet_finder,
                        rap_max=rap_max_jet_finder, pTmin=pTmin_jet_finder,
                        scheme=fastjet.WTA_pt_scheme)
            except Exception as ex:
                stats["failed"] += 1
                stats[f"exc_{type(ex).__name__}"] += 1
                continue

            for jet in jets:
                if jet is None:
                    stats["no_pair"] += 1
                    continue
                try:
                    cons = jet.constituents()
                except AttributeError:
                    stats["single_part"] += 1
                    continue
                if jet.pt() < loose_jet_minpt:
                    stats["below_loose_pt"] += 1
                    continue
                try:
                    c_arr = np.array([(c.pt(), c.rap(), c.phi()) for c in cons], dtype=CONS_DT)
                except Exception as ex:
                    stats["failed"] += 1
                    stats[f"exc_{type(ex).__name__}"] += 1
                    continue
                x = jet.pt() / gamma.pt() if gamma is not None else np.nan
                rows.append((jet.pt(), jet.eta(), np.arctan2(jet.py(), jet.px()),
                             x, weight, len(cons)))
                cons_out.append(c_arr)
    jets_arr = np.array(rows, dtype=JET_DT)
    cons_arr = np.concatenate(cons_out) if cons_out else np.empty(0, CONS_DT)
    return jets_arr, cons_arr, stats

if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else (os.cpu_count() or 1)
    os.makedirs(out_dir, exist_ok=True)
    for case in cases:
        case_dir = os.path.join(hepmc_dir, case)
        files = sorted(e.path for e in os.scandir(case_dir) if e.is_file())
        chunks = [files[i:i + chunk_size] for i in range(0, len(files), chunk_size)]
        print(f"[{case}] {len(files)} files, {len(chunks)} chunks, {nproc} procs", flush=True)

        J, C, total = [], [], Counter()
        with ProcessPoolExecutor(nproc) as ex:
            for k, (j, c, st) in enumerate(ex.map(process_chunk, chunks), 1):
                J.append(j); C.append(c); total.update(st)
                if k % 10 == 0 or k == len(chunks):
                    print(f"[{case}] {k}/{len(chunks)} chunks", flush=True)

        jets = np.concatenate(J) if J else np.empty(0, JET_DT)
        cons = np.concatenate(C) if C else np.empty(0, CONS_DT)
        assert cons.size == jets["n"].sum()
        np.save(os.path.join(out_dir, f"jets_{case}_{R}.npy"), jets)
        np.save(os.path.join(out_dir, f"cons_{case}_{R}.npy"), cons)
        with open(os.path.join(out_dir, f"stats_{case}_{R}.json"), "w") as fh:
            json.dump(dict(total), fh, indent=1)
        print(f"[{case}] saved {len(jets)} jets, {cons.size} constituents; {dict(total)}")
