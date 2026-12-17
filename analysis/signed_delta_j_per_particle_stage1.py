# usage: python signed_delta_j_per_particle_stage1.py [nproc]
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
out_dir = "sdjpp_features_taufshower/"
cases = ["v", "m"]
chunk_size = 200

R_list = [0.4, 0.75, 1.0]    # must cover R_list in stage 2
pTmin_jet_finder = 1.0
rap_min_jet_finder = 0.0
rap_max_jet_finder = 2.0
loose_jet_minpt = 10.0       # stage 2 may cut tighter, never looser

event_type = "dijet"         # dijet or gammajet
deflection_dir = "phi"       # phi or eta
# ------------------------------------------

JET_DT = np.dtype([("pt", "f4"), ("eta", "f4"), ("phi", "f4"), ("x", "f4"),
                   ("w", "f8"), ("n", "i4")])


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
    """Worker. Returns {R: (jet table, flat deflection array, flat pT array, Counter)}. No PseudoJets leave."""
    acc = {R: ([], [], [], Counter()) for R in R_list}
    with suppress_fd_output():
        for path in files:
            if os.path.isdir(path):
                continue
            try:                                       # read once, cluster for every R
                with pyhepmc.open(path) as f:
                    event = f.read()
                weight = event.weight("pythia")
            except Exception as ex:
                for *_, stats in acc.values():
                    stats["files"] += 1
                    stats["failed"] += 1
                    stats[f"exc_{type(ex).__name__}"] += 1
                continue

            for R, (rows, defl, cpt, stats) in acc.items():
                stats["files"] += 1
                try:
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
                        cons = jet.constituents()          # once
                    except AttributeError:
                        stats["single_part"] += 1
                        continue
                    if jet.pt() < loose_jet_minpt:
                        stats["below_loose_pt"] += 1
                        continue
                    try:
                        d = np.fromiter(
                            (observables.signed_deflection(jet1=jet, jet2=c, dir=deflection_dir)
                             for c in cons), dtype=np.float64, count=len(cons))
                        p = np.fromiter((c.pt() for c in cons), dtype=np.float64, count=len(cons))
                    except Exception as ex:
                        stats["failed"] += 1
                        stats[f"exc_{type(ex).__name__}"] += 1
                        continue
                    x = jet.pt() / gamma.pt() if gamma is not None else np.nan
                    rows.append((jet.pt(), jet.eta(), np.arctan2(jet.py(), jet.px()),
                                 x, weight, len(cons)))
                    defl.append(d.astype(np.float32))
                    cpt.append(p.astype(np.float32))
    out = {}
    for R, (rows, defl, cpt, stats) in acc.items():
        jets_arr = np.array(rows, dtype=JET_DT)
        defl_arr = np.concatenate(defl) if defl else np.empty(0, np.float32)
        cpt_arr = np.concatenate(cpt) if cpt else np.empty(0, np.float32)
        out[R] = (jets_arr, defl_arr, cpt_arr, stats)
    return out


if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else (os.cpu_count() or 1)
    os.makedirs(out_dir, exist_ok=True)
    for case in cases:
        case_dir = os.path.join(hepmc_dir, case)
        files = sorted(e.path for e in os.scandir(case_dir) if e.is_file())
        chunks = [files[i:i + chunk_size] for i in range(0, len(files), chunk_size)]
        print(f"[{case}] {len(files)} files, {len(chunks)} chunks, {nproc} procs", flush=True)

        acc = {R: ([], [], [], Counter()) for R in R_list}
        with ProcessPoolExecutor(nproc) as ex:
            for k, out in enumerate(ex.map(process_chunk, chunks), 1):
                for R, (j, d, p, st) in out.items():
                    J, D, P, total = acc[R]
                    J.append(j)
                    D.append(d)
                    P.append(p)
                    total.update(st)
                if k % 10 == 0 or k == len(chunks):
                    print(f"[{case}] {k}/{len(chunks)} chunks", flush=True)

        for R, (J, D, P, total) in acc.items():
            jets = np.concatenate(J) if J else np.empty(0, JET_DT)
            defl = np.concatenate(D) if D else np.empty(0, np.float32)
            cpt = np.concatenate(P) if P else np.empty(0, np.float32)
            assert defl.size == jets["n"].sum() == cpt.size
            np.save(os.path.join(out_dir, f"jets_{case}_{R}_{deflection_dir}.npy"), jets)
            np.save(os.path.join(out_dir, f"defl_{case}_{R}_{deflection_dir}.npy"), defl)
            np.save(os.path.join(out_dir, f"cpt_{case}_{R}_{deflection_dir}.npy"), cpt)
            with open(os.path.join(out_dir, f"stats_{case}_{R}_{deflection_dir}.json"), "w") as fh:
                json.dump(dict(total), fh, indent=1)
            print(f"[{case}] R={R}: saved {len(jets)} jets, {defl.size} constituents; {dict(total)}")
