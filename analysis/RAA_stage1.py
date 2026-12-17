# usage: python stage1_extract_raa.py [nproc]
import os, sys, json, contextlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pyhepmc
sys.path.insert(0, '..')
import observables

# ---------------- settings ----------------
runs = {   # tag -> hepmc dir
    "g2_0": "../results/hepmc/",  #"../results_saved/PbPb_DukeAvg_30_50_g2_0/hepmc/",
}
out_dir = "features_raa_tauf/"
cases = ["v", "m"]
chunk_size = 200
max_files = None            # None = all

pids = [211]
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


def process_chunk(files):
    nb = len(pT_bins) - 1
    C, S, W, st = [], [], [], Counter()
    with suppress_fd_output():
        for path in files:
            st["files"] += 1
            try:
                with pyhepmc.open(path) as f:
                    event = f.read()
                N_counts, _, bin_sums = observables.hepmc_N(
                    hepmc_event=event, rap_min=rapmin_RAA, rap_max=rapmax_RAA,
                    pTmin=pTmin_RAA, pTmax=pTmax_RAA, pT_bins=pT_bins, include=pids)
                w = event.weight("pythia")
            except Exception as ex:
                st["failed"] += 1
                st[f"exc_{type(ex).__name__}"] += 1
                continue
            C.append(N_counts); S.append(bin_sums); W.append(w)
    return (np.array(C, dtype=np.float64).reshape(-1, nb),
            np.array(S, dtype=np.float64).reshape(-1, nb),
            np.array(W, dtype=np.float64), st)


if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else (os.cpu_count() or 1)
    for tag, hdir in runs.items():
        os.makedirs(os.path.join(out_dir, tag), exist_ok=True)
        for case in cases:
            cdir = os.path.join(hdir, case)
            if not os.path.isdir(cdir):
                print(f"[{tag}/{case}] missing, skipping"); continue
            files = sorted(e.path for e in os.scandir(cdir) if e.is_file())
            if max_files:
                files = files[:max_files]
            chunks = [files[i:i + chunk_size] for i in range(0, len(files), chunk_size)]
            print(f"[{tag}/{case}] {len(files)} files, {nproc} procs", flush=True)
            C, S, W, tot = [], [], [], Counter()
            with ProcessPoolExecutor(nproc) as ex:
                for k, (c, s, w, st) in enumerate(ex.map(process_chunk, chunks), 1):
                    C.append(c); S.append(s); W.append(w); tot.update(st)
                    if k % 10 == 0 or k == len(chunks):
                        print(f"[{tag}/{case}] {k}/{len(chunks)}", flush=True)
            np.savez(os.path.join(out_dir, tag, f"{case}.npz"),
                     counts=np.concatenate(C), sums=np.concatenate(S),
                     w=np.concatenate(W), pT_bins=pT_bins)
            with open(os.path.join(out_dir, tag, f"stats_{case}.json"), "w") as fh:
                json.dump(dict(tot), fh, indent=1)
            print(f"[{tag}/{case}] done: {dict(tot)}")
