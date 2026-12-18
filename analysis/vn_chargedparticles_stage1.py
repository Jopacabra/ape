# usage: python vn_chargedparticles_stage1.py [nproc]
"""
Stage 1 of charged-hadron v_n(pT) with the scalar-product method: flow vectors from the HepMC output of evolve_jet.py
(event_output.py). The method and its choices are described in vn_chargedparticles_stage2.py.

Particles of interest (POI): charged hadrons (observables.CHARGED_HADRONS) in |eta| < poi_eta_max, binned in pT, for
each harmonic n: U = sum exp(i n phi), separately for eta > 0 and eta < 0 (each is correlated with the reference on the
other side), and their number.
Reference: the soft particles only, all final ones in ref_eta_min <= |eta| < ref_eta_max, as two sub-events A (eta < 0)
and B (eta > 0): Q = sum w exp(i n phi), w = pT (as a calorimeter's E_T) or 1.

    v, m   one row per hard event: U and counts, the mean over its hadronizations (weights "pythia"), weight hard_weight
    s      one row per group of particles of a soft oversample: its particles are split at random into n_groups
           groups, so that stage 2 can bootstrap even a single oversample (POI and reference particles are disjoint,
           so a group drawn twice adds no self-correlation)
"""
import os, sys, json, contextlib, zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pyhepmc
sys.path.insert(0, '..')
import observables

# ---------------- settings ----------------
runs = {   # tag -> hepmc dir
    "g2_0": "../results/hepmc/",
}
out_dir = "features_vn/"
cases = ["v", "m", "s"]
chunk_size = 200
max_files = None            # None = all

harmonics = (2, 3)
pids = observables.CHARGED_HADRONS
poi_eta_max = 1.0                       # CMS: |eta| < 1
pT_bins = np.array([1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 20.0, 35.0, 60.0, 100.0])
ref_eta_min, ref_eta_max = 1.0, 2.0     # the soft event has flow only up to |eta| ~ 2 (frzout samples |y| < 2)
ref_weight = "pT"                       # "pT" or "1"
n_groups = 20                           # random particle groups per soft oversample
# ------------------------------------------

NH, NB = len(harmonics), len(pT_bins) - 1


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


def final_particles(event):
    """pT, eta, phi, |pid| of the final particles."""
    p = event.numpy.particles
    fin = np.asarray(p.status) == 1
    px, py, pz = (np.asarray(a)[fin] for a in (p.px, p.py, p.pz))
    pT = np.hypot(px, py)
    with np.errstate(divide="ignore", invalid="ignore"):
        eta = np.arcsinh(pz / pT)
    return pT, eta, np.arctan2(py, px), np.abs(np.asarray(p.pid)[fin])


def poi_vectors(pT, eta, phi, apid):
    """U (NH, 2, NB) complex [side 0: eta > 0, side 1: eta < 0] and counts (NB,) of the POIs."""
    sel = np.isin(apid, pids) & (np.abs(eta) < poi_eta_max) & (pT >= pT_bins[0]) & (pT < pT_bins[-1])
    pT, eta, phi = pT[sel], eta[sel], phi[sel]
    ibin = np.searchsorted(pT_bins, pT, side="right") - 1
    side = (eta < 0).astype(int)
    U = np.zeros((NH, 2, NB), dtype=np.complex128)
    for h, n in enumerate(harmonics):
        np.add.at(U[h], (side, ibin), np.exp(1j * n * phi))
    return U, np.bincount(ibin, minlength=NB).astype(np.float64)


def ref_vectors(pT, eta, phi):
    """Q_A, Q_B (NH,) complex of the reference sub-events."""
    w = pT if ref_weight == "pT" else np.ones_like(pT)
    a = (eta <= -ref_eta_min) & (eta > -ref_eta_max)
    b = (eta >= ref_eta_min) & (eta < ref_eta_max)
    return (np.array([(w[a] * np.exp(1j * n * phi[a])).sum() for n in harmonics]),
            np.array([(w[b] * np.exp(1j * n * phi[b])).sum() for n in harmonics]))


def hard_row(path):
    U, C, W, first = [], [], [], None
    with pyhepmc.open(path) as f:
        for event in f:
            u, c = poi_vectors(*final_particles(event))
            U.append(u); C.append(c); W.append(event.weight("pythia"))
            if first is None:
                xs = attr(event, "GenCrossSection")  # "xsec err ..." [pb]
                first = dict(medium_id=attr(event, "medium_id", default=""),
                             ncoll=attr(event, "medium_ncoll", float, np.nan),
                             xsec=float(xs.split()[0]) * 1e-9 if xs else np.nan,  # pb -> mb
                             label=attr(event, "hard_label", default=""))
    if not W:
        raise ValueError("no events")
    W = np.array(W)
    return dict(U=np.tensordot(W, np.array(U), 1) / W.sum(), counts=W @ np.array(C) / W.sum(), w=W.sum(), **first)


def soft_rows(path):
    rows = []
    with pyhepmc.open(path) as f:
        for event in f:
            mid = attr(event, "medium_id", default="")
            sample = attr(event, "sample", int, 0)
            pT, eta, phi, apid = final_particles(event)
            rng = np.random.default_rng([zlib.crc32(mid.encode()), sample])  # reproducible groups
            group = rng.integers(0, n_groups, len(pT))
            for g in range(n_groups):
                s = group == g
                U, c = poi_vectors(pT[s], eta[s], phi[s], apid[s])
                QA, QB = ref_vectors(pT[s], eta[s], phi[s])
                rows.append(dict(U=U, counts=c, QA=QA, QB=QB, medium_id=mid, sample=sample,
                                 ncoll=attr(event, "medium_ncoll", float, np.nan)))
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


def save(path, rows, case):
    out = dict(U=np.array([r["U"] for r in rows]).reshape(-1, NH, 2, NB),
               counts=np.array([r["counts"] for r in rows]).reshape(-1, NB),
               medium_id=np.array([r["medium_id"] for r in rows], dtype=str),
               ncoll=np.array([r["ncoll"] for r in rows], dtype=np.float64),
               pT_bins=pT_bins, harmonics=np.array(harmonics), poi_eta_max=poi_eta_max,
               ref_eta=np.array([ref_eta_min, ref_eta_max]), ref_weight=ref_weight)
    if case == "s":
        out.update(QA=np.array([r["QA"] for r in rows]).reshape(-1, NH),
                   QB=np.array([r["QB"] for r in rows]).reshape(-1, NH),
                   sample=np.array([r["sample"] for r in rows], dtype=np.int64))
    else:
        out.update(w=np.array([r["w"] for r in rows], dtype=np.float64),
                   xsec=np.array([r["xsec"] for r in rows], dtype=np.float64),
                   label=np.array([r["label"] for r in rows], dtype=str))
    np.savez(path, **out)


if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else (os.cpu_count() or 1)
    for tag, hdir in runs.items():
        os.makedirs(os.path.join(out_dir, tag), exist_ok=True)
        for case in cases:
            cdir = os.path.join(hdir, case)
            if not os.path.isdir(cdir):
                print(f"[{tag}/{case}] missing, skipping"); continue
            files = hepmc_files(cdir)[:max_files]
            chunks = [(case, files[i:i + chunk_size]) for i in range(0, len(files), chunk_size)]
            print(f"[{tag}/{case}] {len(files)} files, {nproc} procs", flush=True)
            rows, tot = [], Counter()
            with ProcessPoolExecutor(nproc) as ex:
                for k, (r, st) in enumerate(ex.map(process_chunk, chunks), 1):
                    rows += r; tot.update(st)
                    if k % 10 == 0 or k == len(chunks):
                        print(f"[{tag}/{case}] {k}/{len(chunks)}", flush=True)
            save(os.path.join(out_dir, tag, f"{case}.npz"), rows, case)
            with open(os.path.join(out_dir, tag, f"stats_{case}.json"), "w") as fh:
                json.dump(dict(tot), fh, indent=1)
            print(f"[{tag}/{case}] done: {dict(tot)}")
