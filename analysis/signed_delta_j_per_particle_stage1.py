# usage: python signed_delta_j_per_particle_stage1.py [nproc]
"""
Stage 1 of the signed per-particle deflection Delta j: for every jet, the signed azimuthal (or rapidity) offset of each
constituent from the jet axis (observables.signed_deflection_phi), relative to the event plane psi2.

mode = "truth":    the hard events alone (m/ medium, v/ pp reference), every hadronization (weight "pythia").
mode = "embedded": each hadronization together with one soft oversample of its medium (s/, or soft_file). Jets are
    found on the event after event-wide constituent subtraction (CS, jet_background.py), with a background density
    modulated by the background's own v_2, v_4 (a flat one leaves more background on the in-plane side of every cone,
    a fake deflection towards the plane). The pp references are embedded the same way. Stored per jet:
      - its CS constituents (defl, cpt);
      - all particles within R of its axis, not subtracted (defl_cone, cpt_cone);
      - the mean soft content of that cone, over all oversamples of the medium (soft_mean: per jet, for each
        threshold of soft_mean_thresholds, counts in 2 cone_bins_per_side bins of Delta j / R in [-1, 1]).
    Stage 2 uses either the CS constituents, or cone minus mean soft. CS keeps pT flow, not particle number: for
    pp jets of R = 1 it removes ~40% of the jet's particles above 1 GeV (the tails most), its soft survivors are ~40% of
    the constituents and 2.4 times as many as in a cone of background alone (the jet's particles take the ghosts), and
    the modulated density strips more from the in-plane side of the jet. Cone minus mean soft is exact on average in
    this model, where soft and hard particles are independent and add, up to the bias of selecting jets (soft upward
    fluctuations help a jet pass: +1% of the soft content at R = 1). Its price is the soft fluctuation of the cone
    (~70 soft particles above 1 GeV in R = 1, ~11 in R = 0.4, against ~15-20 of the jet). Dijets only.
    claude_docs/production_analysis_notes.md has the closure numbers.

Output per (case, R, deflection_dir), in out_dir/<mode>/: jets_*.npy (one row per jet: pt, eta, phi, phi_rel = phi -
psi2, x, w, n, n_cone, label, hadronization), defl_* / cpt_* (Delta j and pT of the n constituents of each jet, in
order), defl_cone_* / cpt_cone_* (the n_cone particles within R of the axis, pT > pTmin_jet_finder: the hard event's in
truth mode, hard and soft not subtracted in embedded mode), embedded only soft_mean_* (Nj, n_thresholds, 2
cone_bins_per_side), and stats_*.json.
"""
import os, sys, json, contextlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pyhepmc
import fastjet
sys.path.insert(0, '..')
import observables
import jet_background as jb
from scipy.spatial import cKDTree
from combine_events import SoftSamples, hepmc_files

# ---------------- settings ----------------
hepmc_dir = "../results/hepmc/"
out_dir = "sdjpp_features_taufshower/"
mode = "truth"               # "truth" or "embedded"
cases = ["v", "m"]
chunk_size = 50
max_files = None             # None = all hard-event files

R_list = [0.4, 0.75, 1.0]    # must cover R_list in stage 2
pTmin_jet_finder = 1.0
rap_min_jet_finder = 0.0
rap_max_jet_finder = 2.0     # embedded: at most cs_max_rap
loose_jet_minpt = 10.0       # stage 2 may cut tighter, never looser

event_type = "dijet"         # dijet or gammajet (gammajet: truth only)
deflection_dir = "phi"       # phi or eta
psi2_source = "soft"         # "soft": pT-weighted psi2 of the medium's soft samples (s/ or soft_file) in |y| < cs_max_rap;
                             # "medium": the medium_psi_2 attribute (as precise as the oversamples it came from: with one,
                             # -0.23 for the averaged 30-50% PbPb medium, whose true plane is 0.005); "zero"; or a number

soft_file = None             # None: hepmc_dir/s/<medium_id>.dat of each event; else this soft file for every event (e.g.
                             # more oversamples of the same hydro event, tools/resample_soft.py)

# embedded mode
cs_max_rap = 1.6             # the soft pT density is flat only up to |eta| ~ 1.75 (frzout samples |y| < 2)
cs_ghost_area = 0.01
cs_max_distance = 0.4        # residual pT above 1 GeV per area: ~1.9 (0.25), 1.2 (0.4), 0.9 (0.6); time ~ max_distance^2
cs_alpha = 0.0
rho_mode = "medium"          # "medium": rho_0 of the medium's soft samples; "grid_median": each event's own (FastJet)
rho_harmonics = (2, 4)       # modulation of rho by these v_n of the soft samples (pT-weighted)
soft_mean_thresholds = (1.0, 1.5, 2.0, 3.0)   # the cons_minpt values stage 2 can use with cone minus mean soft
cone_bins_per_side = 24      # stage 2's n_bins_per_side must divide it
# ------------------------------------------

JET_DT = np.dtype([("pt", "f4"), ("eta", "f4"), ("phi", "f4"), ("phi_rel", "f4"), ("x", "f4"),
                   ("w", "f8"), ("n", "i4"), ("n_cone", "i4"), ("label", "i8"), ("hadronization", "i2")])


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
    p = event.numpy.particles
    fin = np.asarray(p.status) == 1
    return tuple(np.asarray(a)[fin].astype(np.float64) for a in (p.px, p.py, p.pz, p.e))


def jet_input(px, py, pz, e, rap_max):
    y = jb.rapidity(px, py, pz, e)
    sel = (np.abs(y) <= rap_max) & (np.hypot(px, py) > pTmin_jet_finder)
    if rap_min_jet_finder > 0:
        sel &= np.abs(y) > rap_min_jet_finder
    return px[sel], py[sel], pz[sel], e[sel]


def cluster(px, py, pz, e, R):
    """anti-kT jets with the WTA pT axis. Returns (cluster sequence, jets): keep the sequence alive."""
    particles = [fastjet.PseudoJet(*p) for p in zip(px.tolist(), py.tolist(), pz.tolist(), e.tolist())]
    seq = fastjet.ClusterSequence(particles, fastjet.JetDefinition(fastjet.antikt_algorithm, R, fastjet.WTA_pt_scheme))
    return seq, seq.inclusive_jets()


def deflections(jet_phi, jet_rap, phi, rap, psi2):
    if deflection_dir == "phi":
        return observables.signed_deflection_phi(jet_phi, phi, psi2)
    return np.sign(jet_rap) * (rap - jet_rap) if jet_rap != 0 else np.full(len(phi), np.nan)


class Embedding:
    """
    The soft samples of a medium, their background density and the pool of all their particles (one medium at a time). One
    per worker process (embedding()), kept across chunks, so that each worker reads a soft file once.
    """

    def __init__(self, hepmc_dir):
        self.soft = SoftSamples(hepmc_dir)
        if soft_file is not None:
            self.soft.path = lambda _key: soft_file
        self.key = None

    def samples(self, event):
        mid = soft_file if soft_file is not None else attr(event, "medium_id")
        if mid != self.key:
            self.key = mid
            self.list = self.soft(mid)
            self.background = jb.Background.from_samples(self.list, cs_max_rap, rho_harmonics)
            self.psi2 = jb.Background.from_samples(self.list, cs_max_rap, (2,)).harmonics[2][1]
            self.pool_tree, self.pool = self.make_pool(self.list)
        return self.list

    @staticmethod
    def make_pool(samples):
        """All soft particles above the lowest threshold, of all oversamples, in a tree in (y, phi) (phi periodic)."""
        px, py, pz, e = (np.concatenate([s[k] for s in samples]) for k in range(4))
        pt = np.hypot(px, py)
        sel = pt >= min(soft_mean_thresholds)
        y, phi = jb.rapidity(px, py, pz, e)[sel], np.arctan2(py, px)[sel]
        tree = cKDTree(np.column_stack([y + 100.0, np.mod(phi, 2 * np.pi)]), boxsize=[1e6, 2 * np.pi])
        return tree, (pt[sel], y, phi, len(samples))

    def subtract(self, px, py, pz, e):
        bg = self.background
        if rho_mode == "grid_median":
            bg = bg.scaled(jb.grid_median_rho(px, py, pz, e, cs_max_rap))
        return jb.constituent_subtraction(px, py, pz, e, bg, max_rap=cs_max_rap, ghost_area=cs_ghost_area,
                                          max_distance=cs_max_distance, alpha=cs_alpha)

    def soft_mean(self, jet_phi, jet_rap, R, psi2):
        """Mean soft counts in the cone of radius R about the axis: (n_thresholds, 2 cone_bins_per_side) in Delta j / R."""
        pt, y, phi, n_samples = self.pool
        idx = self.pool_tree.query_ball_point([jet_rap + 100.0, np.mod(jet_phi, 2 * np.pi)], R)
        u = deflections(jet_phi, jet_rap, phi[idx], y[idx], psi2) / R
        edges = np.linspace(-1.0, 1.0, 2 * cone_bins_per_side + 1)
        return np.array([np.histogram(u[pt[idx] >= t], edges)[0] for t in soft_mean_thresholds],
                        dtype=np.float32) / n_samples


_embedding = None


def embedding():
    global _embedding
    if _embedding is None:
        _embedding = Embedding(hepmc_dir)
    return _embedding


def psi2_of(event, embedding):
    if not isinstance(psi2_source, str):
        return float(psi2_source)
    if psi2_source == "zero":
        return 0.0
    if psi2_source == "soft":
        embedding.samples(event)
        return float(embedding.psi2)
    psi = attr(event, "medium_psi_2", float)
    if psi is None:
        raise ValueError("no medium_psi_2 attribute: set psi2_source")
    return psi


def cone(px, py, pz, e, jet_phi, jet_rap, R, psi2):
    """Delta j and pT of the particles (pT > pTmin_jet_finder) within R of the axis."""
    pt, phi, y = np.hypot(px, py), np.arctan2(py, px), jb.rapidity(px, py, pz, e)
    dphi = np.mod(phi - jet_phi + np.pi, 2 * np.pi) - np.pi
    sel = (dphi ** 2 + (y - jet_rap) ** 2 < R ** 2) & (pt > pTmin_jet_finder)
    return deflections(jet_phi, jet_rap, phi[sel], y[sel], psi2), pt[sel]


def new_acc():
    return {R: dict(rows=[], defl=[], cpt=[], defl_cone=[], cpt_cone=[], soft_mean=[], stats=Counter()) for R in R_list}


def process_file(path, acc, embedding):
    """All hadronizations of one hard-event file into acc[R]."""
    with pyhepmc.open(path) as f:
        events = list(f)
    for event in events:
        weight = event.weight("pythia")
        label = int(attr(event, "hard_label", default="-1"))
        had = attr(event, "hadronization", int, 0)
        psi2 = psi2_of(event, embedding)
        px, py, pz, e = final_particles(event)
        cone_particles = (px, py, pz, e)
        rap_max = rap_max_jet_finder
        if mode == "embedded":
            samples = embedding.samples(event)
            sx, sy, sz, se = samples[(label + had) % len(samples)][:4]   # as combine_events.py --pairing one
            cone_particles = tuple(np.concatenate(a) for a in ((px, sx), (py, sy), (pz, sz), (e, se)))
            px, py, pz, e = embedding.subtract(*cone_particles)
            rap_max = min(rap_max_jet_finder, cs_max_rap)
        jpx, jpy, jpz, je = jet_input(px, py, pz, e, rap_max)

        for R, a in acc.items():
            stats = a["stats"]
            stats["events"] += 1
            try:
                if event_type == "gammajet":
                    if mode != "truth":
                        raise ValueError("gammajet: truth mode only")
                    gamma, jet = observables.hepmc_to_fastjet_gamma_jet_pairs(
                        hepmc_event=event, R=R, rap_min=rap_min_jet_finder, rap_max=rap_max_jet_finder,
                        pTmin=pTmin_jet_finder, scheme=fastjet.WTA_pt_scheme)
                    seq, jets = None, [jet]
                else:
                    gamma = None
                    seq, jets = cluster(jpx, jpy, jpz, je, R)
            except Exception as ex:
                stats["failed"] += 1
                stats[f"exc_{type(ex).__name__}"] += 1
                continue
            for jet in jets:
                if jet is None:
                    stats["no_pair"] += 1
                    continue
                if jet.pt() < loose_jet_minpt:
                    continue
                cons = jet.constituents()
                phi_c = np.array([c.phi() for c in cons])
                rap_c = np.array([c.rap() for c in cons])
                jet_phi, jet_rap = np.arctan2(jet.py(), jet.px()), jet.rap()
                d = deflections(jet_phi, jet_rap, phi_c, rap_c, psi2)
                stats["constituents"] += len(d)
                stats["constituents_beyond_R"] += int(np.sum(np.abs(d) > R))
                dc, pc = cone(*cone_particles, jet_phi, jet_rap, R, psi2)
                a["defl_cone"].append(dc.astype(np.float32))
                a["cpt_cone"].append(pc.astype(np.float32))
                if mode == "embedded":
                    a["soft_mean"].append(embedding.soft_mean(jet_phi, jet_rap, R, psi2))
                x = jet.pt() / gamma.pt() if gamma is not None else np.nan
                a["rows"].append((jet.pt(), jet.eta(), jet_phi, np.mod(jet_phi - psi2, 2 * np.pi), x, weight,
                                  len(cons), len(dc), label, had))
                a["defl"].append(d.astype(np.float32))
                a["cpt"].append(np.array([c.pt() for c in cons], dtype=np.float32))
                stats["jets"] += 1


FLAT = ("defl", "cpt", "defl_cone", "cpt_cone")


def collect(a):
    """One accumulator's lists as arrays."""
    out = {k: (np.concatenate(a[k]) if a[k] else np.empty(0, np.float32)) for k in FLAT}
    out["rows"] = np.array(a["rows"], dtype=JET_DT)
    nb = 2 * cone_bins_per_side
    out["soft_mean"] = np.array(a["soft_mean"], np.float32).reshape(-1, len(soft_mean_thresholds), nb)
    return out


def process_chunk(files):
    acc = new_acc()
    with suppress_fd_output():
        for path in files:
            try:
                process_file(path, acc, embedding())
            except Exception as ex:
                for a in acc.values():
                    a["stats"]["failed_files"] += 1
                    a["stats"][f"exc_{type(ex).__name__}"] += 1
    return {R: (collect(a), a["stats"]) for R, a in acc.items()}


def main(nproc):
    if mode not in ("truth", "embedded"):
        raise ValueError(mode)
    mdir = os.path.join(out_dir, mode)
    os.makedirs(mdir, exist_ok=True)
    for case in cases:
        files = hepmc_files(os.path.join(hepmc_dir, case))[:max_files]
        chunks = [files[i:i + chunk_size] for i in range(0, len(files), chunk_size)]
        print(f"[{mode}/{case}] {len(files)} files, {len(chunks)} chunks, {nproc} procs", flush=True)
        parts = {R: [] for R in R_list}
        total = {R: Counter() for R in R_list}
        with ProcessPoolExecutor(nproc) as ex:
            for k, out in enumerate(ex.map(process_chunk, chunks), 1):
                for R, (arrays, stats) in out.items():
                    parts[R].append(arrays)
                    total[R].update(stats)
                if k % 10 == 0 or k == len(chunks):
                    print(f"[{mode}/{case}] {k}/{len(chunks)} chunks", flush=True)
        for R in R_list:
            cat = {k: np.concatenate([p[k] for p in parts[R]]) if parts[R] else None
                   for k in FLAT + ("rows", "soft_mean")}
            jets = cat["rows"] if cat["rows"] is not None else np.empty(0, JET_DT)
            assert cat["defl"].size == jets["n"].sum() == cat["cpt"].size
            assert cat["defl_cone"].size == jets["n_cone"].sum() == cat["cpt_cone"].size
            tag = f"{case}_{R}_{deflection_dir}"
            np.save(os.path.join(mdir, f"jets_{tag}.npy"), jets)
            for name in FLAT + (("soft_mean",) if mode == "embedded" else ()):
                np.save(os.path.join(mdir, f"{name}_{tag}.npy"), cat[name])
            with open(os.path.join(mdir, f"stats_{tag}.json"), "w") as fh:
                json.dump(dict(total[R], mode=mode, psi2_source=psi2_source, soft_file=soft_file,
                               soft_mean_thresholds=list(soft_mean_thresholds), cone_bins_per_side=cone_bins_per_side,
                               cs=dict(max_rap=cs_max_rap, ghost_area=cs_ghost_area, max_distance=cs_max_distance,
                                       alpha=cs_alpha, rho_mode=rho_mode, rho_harmonics=list(rho_harmonics))),
                          fh, indent=1)
            print(f"[{mode}/{case}] R={R}: {len(jets)} jets, {cat['defl'].size} constituents, "
                  f"{cat['defl_cone'].size} cone particles; {dict(total[R])}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else (os.cpu_count() or 1))
