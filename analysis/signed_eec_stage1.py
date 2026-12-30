# usage: python signed_eec_stage1.py [nproc]
"""
Stage 1 of the signed energy-energy correlator (EEC) of jets: for every jet, the particles whose pairs stage 2
correlates. Signs, pair metric, weights and cuts are all stage 2's, so one extraction serves "phi" and "eta".

mode = "truth":    the hard events alone (m/ medium, v/ pp reference), every hadronization (weight "pythia").
mode = "embedded": each hadronization together with one soft oversample of its medium (s/, or soft_file), as in
    signed_delta_j_per_particle_stage1.py (jet_background.Embedding): jets are found on the event after event-wide
    constituent subtraction (CS) with the flow-modulated background, which gives the axis and the jet pT. The pp
    references are embedded the same way. Stored per jet: its CS constituents, all particles within R of its axis
    (hard and soft, not subtracted), and the particles in the same cone of n_bkg_cones other oversamples of the medium
    (background cones). Stage 2 subtracts the background pairs with them:

        EEC(hard) = EEC(S) - EEC(S x B) + EEC(B x B') - EEC(B)

    S the cone, B and B' background cones of different oversamples, X x Y the pairs of one particle of each. For soft
    particles independent of the hard ones, as in this model, this is exact on average: the hard-soft pairs of S are
    EEC(S x B) - EEC(B x B') on average, and its soft-soft pairs EEC(B), with the correlations within an oversample
    (resonance decays, the common flow). It is the pair analogue of the cone minus mean soft of Delta j, up to the same
    bias of selecting jets on the embedded event. CS constituents are not used for it: CS keeps pT flow, not
    particles (signed_delta_j.md). Dijets only.

Output per (case, R), in out_dir/<mode>/: jets_*.npy (one row per jet: pt, eta, rap, phi, phi_rel = phi - psi2, x, w,
n, n_cone, n_bkg, label, hadronization), cons_* (pt, y, phi of the n constituents of each jet with pT >= pTmin_particles,
in order), cone_* (the n_cone particles within R of the axis, pT >= pTmin_particles: the hard event's in truth mode, hard
and soft in embedded mode), embedded only bkg_* (pt, y, phi, k of the n_bkg particles of the background cones, ordered by cone k) and
cone_hard_* (the n_hard hard particles of the cone: the model's truth, for closure tests only), and stats_*.json.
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
from combine_events import hepmc_files

# ---------------- settings ----------------
# run_analysis.py sets the APE_* variables, for its run; without them the values here apply
hepmc_dir = os.environ.get("APE_HEPMC_DIR", "../results/hepmc/")
out_dir = os.environ.get("APE_FEATURE_DIR", "eec_features_taufshower/")
mode = "truth"               # "truth" or "embedded"
cases = ["v", "m"]
chunk_size = 50
max_files = None             # None = all hard-event files

R_list = [0.4, 0.75, 1.0]    # must cover R_list in stage 2
pTmin_jet_finder = 0.0       # pT threshold of the particles clustered into jets. Keep 0 in embedded mode: CS keeps the pT
                             # flow of the whole event, and a threshold after it drops the soft survivors that make up
                             # for the pT it took from hard particles. With 1 GeV, CS jets came out ~9% below their truth
                             # jets (median, 30-50% PbPb, R = 0.4 - 1), and the EEC normalized by pT_jet^2 ~20% too high.
                             # Truth mode uses the same value, so that both modes have the same jet definition.
pTmin_particles = 1.0        # pT threshold of the stored particles (constituents, cones, background cones): the lowest
                             # cons_minpt of stage 2
rap_min_jet_finder = 0.0
rap_max_jet_finder = 2.0     # embedded: at most cs_max_rap
loose_jet_minpt = 10.0       # stage 2 may cut tighter, never looser
loose_jet_maxrap = None      # |y| of the jet axis; None = all. Stage 2 may cut tighter, never looser. Background cones
                             # take ~n_bkg_cones times the space of the cones: set it in embedded mode.

event_type = "dijet"         # dijet or gammajet (gammajet: truth only)
psi2_source = "soft"         # "soft": pT-weighted psi2 of the medium's soft samples (s/ or soft_file) in |y| < cs_max_rap;
                             # "medium": the medium_psi_2 attribute (as precise as the oversamples it came from: with one,
                             # -0.23 for the averaged 30-50% PbPb medium, whose true plane is 0.005); "zero"; or a number

soft_file = None             # None: hepmc_dir/s/<medium_id>.dat of each event; else this soft file for every event (e.g.
                             # more oversamples of the same hydro event, tools/resample_soft.py)

# embedded mode
cs_max_rap = 1.6             # the soft pT density is flat only up to |eta| ~ 1.75 (frzout samples |y| < 2)
cs_ghost_area = 0.01
cs_max_distance = 0.4
cs_alpha = 0.0
rho_mode = "medium"          # "medium": rho_0 of the medium's soft samples; "grid_median": each event's own (FastJet)
rho_harmonics = (2, 4)       # modulation of rho by these v_n of the soft samples (pT-weighted)
n_bkg_cones = 10             # background cones per jet, in the oversamples after the one embedded; at least 2. Their
                             # noise adds ~1/n_bkg_cones of the background's own fluctuation to the variance.
# ------------------------------------------

JET_DT = np.dtype([("pt", "f4"), ("eta", "f4"), ("rap", "f4"), ("phi", "f4"), ("phi_rel", "f4"), ("x", "f4"),
                   ("w", "f8"), ("n", "i4"), ("n_cone", "i4"), ("n_bkg", "i4"), ("n_hard", "i4"), ("label", "i8"),
                   ("hadronization", "i2")])
PART_DT = np.dtype([("pt", "f4"), ("y", "f4"), ("phi", "f4")])
BKG_DT = np.dtype([("pt", "f4"), ("y", "f4"), ("phi", "f4"), ("k", "i1")])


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


def pt_y_phi(px, py, pz, e):
    return np.hypot(px, py), jb.rapidity(px, py, pz, e), np.arctan2(py, px)


def in_cone(pt, y, phi, jet_phi, jet_rap, R):
    dphi = np.mod(phi - jet_phi + np.pi, 2 * np.pi) - np.pi
    return (dphi ** 2 + (y - jet_rap) ** 2 < R ** 2) & (pt >= pTmin_particles)


class Embedding(jb.Embedding):
    """jet_background.Embedding, with (pt, y, phi) of each oversample's particles above pTmin_particles."""

    def load(self, samples):
        super().load(samples)
        self.kinematics = []
        for s in samples:
            pt, y, phi = pt_y_phi(*s[:4])
            sel = pt >= pTmin_particles
            self.kinematics.append((pt[sel], y[sel], phi[sel]))

    def background_cones(self, event, partner, jet_phi, jet_rap, R):
        """The particles of the cone about the axis in the n_bkg_cones oversamples after the partner one."""
        n = len(self.samples(event))
        if n < n_bkg_cones + 1:
            raise ValueError(f"{n} soft oversamples: n_bkg_cones = {n_bkg_cones} needs at least one more")
        out = []
        for k in range(n_bkg_cones):
            pt, y, phi = self.kinematics[(partner + 1 + k) % n]
            sel = in_cone(pt, y, phi, jet_phi, jet_rap, R)
            rows = np.empty(int(sel.sum()), BKG_DT)
            rows["pt"], rows["y"], rows["phi"], rows["k"] = pt[sel], y[sel], phi[sel], k
            out.append(rows)
        return np.concatenate(out)


_embedding = None


def embedding():
    global _embedding
    if _embedding is None:
        _embedding = Embedding(hepmc_dir, soft_file, max_rap=cs_max_rap, ghost_area=cs_ghost_area,
                               max_distance=cs_max_distance, alpha=cs_alpha, rho_mode=rho_mode,
                               rho_harmonics=rho_harmonics)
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


def parts(pt, y, phi, dtype=PART_DT):
    rows = np.empty(len(pt), dtype)
    rows["pt"], rows["y"], rows["phi"] = pt, y, phi
    return rows


def new_acc():
    return {R: dict(rows=[], cons=[], cone=[], bkg=[], cone_hard=[], stats=Counter()) for R in R_list}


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
        hpt, hy, hphi = pt_y_phi(px, py, pz, e)
        rap_max = rap_max_jet_finder
        if mode == "embedded":
            partner = embedding.partner(event, label, had)
            cone_particles = embedding.embed(event, px, py, pz, e, label, had)
            px, py, pz, e = embedding.subtract(*cone_particles)
            rap_max = min(rap_max_jet_finder, cs_max_rap)
        jpx, jpy, jpz, je = jet_input(px, py, pz, e, rap_max)
        cpt, cy, cphi = pt_y_phi(*cone_particles)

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
                jet_phi, jet_rap = np.arctan2(jet.py(), jet.px()), jet.rap()
                if loose_jet_maxrap is not None and abs(jet_rap) > loose_jet_maxrap:
                    continue
                cons = [q for q in jet.constituents() if q.pt() >= pTmin_particles]
                c = parts([q.pt() for q in cons], [q.rap() for q in cons], [q.phi() for q in cons])
                sel = in_cone(cpt, cy, cphi, jet_phi, jet_rap, R)
                cone = parts(cpt[sel], cy[sel], cphi[sel])
                bkg = hard = None
                if mode == "embedded":
                    bkg = embedding.background_cones(event, partner, jet_phi, jet_rap, R)
                    sel = in_cone(hpt, hy, hphi, jet_phi, jet_rap, R)
                    hard = parts(hpt[sel], hy[sel], hphi[sel])
                else:
                    bkg, hard = np.empty(0, BKG_DT), np.empty(0, PART_DT)
                x = jet.pt() / gamma.pt() if gamma is not None else np.nan
                a["rows"].append((jet.pt(), jet.eta(), jet_rap, jet_phi, np.mod(jet_phi - psi2, 2 * np.pi), x,
                                  weight, len(c), len(cone), len(bkg), len(hard), label, had))
                a["cons"].append(c)
                a["cone"].append(cone)
                a["bkg"].append(bkg)
                a["cone_hard"].append(hard)
                stats["jets"] += 1


FLAT = {"cons": PART_DT, "cone": PART_DT, "bkg": BKG_DT, "cone_hard": PART_DT}


def collect(a):
    """One accumulator's lists as arrays."""
    out = {k: (np.concatenate(a[k]) if a[k] else np.empty(0, dt)) for k, dt in FLAT.items()}
    out["rows"] = np.array(a["rows"], dtype=JET_DT)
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
    if mode == "embedded" and n_bkg_cones < 2:
        raise ValueError("n_bkg_cones: at least 2 (the B x B' term pairs different cones)")
    mdir = os.path.join(out_dir, mode)
    os.makedirs(mdir, exist_ok=True)
    for case in cases:
        files = hepmc_files(os.path.join(hepmc_dir, case))[:max_files]
        chunks = [files[i:i + chunk_size] for i in range(0, len(files), chunk_size)]
        print(f"[{mode}/{case}] {len(files)} files, {len(chunks)} chunks, {nproc} procs", flush=True)
        parts_ = {R: [] for R in R_list}
        total = {R: Counter() for R in R_list}
        with ProcessPoolExecutor(nproc) as ex:
            for k, out in enumerate(ex.map(process_chunk, chunks), 1):
                for R, (arrays, stats) in out.items():
                    parts_[R].append(arrays)
                    total[R].update(stats)
                if k % 10 == 0 or k == len(chunks):
                    print(f"[{mode}/{case}] {k}/{len(chunks)} chunks", flush=True)
        for R in R_list:
            cat = {k: (np.concatenate([p[k] for p in parts_[R]]) if parts_[R] else np.empty(0, dt))
                   for k, dt in list(FLAT.items()) + [("rows", JET_DT)]}
            jets = cat["rows"]
            assert cat["cons"].size == jets["n"].sum()
            assert cat["cone"].size == jets["n_cone"].sum()
            assert cat["bkg"].size == jets["n_bkg"].sum()
            assert cat["cone_hard"].size == jets["n_hard"].sum()
            tag = f"{case}_{R}"
            np.save(os.path.join(mdir, f"jets_{tag}.npy"), jets)
            for name in ("cons", "cone") + (("bkg", "cone_hard") if mode == "embedded" else ()):
                np.save(os.path.join(mdir, f"{name}_{tag}.npy"), cat[name])
            settings = dict(mode=mode, psi2_source=psi2_source, pTmin_jet_finder=pTmin_jet_finder,
                            pTmin_particles=pTmin_particles,
                            loose_jet_minpt=loose_jet_minpt, loose_jet_maxrap=loose_jet_maxrap)
            if mode == "embedded":
                settings.update(n_bkg_cones=n_bkg_cones, cs=embedding().settings())
            with open(os.path.join(mdir, f"stats_{tag}.json"), "w") as fh:
                json.dump(dict(total[R], **settings), fh, indent=1)
            print(f"[{mode}/{case}] R={R}: {len(jets)} jets, {cat['cons'].size} constituents, "
                  f"{cat['cone'].size} cone particles, {cat['bkg'].size} background-cone particles; {dict(total[R])}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else (os.cpu_count() or 1))
