r"""
pp validation of the formation-time veto on Pythia's final-state radiation, and of the vacuum (N_0) shells that refill it
(claude_docs/tauf_vacuum_shower.md).

Vetoed Pythia alone ("veto_*") is NOT expected to reproduce unvetoed Pythia. With the shells ("shells_*") the late part of
the shower comes from ape's production code (parton_evolution.evolve_event_in_vacuum), without a medium. Differences from
Pythia's own shower are expected there too. The 5% lines are a reference, not a pass/fail criterion.

Arms share their hard processes: the generator is reseeded for every event, so ratios to the unvetoed arm are
correlated and the block bootstrap resamples the same blocks in both.

Reported per jet p_T bin, at hadron level and for jets built from the final partons:
  D(z), D(xi) of the (charged, at hadron level) constituents, jet mass, m / p_T, constituent multiplicity,
  and p_T(jet) / p_T(matched hard parton). For parton-level jets also the soft-drop z_g and R_g (z_cut = 0.1, beta = 0)
  and the primary Lund plane (ln 1/Delta, ln k_t) of the Cambridge/Aachen declustering.
Shell arms are parton level only: the shells are filled after Pythia's parton level, outside its hadronization.
Also: the "Sudakov check". The shower below a vetoed emission should continue unchanged, so the first hard-system
emission inside the allowed region must have the same (ln 1/x, ln k_perp) distribution with and without the veto,
up to recoil from emissions that are vetoed in one arm only.

Usage, from the project root (needs user_config.yml, pythia8, fastjet):
    python tests/validate_fsr_veto_pp.py run  --out DIR [--events 20000] [--workers 8] [--mpi on|off] [--arms a,b]
    python tests/validate_fsr_veto_pp.py run  --out DIR --arms none,veto_0.37 --c1 0.5     # c1 variation
    python tests/validate_fsr_veto_pp.py report --out DIR [--mpi on|off] [--plot FILE.png]
"""
import argparse
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# name -> ApeUserHooks arguments. The unvetoed arm monitors at TAU0_REF, for the Sudakov check.
TAU0_REF = 0.37
ARMS = {
    "none": dict(fsr_mode="monitor", tau0=TAU0_REF),
    "veto_0.2": dict(fsr_mode="veto", tau0=0.2),
    "veto_0.37": dict(fsr_mode="veto", tau0=0.37),
    "veto_1.0": dict(fsr_mode="veto", tau0=1.0),
    "veto_all": dict(fsr_mode="veto", tau0=0.0),
    "veto_0.37_keep_gqq": dict(fsr_mode="veto", tau0=0.37, keep_gqq=True),  # sizes the g -> q qbar part of the refill
    # Vetoed shower + vacuum shells. "shells": overrides of jet.tauf settings.
    "shells_0.37": dict(fsr_mode="veto", tau0=0.37, shells={}),
    "shells_0.37_ao": dict(fsr_mode="veto", tau0=0.37, shells=dict(N0_ANGULAR_ORDERING=True)),
    "shells_0.37_kappa0.5": dict(fsr_mode="veto", tau0=0.37, shells=dict(N0_KAPPA=0.5)),
    "shells_0.37_kappa2": dict(fsr_mode="veto", tau0=0.37, shells=dict(N0_KAPPA=2.0)),
    "shells_0.1": dict(fsr_mode="veto", tau0=0.1, shells={}),
    "shells_0.3": dict(fsr_mode="veto", tau0=0.3, shells={}),
    "shells_0.6": dict(fsr_mode="veto", tau0=0.6, shells={}),
    "shells_0.1_ao": dict(fsr_mode="veto", tau0=0.1, shells=dict(N0_ANGULAR_ORDERING=True)),
    "shells_0.6_ao": dict(fsr_mode="veto", tau0=0.6, shells=dict(N0_ANGULAR_ORDERING=True)),
}

PT_BINS = np.array([40.0, 60.0, 100.0, 160.0])
R = 0.4
ETA_JET = 1.0
ETA_PART = 2.0
N_BLOCKS = 100
LEVELS = ("hadron", "parton")
BINS = {
    "z": np.geomspace(0.01, 1.0, 13),
    "xi": np.linspace(0.0, 5.0, 11),
    "m": np.linspace(0.0, 30.0, 16),
    "m_pt": np.linspace(0.0, 0.3, 16),
    "n": np.arange(-0.5, 61.0, 3.0),
    "pt_ratio": np.linspace(0.4, 1.4, 21),
    "zg": np.linspace(0.1, 0.5, 9),
    "rg": np.linspace(0.0, 0.4, 9),
}
MEANS = ("m", "m_pt", "n", "pt_ratio")
PARTON_ONLY = ("zg", "rg")
Z_CUT = 0.1
JET_LUND_BINS = (np.linspace(0.9, 5.4, 10), np.linspace(-3.0, 4.2, 10))  # ln(1/Delta), ln(k_t / GeV)
LUND_BINS = (np.linspace(0.0, 7.0, 8), np.linspace(-1.0, 4.0, 11))  # ln(1/x), ln(k_perp / GeV)


def find_jets(fj, jet_def, particles):
    """particles: list of (px, py, pz, e, charged). E-scheme anti-kT jets as (jet, constituent indices)."""
    pseudo = []
    for i, p in enumerate(particles):
        pj = fj.PseudoJet(p[0], p[1], p[2], p[3])
        pj.set_user_index(i)
        pseudo.append(pj)
    return [(j, [c.user_index() for c in j.constituents()]) for j in jet_def(pseudo)
            if j.pt() > PT_BINS[0] and abs(j.eta()) < ETA_JET]


def lund_and_soft_drop(fj, jet):
    """Primary Lund plane [(ln 1/Delta, ln k_t), ...] and (z_g, R_g) or None, from the C/A declustering of a jet."""
    ca = fj.JetDefinition(fj.cambridge_algorithm, fj.JetDefinition.max_allowable_R, fj.E_scheme)
    cs = fj.ClusterSequence(list(jet.constituents()), ca)
    j, plane, groomed = cs.inclusive_jets()[0], [], None
    a, b = fj.PseudoJet(), fj.PseudoJet()
    while cs.has_parents(j, a, b):
        if a.pt() < b.pt():
            a, b = b, a
        delta = a.delta_R(b)
        plane.append((-np.log(max(delta, 1e-9)), np.log(max(b.pt() * delta, 1e-9))))
        z = b.pt() / (a.pt() + b.pt())
        if groomed is None and z > Z_CUT:
            groomed = (z, delta)
        j = fj.PseudoJet(a)
        a, b = fj.PseudoJet(), fj.PseudoJet()
    return plane, groomed


def snapshot_hooks(shells=False, **kw):
    """
    ApeUserHooks that also keeps the final partons of each event, just before hadronization.

    Hadronization must run inside next(): a separate forceHadronLevel() loses the junctions made by colour reconnection
    and fails for ~6% of events with MPI on, with or without any veto.
    """
    import hard_particles
    import pythia

    class SnapshotHooks(pythia.ApeUserHooks):
        partons = ()
        ape_event = None

        def canVetoPartonLevel(self):
            return True

        def doVetoPartonLevel(self, event):
            self.partons = [(p.px(), p.py(), p.pz(), p.e(), True) for p in event
                            if p.isFinal() and abs(p.eta()) < ETA_PART]
            if shells:  # None if there are particles that ape does not know (leptons), as in pythia.scattering
                known = all(p.id() in hard_particles._PARTICLE_SPECIES for p in event)
                self.ape_event = hard_particles.EventRecord(
                    particles=pythia.ape_partons(event, self, self.origin)) if known else None
            return False

    return SnapshotHooks(**kw)


def worker(task):
    arm, c1, mpi, blocks, n_per_block, pthat = task
    import logging
    logging.disable(logging.WARNING)
    import fastjet as fj
    import config
    import parton_evolution
    import pythia

    jet_def = fj.JetDefinition(fj.antikt_algorithm, R, fj.E_scheme)
    settings = dict(ARMS[arm])
    shells = settings.pop("shells", None)
    if shells is not None:
        config.jet.pythia.FSR_TAUF_C1 = c1  # The seam must use the same c1 on both sides
        for k, v in shells.items():
            setattr(config.jet.tauf, k, v)
    rng = np.random.default_rng([1, blocks[0]])
    hooks = snapshot_hooks(y_max=1.5, boost_max=1.5, c1=c1, log=True, shells=shells is not None, **settings)
    py = pythia.make_hard_pythia(hooks, pThatmin=pthat[0], pThatmax=pthat[1], do_shower=True, type="dijet", seed=1)
    py.readString(f"PartonLevel:MPI = {mpi}")
    py.readString(f"HadronLevel:all = {'on' if shells is None else 'off'}")
    py.init()

    n_pt = len(PT_BINS) - 1
    out = {"blocks": np.array(blocks), "njet": np.zeros((len(blocks), 2, n_pt)),
           "lund": np.zeros((len(blocks), len(LUND_BINS[0]) - 1, len(LUND_BINS[1]) - 1)),
           "counts": np.zeros((len(blocks), 6)), "wsum": np.zeros(len(blocks)), "failed": np.zeros(len(blocks)),
           "jet_lund": np.zeros((len(blocks), n_pt, len(JET_LUND_BINS[0]) - 1, len(JET_LUND_BINS[1]) - 1)),
           "shell_stats": np.zeros((len(blocks), 5))}
    for k, e in BINS.items():
        out["h_" + k] = np.zeros((len(blocks), 2, n_pt, len(e) - 1))
    for k in MEANS:
        out["s_" + k] = np.zeros((len(blocks), 2, n_pt))
    out["s_npt"] = np.zeros((len(blocks), 2, n_pt))  # matched jets, the denominator of <pt_ratio>

    for ib, block in enumerate(blocks):
        for i in range(n_per_block):
            # Same seed in every arm: identical hard process, independent of what the shower consumed before
            py.rndm.init(1 + block * n_per_block + i)
            if not py.next() or (shells is not None and hooks.ape_event is None):
                out["failed"][ib] += 1
                continue
            w = py.infoPython().weight()
            if shells is not None:
                event = hooks.ape_event
                event.spawn_child_particles()
                parton_evolution.evolve_event_in_vacuum(event, settings["tau0"], rng)
                final = [p for p in event if p.status > 0]
                hooks.partons = [(p.px, p.py, p.pz, p.E0, True) for p in final
                                 if abs(np.arcsinh(p.pz / max(p.pT, 1e-9))) < ETA_PART]
                out["shell_stats"][ib] += w * np.array([
                    sum(p.ceiling_source == "shell" and p.isg for p in event),
                    sum(p.ceiling_source == "shell" and p.isq for p in event) / 2,
                    sum(p.rad_n0_filled for p in event), sum(p.rad_ceil_cont_active for p in event),
                    sum(p.rad_n_kin_lost for p in event)])
            out["wsum"][ib] += w
            for ik, key in enumerate(("early_gluon", "early_qqbar", "early_photon",
                                      "late_gluon", "late_qqbar", "late_photon")):
                out["counts"][ib, ik] += w * hooks.fsr_counts[key]
            first = next((e for e in hooks.emissions if e["iSys"] == 0 and not e["late"]), None)
            if first is not None:
                h, _, _ = np.histogram2d([np.log(1.0 / first["x"])], [np.log(max(first["kperp"], 1e-9))], LUND_BINS)
                out["lund"][ib] += w * h

            hard = [(p.pT(), p.eta(), p.phi()) for p in py.process if p.isFinal()]
            parts = hooks.partons
            hads = [(p.px(), p.py(), p.pz(), p.e(), p.isCharged()) for p in py.event
                    if p.isFinal() and p.isVisible() and abs(p.eta()) < ETA_PART]

            for il, particles in enumerate((hads, parts)):
                for jet, idx in find_jets(fj, jet_def, particles):
                    pt = jet.pt()
                    ipt = np.searchsorted(PT_BINS, pt, side="right") - 1
                    if ipt >= n_pt:
                        continue
                    out["njet"][ib, il, ipt] += w
                    jp = np.array([jet.px(), jet.py(), jet.pz()])
                    c = np.array([particles[k][:3] for k in idx if particles[k][4]])
                    z = (c @ jp) / (jp @ jp) if len(c) else np.zeros(0)
                    z = z[z > 0.0]
                    m = max(jet.m(), 0.0)
                    values = {"z": z, "xi": np.log(1.0 / z), "m": [m], "m_pt": [m / pt], "n": [len(idx)]}
                    if il == 1:
                        plane, groomed = lund_and_soft_drop(fj, jet)
                        if plane:
                            out["jet_lund"][ib, ipt] += w * np.histogram2d(*np.array(plane).T, JET_LUND_BINS)[0]
                        if groomed is not None:
                            values["zg"], values["rg"] = [groomed[0]], [groomed[1]]
                    match = [hp for hp in hard
                             if np.hypot(hp[1] - jet.eta(), (hp[2] - jet.phi() + np.pi) % (2 * np.pi) - np.pi) < 0.3]
                    if match:
                        values["pt_ratio"] = [pt / max(match)[0]]
                        out["s_npt"][ib, il, ipt] += w
                    for k, v in values.items():
                        out["h_" + k][ib, il, ipt] += w * np.histogram(v, BINS[k])[0]
                        if k in MEANS:
                            out["s_" + k][ib, il, ipt] += w * v[0]
    return out


def path_for(args, arm, c1):
    return os.path.join(args.out, f"{arm}_c1_{c1:g}_mpi_{args.mpi}.npz")


def run(args):
    os.makedirs(args.out, exist_ok=True)
    arms = args.arms.split(",") if args.arms else list(ARMS)
    per_block = max(args.events // N_BLOCKS, 1)
    with ProcessPoolExecutor(args.workers) as ex:
        for arm in arms:
            t0 = time.time()
            chunks = [c.tolist() for c in np.array_split(np.arange(N_BLOCKS), args.workers) if len(c)]
            res = list(ex.map(worker, [(arm, args.c1, args.mpi, c, per_block, (args.pthatmin, args.pthatmax))
                                       for c in chunks]))
            merged = {k: np.concatenate([r[k] for r in res]) for k in res[0]}
            np.savez(path_for(args, arm, args.c1), n_events=per_block * N_BLOCKS, **merged)
            print(f"{arm} (c1 = {args.c1:g}, MPI {args.mpi}): {per_block * N_BLOCKS} events, "
                  f"{int(merged['failed'].sum())} failed, {time.time() - t0:.0f} s", flush=True)


def ratio(num, den):
    with np.errstate(divide="ignore", invalid="ignore"):
        return num / den


def estimates(d, B):
    """Normalized observables for every bootstrap replica. B: (n_rep, N_BLOCKS) block multiplicities."""
    tot = lambda k: np.tensordot(B, d[k], axes=(1, 0))
    nj = tot("njet")
    out = {"njet": ratio(nj, tot("wsum")[:, None, None])}
    for k, e in BINS.items():
        if "h_" + k not in d:  # files from before z_g and R_g were added
            continue
        # m, n, ... are normalized per jet (pt_ratio per matched jet), D(z) and D(xi) are per jet by definition
        out["h_" + k] = ratio(tot("h_" + k), (tot("s_npt") if k == "pt_ratio" else nj)[..., None]) / np.diff(e)
    for k in MEANS:
        out["s_" + k] = ratio(tot("s_" + k), tot("s_npt") if k == "pt_ratio" else nj)
    out["lund"] = ratio(tot("lund"), tot("wsum")[:, None, None])
    out["counts"] = ratio(tot("counts"), tot("wsum")[:, None])
    if "jet_lund" in d:
        out["jet_lund"] = ratio(tot("jet_lund"), nj[:, 1, :, None, None])
        out["shell_stats"] = ratio(tot("shell_stats"), tot("wsum")[:, None])
    return out


def report(args):
    np.seterr(divide="ignore", invalid="ignore")  # empty bins at low statistics
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    rng = np.random.default_rng(1)
    B = np.vstack([np.ones(N_BLOCKS), rng.multinomial(N_BLOCKS, np.full(N_BLOCKS, 1.0 / N_BLOCKS), size=500)])
    files = sorted(f for f in os.listdir(args.out) if f.endswith(f"_mpi_{args.mpi}.npz"))
    if args.arms:
        files = [f for f in files if f.split("_c1_")[0] in ["none"] + args.arms.split(",")]
    data = {f[:-len(f"_mpi_{args.mpi}.npz")]: dict(np.load(os.path.join(args.out, f))) for f in files}
    base_key = next(k for k in data if k.startswith("none_"))
    for k, d in data.items():
        if not np.array_equal(d["blocks"], data[base_key]["blocks"]) or d["n_events"] != data[base_key]["n_events"]:
            raise ValueError(f"{k} was run with other statistics than {base_key}; rerun it.")
    est = {k: estimates(d, B) for k, d in data.items()}
    base = est[base_key]
    order = [base_key] + [k for k in data if k != base_key]

    print(f"\nMPI {args.mpi}, {int(data[base_key]['n_events'])} events per arm, unvetoed arm classified at "
          f"tau0 = {TAU0_REF} fm")
    print("\nFSR emissions per event (hard system + MPI, weighted): gluon / qqbar / photon")
    for k in order:
        c = est[k]["counts"][0]
        print(f"  {k:28s} early {c[0]:6.2f} {c[1]:6.2f} {c[2]:6.3f}   late {c[3]:6.2f} {c[4]:6.2f} {c[5]:6.3f}")

    for il, level in enumerate(LEVELS):
        print(f"\n=== {level}-level jets: ratio to unvetoed (bootstrap error) ===")
        for ipt in range(len(PT_BINS) - 1):
            print(f"  p_T {PT_BINS[ipt]:.0f}-{PT_BINS[ipt + 1]:.0f} GeV; unvetoed: " + ", ".join(
                f"<{m}> = {base['s_' + m][0, il, ipt]:.3f}" for m in MEANS))
            for k in order[1:]:
                if level == "hadron" and k.startswith("shells"):
                    continue
                cells = []
                for name in ("njet",) + tuple("s_" + m for m in MEANS):
                    r = est[k][name][:, il, ipt] / base[name][:, il, ipt]
                    cells.append(f"{name.replace('s_', ''):>8s} {r[0]:.3f}({np.nanstd(r[1:]):.3f})")
                print(f"    {k:26s} " + " ".join(cells))
                r = est[k]["h_z"][:, il, ipt] / base["h_z"][:, il, ipt]
                print(f"    {'':26s} D(z): " + " ".join(f"{a:.2f}" for a in r[0]) +
                      f"   (max err {np.nanmax(np.nanstd(r[1:], axis=0)[:-1]):.2f}, last bin excluded)")
                if level == "parton" and "jet_lund" in est[k] and "jet_lund" in base:
                    for q, name in (("zg", "z_g"), ("rg", "R_g")):
                        r = est[k]["h_" + q][:, il, ipt] / base["h_" + q][:, il, ipt]
                        print(f"    {'':26s} {name}:  " + " ".join(f"{a:.2f}" for a in r[0]) +
                              f"   (max err {np.nanmax(np.nanstd(r[1:], axis=0)):.2f})")
    print("  z bins: " + " ".join(f"{a:.3f}" for a in BINS["z"]))

    ipt = 1
    shown = [k for k in order[1:] if k.startswith("shells") and "jet_lund" in est[k] and "jet_lund" in base]
    if shown:
        print("\nShells, per event (weighted): gluons / q qbar pairs released, N_0 filled, emissions lost to the parton's own "
              "ceiling / to recoil")
        for k in shown:
            print(f"  {k:28s} " + " ".join(f"{a:7.2f}" for a in est[k]["shell_stats"][0]))
        print(f"\nPrimary Lund plane, parton-level jets {PT_BINS[ipt]:.0f}-{PT_BINS[ipt + 1]:.0f} GeV: ratio to unvetoed "
              "(rows: ln k_t from high to low; columns: ln 1/Delta, wide to narrow; '.' = error above 0.2)")
        print("  ln 1/Delta edges: " + " ".join(f"{a:.1f}" for a in JET_LUND_BINS[0]))
        for k in shown:
            r = est[k]["jet_lund"][:, ipt] / base["jet_lund"][:, ipt]
            err = np.nanstd(r[1:], axis=0)
            print(f"  {k}")
            for iy in range(r.shape[2] - 1, -1, -1):
                print(f"    ln k_t {JET_LUND_BINS[1][iy]:5.1f}..{JET_LUND_BINS[1][iy + 1]:4.1f}  " + " ".join(
                    f"{r[0, ix, iy]:5.2f}" if err[ix, iy] < 0.2 else "    ." for ix in range(r.shape[1])))

    # Sudakov check at the reference tau0
    key = next((k for k in data if k.startswith(f"veto_{TAU0_REF}_c1")), None)
    if key:
        a, b = est[key]["lund"], base["lund"]
        tot = a.sum((1, 2)) / b.sum((1, 2))
        diff = a - b
        err = diff[1:].std(0)
        ok = (err > 0) & (b[0] > 1e-3)
        pull = diff[0][ok] / err[ok]
        rel = a[0][ok] / b[0][ok] - 1.0
        print(f"\nSudakov check, first allowed hard-system emission ({key} / unvetoed):")
        print(f"  events with one: {tot[0]:.4f} +- {tot[1:].std():.4f}")
        print(f"  Lund-plane cells: {ok.sum()}, rms pull {np.sqrt(np.mean(pull ** 2)):.2f}, "
              f"rms relative deviation {np.sqrt(np.average(rel ** 2, weights=b[0][ok])):.3f} (emission-weighted)")
        for name, ax, e in (("ln 1/x", 2, LUND_BINS[0]), ("ln k_perp", 1, LUND_BINS[1])):
            r = a.sum(ax) / b.sum(ax)
            print(f"  ratio vs {name:9s}: " + " ".join(f"{u:.3f}({v:.3f})" for u, v in zip(r[0], np.nanstd(r[1:], axis=0))))

    if args.plot:
        plot(args, est, base, order)


def plot(args, est, base, order):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ipt = 1  # 60-100 GeV
    names = {"z": "$z$", "xi": r"$\xi$", "m": "jet mass [GeV]", "m_pt": "$m/p_T$", "n": "constituents",
             "pt_ratio": "$p_T^{jet}/p_T^{parton}$"}
    colors = ["#222222", "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#8C564B"]
    if len(order) > len(colors):
        print(f"Not plotted (more than {len(colors)} arms; choose with --arms): {', '.join(order[len(colors):])}")
    order = order[:len(colors)]
    # The shell arms are parton level only: without other arms to compare, leave the hadron level out
    levels = [il for il, level in enumerate(LEVELS)
              if level == "parton" or any(not arm.startswith("shells") for arm in order[1:])]
    n_rows = len(levels)
    fig, axes = plt.subplots(2 * n_rows, 6, figsize=(21, 1 + 5 * n_rows),
                             gridspec_kw=dict(height_ratios=[2, 1.3] * n_rows))
    for row, il in enumerate(levels):
        level = LEVELS[il]
        for j, (k, label) in enumerate(names.items()):
            top, bot = axes[2 * row, j], axes[2 * row + 1, j]
            e = BINS[k]
            for color, arm in zip(colors, order):
                if level == "hadron" and arm.startswith("shells"):
                    continue
                h = est[arm]["h_" + k][:, il, ipt]
                r = ratio(h, base["h_" + k][:, il, ipt])
                top.stairs(h[0], e, color=color, label=arm, lw=1.4)
                if arm != order[0]:
                    bot.errorbar(0.5 * (e[1:] + e[:-1]), r[0], np.nanstd(r[1:], axis=0), color=color, lw=1.2)
            bot.axhline(1.0, color="k", lw=0.8)
            bot.axhspan(0.95, 1.05, color="0.85", zorder=0)
            bot.set(ylim=(0.0, 2.0), xlabel=label)
            if k == "z":
                top.set_yscale("log")
                top.set_xscale("log")
                bot.set_xscale("log")
            top.set_title(f"{level} level", fontsize=10)
        axes[2 * row, 0].set_ylabel("per jet")
        axes[2 * row + 1, 0].set_ylabel("ratio to unvetoed")
    fig.suptitle(f"pp, jets {PT_BINS[ipt]:.0f}-{PT_BINS[ipt + 1]:.0f} GeV, anti-$k_T$ R = {R}, MPI {args.mpi}; "
                 "band: 5% reference")
    # One legend for the figure, from the parton level: the shell arms have no hadron-level curves
    handles, labels = axes[-2, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.0 - 0.33 / fig.get_figheight()), ncol=len(labels), fontsize=11, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1.0 - 0.55 / fig.get_figheight()))
    fig.savefig(args.plot, dpi=110)
    print(f"wrote {args.plot}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["run", "report"])
    ap.add_argument("--out", required=True, help="directory for the per-arm .npz files")
    ap.add_argument("--arms", default=None, help=f"comma-separated subset of {','.join(ARMS)}")
    ap.add_argument("--events", type=int, default=20000, help="events tried per arm")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--mpi", choices=["on", "off"], default="on")
    ap.add_argument("--c1", type=float, default=1.0, help="emissions form at t_birth + c1 tau_f")
    ap.add_argument("--pthatmin", type=float, default=25.0)
    ap.add_argument("--pthatmax", type=float, default=250.0)
    ap.add_argument("--plot", default=None)
    a = ap.parse_args()
    run(a) if a.action == "run" else report(a)
