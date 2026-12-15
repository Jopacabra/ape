r"""
pp validation of the formation-time veto on Pythia's final-state radiation (docs/HANDOFF_tauf_hybrid.md, section 4).

Vetoed Pythia alone is NOT expected to reproduce unvetoed Pythia. The gap measured here is what the vacuum (N_0) shells
of step 2 must refill. Once they exist, add them as further entries of ARMS (including a c1 scan) and read the closure
from the same ratios. The 5% lines are a reference, not a pass/fail criterion.

Arms share their hard processes: the generator is reseeded for every event, so ratios to the unvetoed arm are
correlated and the block bootstrap resamples the same blocks in both.

Reported per jet p_T bin, at hadron level and for jets built from the final partons:
  D(z), D(xi) of the (charged, at hadron level) constituents, jet mass, m / p_T, constituent multiplicity,
  and p_T(jet) / p_T(matched hard parton).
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
    # Step 2: "shells_0.37" etc. go here (vetoed shower + vacuum shells, scanned in c1).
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
}
MEANS = ("m", "m_pt", "n", "pt_ratio")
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


def snapshot_hooks(**kw):
    """
    ApeUserHooks that also keeps the final partons of each event, just before hadronization.

    Hadronization must run inside next(): a separate forceHadronLevel() loses the junctions made by colour reconnection
    and fails for ~6% of events with MPI on, with or without any veto.
    """
    import pythia

    class SnapshotHooks(pythia.ApeUserHooks):
        partons = ()

        def canVetoPartonLevel(self):
            return True

        def doVetoPartonLevel(self, event):
            self.partons = [(p.px(), p.py(), p.pz(), p.e(), True) for p in event
                            if p.isFinal() and abs(p.eta()) < ETA_PART]
            return False

    return SnapshotHooks(**kw)


def worker(task):
    arm, c1, mpi, blocks, n_per_block, pthat = task
    import logging
    logging.disable(logging.WARNING)
    import fastjet as fj
    import pythia

    jet_def = fj.JetDefinition(fj.antikt_algorithm, R, fj.E_scheme)
    hooks = snapshot_hooks(y_max=1.5, boost_max=1.5, c1=c1, log=True, **ARMS[arm])
    py = pythia.make_hard_pythia(hooks, pThatmin=pthat[0], pThatmax=pthat[1], do_shower=True, type="dijet", seed=1)
    py.readString(f"PartonLevel:MPI = {mpi}")
    py.readString("HadronLevel:all = on")
    py.init()

    n_pt = len(PT_BINS) - 1
    out = {"blocks": np.array(blocks), "njet": np.zeros((len(blocks), 2, n_pt)),
           "lund": np.zeros((len(blocks), len(LUND_BINS[0]) - 1, len(LUND_BINS[1]) - 1)),
           "counts": np.zeros((len(blocks), 6)), "wsum": np.zeros(len(blocks)), "failed": np.zeros(len(blocks))}
    for k, e in BINS.items():
        out["h_" + k] = np.zeros((len(blocks), 2, n_pt, len(e) - 1))
    for k in MEANS:
        out["s_" + k] = np.zeros((len(blocks), 2, n_pt))
    out["s_npt"] = np.zeros((len(blocks), 2, n_pt))  # matched jets, the denominator of <pt_ratio>

    for ib, block in enumerate(blocks):
        for i in range(n_per_block):
            # Same seed in every arm: identical hard process, independent of what the shower consumed before
            py.rndm.init(1 + block * n_per_block + i)
            if not py.next():
                out["failed"][ib] += 1
                continue
            w = py.infoPython().weight()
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
        # m, n, ... are normalized per jet (pt_ratio per matched jet), D(z) and D(xi) are per jet by definition
        out["h_" + k] = ratio(tot("h_" + k), (tot("s_npt") if k == "pt_ratio" else nj)[..., None]) / np.diff(e)
    for k in MEANS:
        out["s_" + k] = ratio(tot("s_" + k), tot("s_npt") if k == "pt_ratio" else nj)
    out["lund"] = ratio(tot("lund"), tot("wsum")[:, None, None])
    out["counts"] = ratio(tot("counts"), tot("wsum")[:, None])
    return out


def report(args):
    np.seterr(divide="ignore", invalid="ignore")  # empty bins at low statistics
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    rng = np.random.default_rng(1)
    B = np.vstack([np.ones(N_BLOCKS), rng.multinomial(N_BLOCKS, np.full(N_BLOCKS, 1.0 / N_BLOCKS), size=500)])
    files = sorted(f for f in os.listdir(args.out) if f.endswith(f"_mpi_{args.mpi}.npz"))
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
                cells = []
                for name in ("njet",) + tuple("s_" + m for m in MEANS):
                    r = est[k][name][:, il, ipt] / base[name][:, il, ipt]
                    cells.append(f"{name.replace('s_', ''):>8s} {r[0]:.3f}({np.nanstd(r[1:]):.3f})")
                print(f"    {k:26s} " + " ".join(cells))
                r = est[k]["h_z"][:, il, ipt] / base["h_z"][:, il, ipt]
                print(f"    {'':26s} D(z): " + " ".join(f"{a:.2f}" for a in r[0]) +
                      f"   (max err {np.nanmax(np.nanstd(r[1:], axis=0)[:-1]):.2f}, last bin excluded)")
    print("  z bins: " + " ".join(f"{a:.3f}" for a in BINS["z"]))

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
    colors = ["#222222", "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
    fig, axes = plt.subplots(4, 6, figsize=(21, 11), gridspec_kw=dict(height_ratios=[2, 1.3, 2, 1.3]))
    for il, level in enumerate(LEVELS):
        for j, (k, label) in enumerate(names.items()):
            top, bot = axes[2 * il, j], axes[2 * il + 1, j]
            e = BINS[k]
            for color, arm in zip(colors, order):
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
        axes[2 * il, 0].set_ylabel("per jet")
        axes[2 * il + 1, 0].set_ylabel("ratio to unvetoed")
    axes[0, 1].legend(fontsize=8)
    fig.suptitle(f"pp, jets {PT_BINS[ipt]:.0f}-{PT_BINS[ipt + 1]:.0f} GeV, anti-$k_T$ R = {R}, MPI {args.mpi}; "
                 "band: 5% reference")
    fig.tight_layout()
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
