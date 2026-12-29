"""
pp at 5.02 TeV against data, at hadron level: jets, charged hadrons and jet fragmentation, for the showers and couplings that ape can have. A diagnostic,
not pass/fail. Results and what they mean: claude_docs/pp_comparison.md.

Usage, from the project root (at most 7 workers, one or two arms at a time to stay under 5 min):
    python tests/validate_pp_data.py run --out DIR --arms shells,glv [--events 5000] [--workers 7]
    python tests/validate_pp_data.py report --out DIR [--arms ...] [--plot FILE.png]

Every arm sees the same hard scatterings: event n has the same seed. The partons go through event_pipeline.py as in the pp reference of production, except
that the hard scattering is not limited to midrapidity, since absolute cross sections need all of it. The hard process is leading order, so its
normalization means little: every arm gets one factor K, from ATLAS jets, which then applies to all of its spectra.
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
TAU0 = 0.37  # [fm] Where the seam is, in arms with Pythia's shower: tau_0 of the hydro events
HADRONIZATIONS = 20
SEED = 20261223

# shower: whether Pythia showers before the seam. two_loop: global_constants.ALPHA_S = "two_loop", alpha_s(M_Z) = 0.118, for all final-state radiation, instead of 0.1365 at one loop.
# It comes with a higher infrared cutoff, TWO_LOOP_PTMIN instead of 0.5 GeV, in Pythia's shower and in N_0 (config.py).
ARMS = {
    "pythia": dict(title="Pythia", plain=True),
    "shells": dict(title="Pythia + shells"),
    "shells_118": dict(title="Pythia + shells, 0.118", two_loop=True),
    "glv": dict(title="shells only", shower=False),
    "glv_118": dict(title="shells only, 0.118", shower=False, two_loop=True),
    # The infrared cutoff of N_0 is an uncertainty of the model. Only for shells alone: Pythia's shower has its own cutoff
    "glv_118_kt1.0": dict(title="shells only, 0.118, cutoff 1.0 GeV", shower=False, two_loop=True, kt_min=1.0),
    "glv_118_kt1.5": dict(title="shells only, 0.118, cutoff 1.5 GeV", shower=False, two_loop=True, kt_min=1.5),
    # Only the partons of the hard process radiate: single-emitter GLV, no cascade
    "glv_118_gen1": dict(title="shells only, 0.118, one generation", shower=False, two_loop=True, rad_gens=1),
    "glv_118_gen1_kt1.5": dict(title="shells only, 0.118, one generation, cutoff 1.5 GeV", shower=False, two_loop=True, rad_gens=1, kt_min=1.5),
    # N_0 in the soft limit, like N_1, and without g -> q qbar
    "glv_118_soft": dict(title="shells only, 0.118, soft", shower=False, two_loop=True, soft=True),
    "glv_118_soft_kt1.5": dict(title="shells only, 0.118, soft, cutoff 1.5 GeV", shower=False, two_loop=True, soft=True, kt_min=1.5),
    "glv_118_no_gqq": dict(title="shells only, 0.118, no g -> q qbar", shower=False, two_loop=True, gtoqq=False),
    "shells_bare": dict(title="Pythia + shells, no ISR, MPI", isr=False, mpi=False),
    # Controls, to find the origin of a difference
    "pythia_ape_had": dict(title="Pythia, hadronized by ape", vacuum=False),
    "pythia_bare": dict(title="Pythia, no ISR, MPI", plain=True, isr=False, mpi=False),
    "shells_cut": dict(title="Pythia + shells, cutoff 0.65 GeV", high_cutoff=True),  # The two-loop arms have another cutoff too: what does that do alone?
    "glv_cut": dict(title="shells only, cutoff 0.65 GeV", shower=False, high_cutoff=True),
}
TWO_LOOP_PTMIN = 0.65  # [GeV]
PLAIN_FACTOR = 4  # Pythia hadronizes only once per event, but is fast: this many times more events


########
# Data #
########
def tables(path):
    """The tables of a HEPData csv file: [(comments, rows as an array)]. Rows with a missing value are left out."""
    out, comments, rows = [], [], []
    with open(os.path.join(ROOT, path)) as f:
        lines = f.read().splitlines()
    for line in lines + [""]:
        if not line.strip():
            if rows:
                out.append((" ".join(comments), np.array(rows)))
            comments, rows = [], []
        elif line.startswith("#"):
            comments.append(line)
        else:
            row = next(csv.reader([line]))
            try:
                rows.append([float(x) for x in row])
            except ValueError:
                comments.append(line)
    return out


def load_data():
    """{name: dict(edges, y, stat, sys)}. Cross sections in nb/GeV per unit of (pseudo)rapidity, D(z) per jet. sys without the luminosity."""
    data = {}

    def add(name, lo, hi, y, stat, sys_, **more):
        assert np.allclose(lo[1:], hi[:-1]), name
        data[name] = dict(edges=np.append(lo, hi[-1]), y=y, stat=stat, sys=sys_, **more)
    t = tables("analysis/HEPData-ins1673184-v1-csv/Table4.csv")[0][1]
    add("atlas_jet_0.4", t[:, 1], t[:, 2], t[:, 3], t[:, 6], t[:, 4])
    for i, R in ((1, 0.2), (3, 0.4), (4, 0.6), (6, 1.0)):
        t = [t for c, t in tables(f"analysis/HEPData-ins1848440-v1-csv/Figure5-{i}.csv") if "Inclusive" in c or "P P --> JET" in c][-1]
        add(f"cms_jet_{R}", t[:, 1], t[:, 2], t[:, 3], t[:, 4], t[:, 6])
    edges = np.array([20.0, 30, 40, 50, 60, 70, 85, 100, 120, 140])
    for c, t in tables("analysis/HEPData-ins2637686-v1-csv/Figure3bbottom.csv"):
        R = float(c.split("R = ")[1].split(",")[0].split()[0])
        if R in (0.2, 0.4, 0.6):
            assert np.allclose(t[:, 0], (edges[1:] + edges[:-1]) / 2)
            add(f"alice_chjet_{R}", edges[:-1], edges[1:], t[:, 1] * 1e6, t[:, 2] * 1e6, t[:, 4] * 1e6)  # mb -> nb
    t = tables("tests/pp_data/CMS_1611.01664_Table7.csv")[0][1]
    t = t[t[:, 1] > 14.0]
    f = 70e6 * 2.0 * np.pi * t[:, 0]  # The yield is the cross section / 70 mb, and E d^3N/dp^3
    add("cms_hadron", t[:, 1], t[:, 2], t[:, 3] * f, t[:, 4] * f, t[:, 6] * f)
    for i, pt in ((0, (126, 158)), (4, (158, 200)), (8, (200, 251)), (12, (251, 316))):
        t = next(t for c, t in tables(f"tests/pp_data/ATLAS_1805.05424_Table{i}.csv") if "Centrality,,,pp" in c)
        add(f"atlas_Dz_{pt[0]}", t[:, 1], t[:, 2], t[:, 3], t[:, 4], np.maximum(t[:, 6], -t[:, 7]), jet_pt=pt)
    return data


##############
# Generation #
##############
def arm_config(arm):
    a = ARMS[arm]
    with open(os.path.join(ROOT, "coupling_fit", "ape_config.yml")) as f:
        cfg = yaml.safe_load(f)
    cfg["jet"]["pythia"].update(PTHATMIN=20, PTHATMAX=600, RAP_MAX=3.0, BOOST_MAX=3.0, SHOWER=a.get("shower", True), ISR=a.get("isr", True),
                                MPI=a.get("mpi", True), FSR_TAUF_VETO=a.get("vacuum", True))
    cfg["jet"]["tauf"]["VACUUM"] = a.get("vacuum", True)
    cfg["jet"]["tauf"]["N0_SOFT"], cfg["jet"]["tauf"]["N0_GTOQQ"] = a.get("soft", False), a.get("gtoqq", True)
    cfg["jet"]["RAD_GENS"] = a.get("rad_gens")
    cfg["jet"]["tauf"]["N0_KT_MIN"] = a.get("kt_min", TWO_LOOP_PTMIN if a.get("two_loop") or a.get("high_cutoff") else 0.5)
    cfg["global_constants"]["ALPHA_S"] = "two_loop" if a.get("two_loop") else "one_loop"
    return cfg


def worker(arm, first, n, path):
    import logging
    a = ARMS[arm]
    import config
    import cross_section
    import event_pipeline
    import fastjet
    import pythia
    data = load_data()

    class Counter(logging.Handler):
        n, last = 0, ""

        def emit(self, record):
            self.n, self.last = self.n + 1, record.getMessage()[:300]
    errors = Counter(level=logging.ERROR)
    logging.getLogger().handlers = [errors]
    logging.getLogger().setLevel(logging.ERROR)

    if a.get("high_cutoff"):  # With two loops, make_hard_pythia does it
        make = pythia.make_hard_pythia

        def changed(*args, **kwargs):
            py = make(*args, **kwargs)
            py.readString(f"TimeShower:pTmin = {TWO_LOOP_PTMIN}")
            return py
        pythia.make_hard_pythia = changed
    stable = ("ParticleDecays:limitTau0 = on", "ParticleDecays:tau0Max = 10")  # K0_S, Lambda, ... are stable, as in the data
    if a.get("plain"):
        cfg = config.jet.pythia
        hooks = pythia.ApeUserHooks(y_max=cfg.RAP_MAX, boost_max=cfg.BOOST_MAX, fsr_mode=None)
        py = pythia.make_hard_pythia(hooks, seed=1)
        for s in ("HadronLevel:all = on", *stable):
            py.readString(s)
        py.init()
    else:
        hadronizer = pythia._initialized_hadronizer(True)
        for s in stable:
            hadronizer.readString(s)
        hadronizer.init()

    class Vacuum:
        tau0 = TAU0

    def events(i):
        """(hadronized events of hard event i, weight)"""
        seed = SEED + i
        if a.get("plain"):
            py.rndm.init(seed)
            ok = py.next()
            return ([py.event] if ok else []), py.infoPython().weight()
        record, w = event_pipeline.make_hard_event(Vacuum, pythia_seed=seed, vary_point=False, restart_rng=np.random.default_rng([SEED, i]))
        record = event_pipeline.pp_reference(record, TAU0, np.random.default_rng([SEED, i, 1]))
        return event_pipeline.hadronize_repeated(record, HADRONIZATIONS, seed=seed), w

    out = {k: np.zeros((n, len(d["edges"]) - 1), dtype=np.float32) for k, d in data.items()}
    n_jets = {k: np.zeros(n, dtype=np.float32) for k, d in data.items() if "jet_pt" in d}
    weight, n_ok = np.zeros(n), np.zeros(n, dtype=int)
    definition = {R: fastjet.JetDefinition(fastjet.antikt_algorithm, R) for R in (0.2, 0.4, 0.6, 1.0)}

    def fill(row, event):
        full, charged, hadrons = [], [], []
        for p in event:
            if not p.isFinal():
                continue
            pt, eta = p.pT(), p.eta()
            if p.isVisible() and abs(eta) < 5.0:
                four = fastjet.PseudoJet(p.px(), p.py(), p.pz(), p.e())
                full.append(four)
            if p.isCharged() and abs(eta) < 2.6:
                hadrons.append((pt, eta, p.phi(), p.y()))
                if pt > 0.15 and abs(eta) < 0.9:
                    charged.append(fastjet.PseudoJet(p.px(), p.py(), p.pz(), p.e()))
        h = np.array(hadrons).reshape(-1, 4)
        count = lambda k, x: np.add.at(out[k], row, np.histogram(x, data[k]["edges"])[0])  # noqa: E731
        count("cms_hadron", h[np.abs(h[:, 1]) < 1.0, 0])
        for R, d in definition.items():
            sequence = fastjet.ClusterSequence(full, d)
            jets = [(j.pt(), j.rap(), j.eta(), j.phi_std()) for j in sequence.inclusive_jets(40.0)]
            jets = np.array(jets).reshape(-1, 4)
            count(f"cms_jet_{R}", jets[np.abs(jets[:, 2]) < 2.0, 0])
            if R == 0.4:
                count("atlas_jet_0.4", jets[np.abs(jets[:, 1]) < 2.8, 0])
                for k in n_jets:
                    lo, hi = data[k]["jet_pt"]
                    for j in jets[(jets[:, 0] > lo) & (jets[:, 0] < hi) & (np.abs(jets[:, 1]) < 2.1)]:
                        n_jets[k][row] += 1
                        dr = np.hypot(h[:, 3] - j[1], (h[:, 2] - j[3] + np.pi) % (2.0 * np.pi) - np.pi)
                        near = (dr < 0.4) & (h[:, 0] > 1.0)
                        count(k, h[near, 0] * np.cos(dr[near]) / j[0])
            if R < 1.0:
                sequence = fastjet.ClusterSequence(charged, d)
                count(f"alice_chjet_{R}", [j.pt() for j in sequence.inclusive_jets(20.0) if abs(j.eta()) < 0.9 - R])
    for row in range(n):
        hadronized, weight[row] = events(first + row)
        for event in hadronized:
            n_ok[row] += 1
            fill(row, event)
        if n_ok[row]:
            for counts in (*out.values(), *n_jets.values()):
                counts[row] /= n_ok[row]
    # [nb] Of the hard process alone, to 1% per worker. The few events left out because of heavy quarks from Pythia's shower and MPI stay in it: K absorbs that.
    # Plain Pythia leaves out none.
    result = cross_section.measure(0.01, SEED + first, do_shower=False)
    sigma = 1e6 * result["sigma_accepted_mb" if a.get("plain") else "sigma_mb"]
    np.savez(path, weight=weight, n_ok=n_ok, sigma=sigma, n_errors=errors.n, last_error=errors.last, **out,
             **{f"{k}/n_jets": v for k, v in n_jets.items()})


def run(args):
    if args.workers > 7:
        raise SystemExit("At most 7 workers (CLAUDE.md).")
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    git = lambda *a: subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    for arm in args.arms or list(ARMS):
        t0, directory = time.time(), os.path.join(args.out, arm)
        os.makedirs(directory, exist_ok=True)
        for old in os.listdir(directory):
            if old.startswith("events_") and old.endswith(".npz"):
                os.remove(os.path.join(directory, old))  # this arm's earlier results
        with open(os.path.join(directory, "config.yml"), "w") as f:
            yaml.safe_dump(arm_config(arm), f, sort_keys=False)
        with open(os.path.join(directory, "code.txt"), "w") as f:
            f.write(f"{git('rev-parse', 'HEAD')}\n{git('status', '--short', '-uno')}\n")
        n = args.events * (PLAIN_FACTOR if ARMS[arm].get("plain") else 1)
        edges = np.linspace(0, n, args.workers + 1).astype(int)

        def call(i):
            command = [sys.executable, os.path.abspath(__file__), "_worker", arm, str(edges[i]), str(edges[i + 1] - edges[i]),
                       os.path.join(directory, f"events_{i:02d}.npz")]
            return subprocess.run(command, cwd=ROOT, env=dict(env, APE_CONFIG=os.path.join(directory, "config.yml")), capture_output=True, text=True,
                                  timeout=1200)
        with ThreadPoolExecutor(args.workers) as pool:
            results = list(pool.map(call, range(args.workers)))
        for r in results:
            if r.returncode:
                raise SystemExit(f"{arm} FAILED:\n{r.stderr[-2000:]}")
        d = load_arm(args.out, arm)
        print(f"{arm}: {n} events in {time.time() - t0:.0f} s, not hadronized: {(d['n_ok'] == 0).mean():.3f}, logged errors: {d['n_errors']} "
              f"{d['last_error']}", flush=True)


##########
# Report #
##########
def load_arm(out, arm):
    directory = os.path.join(out, arm)
    chunks = [dict(np.load(os.path.join(directory, f))) for f in sorted(os.listdir(directory)) if f.startswith("events_") and f.endswith(".npz")]
    d = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0] if np.ndim(chunks[0][k])}
    # Every worker has its own estimate of the cross section
    d["sigma"] = np.average([c["sigma"] for c in chunks], weights=[len(c["weight"]) for c in chunks])
    d["n_errors"] = sum(int(c["n_errors"]) for c in chunks)
    d["last_error"] = next((str(c["last_error"]) for c in chunks if c["n_errors"]), "")
    return d


def acceptance(name):
    """Width in (pseudo)rapidity"""
    if name.startswith("alice"):
        return 2.0 * (0.9 - float(name.split("_")[-1]))
    return {"atlas_jet_0.4": 5.6, "cms_hadron": 2.0}.get(name, 4.0)


def estimates(d, data, n_replicas=300):
    """{name: array (1 + replicas, bins)}: cross sections and D(z), the first without resampling, the others with resampled events."""
    rng = np.random.default_rng(1)
    ok = d["n_ok"] > 0  # Events that could not be hadronized: left out
    w = d["weight"][ok]
    n = len(w)
    B = np.vstack([np.ones(n), rng.poisson(1.0, (n_replicas, n))]) * w
    norm = B.sum(axis=1)[:, None]
    out = {}
    for k, x in data.items():
        total = B @ d[k][ok]
        if "jet_pt" in x:
            total = total / (B @ d[f"{k}/n_jets"][ok])[:, None]
        else:
            total = total / norm * d["sigma"] / acceptance(k)
        out[k] = total / np.diff(x["edges"])
    return out


K_RANGE = (79.0, 400.0)  # [GeV] ATLAS jets that set K


def ratios(e, data):
    """Model / data, spectra divided by K. Returns ({name: (1 + replicas, bins)}, K per replica)."""
    x = data["atlas_jet_0.4"]
    use = (x["edges"][:-1] >= K_RANGE[0]) & (x["edges"][1:] <= K_RANGE[1])
    r = {k: e[k] / data[k]["y"] for k in e}
    K = np.exp(np.log(r["atlas_jet_0.4"][:, use]).mean(axis=1))
    return {k: (v if "Dz" in k else v / K[:, None]) for k, v in r.items()}, K


LABELS = {"atlas_jet_0.4": "ATLAS jets R = 0.4", "cms_hadron": "CMS charged hadrons", "atlas_Dz_126": "ATLAS D(z), 126 - 158 GeV",
          "alice_chjet_0.2": "ALICE charged jets R = 0.2", "alice_chjet_0.4": "ALICE charged jets R = 0.4", "alice_chjet_0.6": "ALICE charged jets R = 0.6",
          "cms_jet_0.2": "CMS jets R = 0.2", "cms_jet_0.4": "CMS jets R = 0.4", "cms_jet_0.6": "CMS jets R = 0.6", "cms_jet_1.0": "CMS jets R = 1.0",
          "atlas_Dz_158": "ATLAS D(z), 158 - 200 GeV", "atlas_Dz_200": "ATLAS D(z), 200 - 251 GeV", "atlas_Dz_251": "ATLAS D(z), 251 - 316 GeV"}


def report(args):
    np.seterr(divide="ignore", invalid="ignore")
    data = load_data()
    arms = args.arms or [a for a in ARMS if os.path.isdir(os.path.join(args.out, a))]
    results = {arm: ratios(estimates(load_arm(args.out, arm), data), data) for arm in arms}
    print("K (data / model is 1 / K):", ", ".join(f"{a} {K[0]:.2f}+-{K.std():.2f}" for a, (_, K) in results.items()))
    for name, x in data.items():
        print(f"\n{LABELS[name]}: model / data" + ("" if "Dz" in name else " / K") + "\n" + " " * 16
              + " ".join(f"{v:>11.4g}" for v in x["edges"][:-1]))
        print(f"{'data, rel. err.':16s}" + " ".join(f"{v:11.2f}" for v in np.hypot(x["stat"], x["sys"]) / x["y"]))
        for arm, (r, _) in results.items():
            print(f"{arm:16s}" + " ".join(f"{m:6.2f}({s:.2f})" for m, s in zip(r[name][0], np.nanstd(r[name][1:], axis=0))))
    print("\nSummary: mean of the bins, all with the same weight (the simulation's own errors would favour bins that fluctuate down)")
    print(" " * 16 + "hadrons / jets, 24 - 165 GeV   D(z < 0.03)   D(z > 0.2), 126 - 316 GeV jets")
    for arm, (r, _) in results.items():
        cells = []
        for names, lo, hi in ((["cms_hadron"], 24.0, 165.0), ([k for k in data if "Dz" in k], 0.0, 0.032), ([k for k in data if "Dz" in k], 0.199, 0.64)):
            parts = []
            for k in names:
                e = data[k]["edges"]
                use = (e[:-1] >= lo) & (e[1:] <= hi)
                parts.append(r[k][:, use])
            m = np.hstack(parts).mean(axis=1)
            cells.append(f"{m[0]:.2f} +- {m[1:].std():.2f}")
        print(f"{arm:16s}" + "          ".join(cells))
    if args.plot:
        plot(args.plot, data, results)


def plot(path, data, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, name in zip(axes.flat, ("atlas_jet_0.4", "cms_hadron", "atlas_Dz_126", "alice_chjet_0.2", "alice_chjet_0.4", "alice_chjet_0.6")):
        x = data[name]
        error = np.hypot(x["stat"], x["sys"]) / x["y"]
        ax.fill_between(np.repeat(x["edges"], 2)[1:-1], np.repeat(1 - error, 2), np.repeat(1 + error, 2), color="0.85", label="data")
        ax.axhline(1.0, color="0.5", lw=0.8)
        centre = np.sqrt(np.maximum(x["edges"][1:] * x["edges"][:-1], 1e-9))
        for i, (arm, (r, _)) in enumerate(results.items()):
            ax.errorbar(centre * 1.012 ** (i - len(results) / 2), r[name][0], np.nanstd(r[name][1:], axis=0), fmt="o-", ms=3.5, lw=1.2, label=ARMS[arm]["title"])
        ax.set(xscale="log", ylim=(0.4, 1.8), title=LABELS[name], ylabel="model / data" + ("" if "Dz" in name else " / K"),
               xlabel="z" if "Dz" in name else r"$p_T$ [GeV]")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        worker(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
        raise SystemExit
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "report"])
    parser.add_argument("--out", required=True, type=os.path.abspath)
    parser.add_argument("--arms", type=lambda s: s.split(","), help=", ".join(ARMS))
    parser.add_argument("--events", type=int, default=5000)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--plot")
    a = parser.parse_args()
    run(a) if a.command == "run" else report(a)
