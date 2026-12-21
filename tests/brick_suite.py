r"""
How far is the shower from GLV? Runs the production pipeline (event_pipeline.py) in a brick with any set of effects switched on, and
compares the emissions with the analytic results of brick_reference.py. This measures physics, not code: beyond a fixed emitter the
analytic result is not expected to hold, and the report shows by how much each effect departs from it.

An arm is a config file: tests/brick_configs/base.yml plus the overrides in <arm>.yml. Every arm runs in its own processes through
APE_CONFIG, and its full config is kept with the results. Its "suite" block, which the model does not read:
    SOURCE  "gun": one parton PID with energy E [GeV] along +x, from the centre of the brick
    EVENTS  number of events
    CHECK   the arm has a complete analytic result: the tolerance below applies. Otherwise departures are reported, not judged
    TITLE   for the figures

Usage, from the project root:
    python tests/brick_suite.py list
    python tests/brick_suite.py run --arms n1_fixed,n1 [--events N] [--workers 7] [--out DIR]
    python tests/brick_suite.py run --arms n1 --set jet.COL_MODEL=flow_sampled_exact --set mode.BRICK.T=0.4 --as my_arm
    python tests/brick_suite.py reference --arms n1_fixed,n1    # only the analytic results again, after a change of brick_reference.py
    python tests/brick_suite.py report --arms n1_fixed,n1 [--plot FILE.png] [--out DIR]
The report overlays up to 4 arms. The reference curve is that of the first one.

What is compared: the gluons emitted by the original parton, in its own shells (k_perp, omega). k_perp is relative to its direction at the
emission as the shower used it. An emission that came earlier but was released later turns the emitter afterwards: the report says how many
gluons that moves to another k_perp shell. In the budgets, rejected emissions include g -> q qbar, which the analytic number does not: it can be exceeded by a few tenths.
"""
import argparse
import copy
import glob
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, HERE]
CONFIGS = os.path.join(HERE, "brick_configs")
DEFAULT_OUT = os.path.join(ROOT, "results", "brick_suite")

# Tolerance for arms with CHECK, beyond 3 statistical standard deviations. The totals include the error of the shell grid (3%).
TOL_TOTAL, TOL_SHELL = 0.05, 0.10
POPULATED = 0.05  # shells with more than this fraction of the largest one
P_EDGES = np.concatenate([[0.0], np.geomspace(0.4, 40.0, 24)])  # [GeV] p_perp of the elastic arms


###########
# Configs #
###########
def merge(base, overrides):
    out = copy.deepcopy(base)
    for key, value in (overrides or {}).items():
        out[key] = merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else copy.deepcopy(value)
    return out


def set_option(cfg, assignment):
    """'jet.tauf.RECOIL=False'. The option has to exist in base.yml: a typo would otherwise change nothing."""
    path, _, value = assignment.partition("=")
    *parents, key = path.split(".")
    for name in parents:
        cfg = cfg[name]
    if key not in cfg:
        raise SystemExit(f"Unknown option {path}.")
    cfg[key] = yaml.safe_load(value)


def unknown_options(base, overrides, path=""):
    for key, value in (overrides or {}).items():
        if key not in base:
            yield path + key
        elif isinstance(value, dict):
            yield from unknown_options(base[key], value, f"{path}{key}.")


def arm_config(arm, options=()):
    with open(os.path.join(CONFIGS, "base.yml")) as f:
        base = yaml.safe_load(f)
    with open(os.path.join(CONFIGS, arm + ".yml")) as f:
        overrides = yaml.safe_load(f)
    unknown = list(unknown_options(base, overrides))
    if unknown:
        raise SystemExit(f"{arm}.yml: not in base.yml: {', '.join(unknown)}")
    cfg = merge(base, overrides)
    for option in options:
        set_option(cfg, option)
    return cfg


def all_arms():
    return sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(CONFIGS, "*.yml")) if not p.endswith("base.yml"))


##########
# Worker #
##########
def transverse(k, axis):
    axis = axis / np.linalg.norm(axis)
    return float(np.linalg.norm(k - (k @ axis) * axis))


def record_directions(directions):
    """
    Note the emitter's momentum just before each of its emissions: directions[emission time] = [as the shower used it, with the recoil
    of what was emitted earlier but released later]. particle.history does not have the second.
    """
    import config
    import plasma_interaction as pi
    recoil = pi.ShellAccumulator._recoil

    def recording(self, particle, t, change):
        if config.jet.tauf.RECOIL:
            for time, momenta in directions.items():
                if time > t:
                    momenta[1] = change(momenta[1])
        x, p = self.path.at(t)
        directions[x[0]] = [np.array(p, dtype=float), np.array(p, dtype=float)]
        return recoil(self, particle, t, change)
    pi.ShellAccumulator._recoil = recording


def worker(events, first_event, out_path):
    """Run events of the arm that APE_CONFIG names, and save every emission and the final partons."""
    import logging
    errors = []

    class Collect(logging.Handler):
        def emit(self, record):
            errors.append(record.getMessage()[:300])
    logging.getLogger().addHandler(Collect(level=logging.ERROR))  # evolve_particle logs its errors instead of raising them
    logging.getLogger().setLevel(logging.ERROR)

    import config
    import event_pipeline
    import hard_particles
    import media
    import parton_evolution
    import utilities

    with open(os.environ["APE_CONFIG"]) as f:
        suite = yaml.safe_load(f)["suite"]
    if suite["SOURCE"] != "gun":
        raise NotImplementedError(f"SOURCE {suite['SOURCE']}")
    if config.mode.BRICK.U:
        raise NotImplementedError("The k_perp of the emissions assumes a fluid at rest.")
    medium = media.make_medium(config.mode.EVENT)
    directions = {}
    record_directions(directions)

    def gun():
        E, pid = float(suite["E"]), int(suite["PID"])
        header = hard_particles.Particle(id=90, px=0.0, py=0.0, pz=0.0, t=config.jet.TAU_PROD, col=0, acol=0, tag=0, status=-11)
        parton = hard_particles.Particle(id=pid, px=E, py=0.0, pz=0.0, t=config.jet.TAU_PROD, col=101 if pid > 0 else 0,
                                         acol=102 if pid == 21 or pid < 0 else 0, tag=1, status=23)
        return hard_particles.EventRecord(particles=[header, parton])

    emissions, finals, guns = [], [], []
    stages = {0: "medium", 1: "vacuum"} if config.jet.tauf.VACUUM else {0: "medium"}
    for event in range(first_event, first_event + events):
        for stage in stages:
            rng = np.random.default_rng(np.random.SeedSequence([config.mode.SEED, event, stage]))
            utilities.rng.bit_generator.state = rng.bit_generator.state  # for the colors of emissions
            record = gun()

            def evolve_round(partons):
                for parton in partons:
                    directions.clear()
                    start, generation, tag = parton.p3, parton.generation, parton.tag
                    if stage == 0:
                        parton, momenta, coords = event_pipeline.evolve_parton(parton, medium, rng)
                    else:  # what event_pipeline.pp_reference does
                        momenta, coords = parton_evolution.evolve_in_vacuum(parton, medium.tau0, rng)
                    info = parton.emission_info or [{}] * len(momenta)
                    for k, x, i in zip(momenta, coords, info):
                        # A g -> q qbar has no recoil. Its quarks are not compared, their k_perp is relative to the direction at birth
                        axis, final_axis = directions[x[0]] if i.get("id", 21) == 21 else (start, start)
                        emissions.append((event, stage, generation + 1, tag == 2, i.get("id", 21), i.get("vacuum", False), i.get("first", True),
                                          np.linalg.norm(start), np.linalg.norm(k), transverse(k, axis), transverse(k, final_axis), *k, *(axis / np.linalg.norm(axis)), x[0]))
                    if tag == 2:  # the live copy of the gun's parton
                        guns.append((event, stage, *parton.p3, any(i.get("id", 21) != 21 for i in info), parton.rad_N_released + parton.rad_N_exit,
                                     parton.rad_neg_clipped + parton.rad_neg_exit, parton.rad_n_kin_lost, parton.rad_ceil_cont_active,
                                     parton.rad_n_after_split))
                    yield parton, momenta, coords
            event_pipeline.evolve_in_medium(record, medium, rng, evolve_round=evolve_round)
            finals += [(event, stage, p.id, p.generation, p.px, p.py, p.pz, p.px_0, p.py_0, p.pz_0) for p in record.particles if p.status > 0]
            if errors:
                raise SystemExit(f"Event {event}: {errors[0]}")
    names = {"emissions": "event stage generation from_gun id vacuum first E_birth omega k_perp k_perp_final kx ky kz nx ny nz t",
             "guns": "event stage px py pz split N_expected N_negative n_kin_lost n_ceiling n_after_split",
             "finals": "event stage id generation px py pz px_0 py_0 pz_0"}
    arrays = {}
    for table, rows in (("emissions", emissions), ("guns", guns), ("finals", finals)):
        columns = names[table].split()
        data = np.array(rows, dtype=float).reshape(-1, len(columns))
        arrays.update({f"{table}/{c}": data[:, i] for i, c in enumerate(columns)})
    np.savez_compressed(out_path, events=events, **arrays)


def reference(out_path):
    """The analytic results for the arm that APE_CONFIG names."""
    import logging
    logging.disable(logging.WARNING)
    import brick_reference
    import config
    import hard_particles
    import media
    import parton_evolution
    import plasma_interaction as pi
    with open(os.environ["APE_CONFIG"]) as f:
        suite = yaml.safe_load(f)["suite"]
    medium = media.make_medium(config.mode.EVENT)
    E, pid = float(suite["E"]), int(suite["PID"])
    probe = hard_particles.Particle(id=pid, px=E, py=0.0, pz=0.0, t=config.jet.TAU_PROD, col=101, acol=102, tag=0, status=23)
    shells = pi.ShellAccumulator(probe)
    radiation, scattering = config.jet.RAD_MODEL, config.jet.COL_MODEL
    config.jet.RAD_MODEL = config.jet.COL_MODEL = "None"
    parton_evolution.evolve_particle(probe, medium)  # Straight through the medium
    steps = brick_reference.temperature_steps(probe.history, medium)
    out = {"k_edges": shells.k_edges, "w_edges": shells.w_edges, "steps": np.array(steps)}
    if radiation != "None":
        out["n1"] = brick_reference.n1(shells.k_edges, shells.w_edges, E, pid, steps)
        out["n0"] = np.zeros_like(out["n1"])
        if config.jet.tauf.VACUUM:
            if config.jet.pythia.SHOWER:
                raise NotImplementedError("The reference for N_0 has no seam with Pythia yet.")
            out["n0"] = brick_reference.n0(shells.k_edges, shells.w_edges, E, pid, config.jet.tauf.N0_KT_MIN)
    if scattering != "None":
        out["p_perp"], out["mean_p2"], out["n_scatterings"] = brick_reference.elastic(P_EDGES, E, pid, steps)
    np.savez_compressed(out_path, **out)


#######
# Run #
#######
def run(args):
    if args.workers > 7:
        raise SystemExit("At most 7 workers (CLAUDE.md).")
    if args.command == "reference":
        args.name, args.set = None, []
    if args.name and len(args.arms) != 1:
        raise SystemExit("--as needs exactly one arm.")
    if args.set and not args.name:
        raise SystemExit("--set needs --as: the results of an arm belong to its config file.")
    jobs = []
    for arm in args.arms:
        if args.command == "reference":
            directory = os.path.join(args.out, arm)
            jobs.append((os.path.join(directory, "config.yml"), ["_reference", os.path.join(directory, "reference.npz")]))
            continue
        cfg = arm_config(arm, args.set)
        if args.events:
            cfg["suite"]["EVENTS"] = args.events
        directory = os.path.join(args.out, args.name or arm)
        os.makedirs(directory, exist_ok=True)
        for old in glob.glob(os.path.join(directory, "events_*.npz")) + glob.glob(os.path.join(directory, "reference.npz")):
            os.remove(old)  # This arm's earlier results
        path = os.path.join(directory, "config.yml")
        with open(path, "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        with open(os.path.join(directory, "code.json"), "w") as f:
            git = lambda *a: subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
            json.dump({"commit": git("rev-parse", "HEAD"), "changed": git("status", "--short", "-uno")}, f)
        n = cfg["suite"]["EVENTS"]
        edges = np.linspace(0, n, args.workers + 1).astype(int)
        jobs.append((path, ["_reference", os.path.join(directory, "reference.npz")]))
        jobs += [(path, ["_worker", str(b - a), str(a), os.path.join(directory, f"events_{i:02d}.npz")])
                 for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])) if b > a]

    def call(job):
        path, command = job
        env = dict(os.environ, APE_CONFIG=path, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        done = subprocess.run([sys.executable, os.path.abspath(__file__), *command], cwd=ROOT, env=env, capture_output=True, text=True)
        return path, done.returncode, done.stderr.strip()[-1500:]
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        failed = [r for r in pool.map(call, jobs) if r[1]]
    for path, _, message in failed:
        print(f"FAILED {path}:\n{message}\n")
    print(f"{len(jobs) - len(failed)} of {len(jobs)} jobs done in {time.time() - t0:.0f} s. Results: {args.out}")
    if failed:
        raise SystemExit(1)


##########
# Report #
##########
class Arm:
    def __init__(self, out, name):
        directory = os.path.join(out, name)
        with open(os.path.join(directory, "config.yml")) as f:
            self.cfg = yaml.safe_load(f)
        self.name, self.title = name, self.cfg["suite"]["TITLE"] or name
        self.ref = dict(np.load(os.path.join(directory, "reference.npz")))
        chunks = [dict(np.load(p)) for p in sorted(glob.glob(os.path.join(directory, "events_*.npz")))]
        self.n = int(sum(c["events"] for c in chunks))
        if self.n != self.cfg["suite"]["EVENTS"]:
            raise SystemExit(f"{name}: {self.n} of {self.cfg['suite']['EVENTS']} events. Run it again.")
        self.data = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0] if k != "events"}
        self.E, self.radiates = float(self.cfg["suite"]["E"]), "n1" in self.ref
        self.k_edges, self.w_edges = self.ref["k_edges"], self.ref["w_edges"]

    def table(self, name, stage=0):
        rows = self.data[f"{name}/stage"] == stage
        return {k.split("/")[1]: v[rows] for k, v in self.data.items() if k.startswith(name + "/")}

    def spectrum(self, stage=0):
        """Gluons from the gun's parton, per event: (number, error) per (k_perp, omega) shell, and the same for both marginals."""
        e = self.table("emissions", stage)
        use = (e["from_gun"] == 1) & (e["id"] == 21)
        counts, _ = np.histogramdd((e["event"][use], e["k_perp"][use], e["omega"][use]),
                                   bins=[np.arange(self.n + 1) - 0.5, self.k_edges, self.w_edges])
        mean = lambda c: (c.mean(axis=0), c.std(axis=0, ddof=1) / np.sqrt(self.n))  # noqa: E731
        return {"shells": mean(counts), "omega": mean(counts.sum(axis=1)), "k_perp": mean(counts.sum(axis=2)),
                "N": mean(counts.sum(axis=(1, 2))), "energy": mean(np.bincount(e["event"][use].astype(int), e["omega"][use], self.n))}

    def budget(self, stage=0):
        """
        Gluons per event from the gun's parton if it did not end in g -> q qbar: emitted, cut off by the ceiling, rejected by kinematics,
        and the error of the sum. Independent emission: the sum is the analytic number. Also the fraction of such events.
        """
        g, e = self.table("guns", stage), self.table("emissions", stage)
        use = (e["from_gun"] == 1) & (e["id"] == 21)
        emitted = np.bincount(e["event"][use].astype(int), minlength=self.n)[g["event"].astype(int)]
        whole = g["split"] == 0
        parts = np.array([emitted, g["n_ceiling"], g["n_kin_lost"]])[:, whole]
        return parts.mean(axis=1), parts.sum(axis=0).std() / np.sqrt(whole.sum()), whole.mean()

    def kicked(self):
        """
        Emitted gluons that elastic scattering moves to another k_perp shell, per event, for vacuum and medium-induced ones: k_perp
        before and after, both relative to the emitter's direction at the emission. Needs RAD_GENS 1 (no recoil after the emission).
        """
        e, f = self.table("emissions"), self.table("finals")
        use = (e["from_gun"] == 1) & (e["id"] == 21)
        final = {(ev, *k): p for ev, k, p in zip(f["event"], np.stack([f["px_0"], f["py_0"], f["pz_0"]], 1).tolist(), np.stack([f["px"], f["py"], f["pz"]], 1))}
        after = np.array([final[ev, *k] for ev, k in zip(e["event"][use], np.stack([e["kx"], e["ky"], e["kz"]], 1)[use].tolist())])
        axis = np.stack([e["nx"], e["ny"], e["nz"]], 1)[use]
        along = (after * axis).sum(axis=1)
        k_after = np.sqrt(np.maximum((after ** 2).sum(axis=1) - along ** 2, 0.0))
        shell = lambda k: np.searchsorted(self.k_edges, k)  # noqa: E731
        moved, vacuum = shell(k_after) != shell(e["k_perp"][use]), e["vacuum"][use] == 1
        return {name: ((moved & kind).sum() / self.n, kind.sum() / self.n) for name, kind in (("vacuum", vacuum), ("medium-induced", ~vacuum))}

    def expected(self):
        """The signed analytic spectrum: N_1, or N_0 + N_1 with vacuum radiation."""
        return self.ref["n1"] + self.ref["n0"]

    def energy_of(self, spectrum):
        """[GeV] With the mean omega of a shell for dN/dln(omega) = const., as the shower samples it."""
        return float((spectrum * np.diff(self.w_edges) / np.diff(np.log(self.w_edges))).sum())


def report_arm(arm):
    print(f"\n=== {arm.name}: {arm.title} ({arm.n} events, {arm.E:.0f} GeV, pid {arm.cfg['suite']['PID']}) ===")
    steps, ok = arm.ref["steps"], True
    print(f"    medium from z = {steps[0][0]:.2f} to {steps[-1][1]:.2f} fm, T = {steps[:, 2].min():.3f} - {steps[:, 2].max():.3f} GeV")
    judged = arm.cfg["suite"]["CHECK"]
    guns = arm.table("guns")
    if arm.radiates:
        s, expected = arm.spectrum(), arm.expected()
        positive = np.clip(expected, 0.0, None)
        for label, (value, error), signed, clipped in (
                ("gluons", s["N"], expected.sum(), positive.sum()), ("energy [GeV]", s["energy"], arm.energy_of(expected), arm.energy_of(positive))):
            print(f"    {label:13s} shower {value:8.3f} +- {error:.3f}   analytic {signed:8.3f}   without its negative part {clipped:8.3f}"
                  f"   shower / analytic {value / signed:.3f} +- {error / abs(signed):.3f}   / positive part {value / clipped:.3f}")
        if arm.cfg["jet"]["tauf"]["VACUUM"]:
            v = arm.spectrum(stage=1)
            for label, key, e0, e1 in (("gluons", "N", arm.ref["n0"].sum(), arm.ref["n1"].sum()),
                                       ("energy [GeV]", "energy", arm.energy_of(arm.ref["n0"]), arm.energy_of(arm.ref["n1"]))):
                d, err = s[key][0] - v[key][0], np.hypot(s[key][1], v[key][1])
                print(f"    {label:13s} in vacuum {v[key][0]:.3f} +- {v[key][1]:.3f} (N0: {e0:.3f}); medium - vacuum {d:.3f} +- {err:.3f} (N1: {e1:.3f})")
        for label, stage, analytic in [("medium", 0, expected.sum())] + ([("vacuum", 1, arm.ref["n0"].sum())] if arm.cfg["jet"]["tauf"]["VACUUM"] else []):
            (emitted, ceiling, kinematics), error, whole = arm.budget(stage)
            print(f"    budget in {label}, without the {1 - whole:.0%} of events with g -> q qbar: {emitted:.2f} emitted + {ceiling:.2f} cut off by the ceiling + "
                  f"{kinematics:.2f} rejected by kinematics = {emitted + ceiling + kinematics:.2f} +- {error:.2f}, analytic {analytic:.2f}")
        e = arm.table("emissions")
        use = (e["from_gun"] == 1) & (e["id"] == 21)
        i, j = np.searchsorted(arm.k_edges, e["k_perp"][use]), np.searchsorted(arm.k_edges, e["k_perp_final"][use])
        print(f"    moved to another k_perp shell by recoils released later: {(i != j).sum() / arm.n:.3f} per event ({(j > i).sum() / arm.n:.3f} up)")
        if arm.cfg["jet"]["COL_MODEL"] != "None" and arm.cfg["jet"]["RAD_GENS"] == 1:
            print("    moved to another k_perp shell by elastic scattering: " + ", ".join(
                f"{m:.3f} of {n:.3f} {kind} gluons ({m / arm.ref['n1'].sum():.0%} of N1)" for kind, (m, n) in arm.kicked().items() if n))
        value, error = s["shells"]
        populated = positive > POPULATED * positive.max()
        off = np.abs(value - positive) > TOL_SHELL * positive + 3.0 * np.maximum(error, np.sqrt(positive / arm.n))
        worst = np.max(np.abs(value - positive)[populated] / positive[populated])
        print(f"    {populated.sum()} populated shells: {(off & populated).sum()} beyond {TOL_SHELL:.0%} + 3 sigma, largest departure {worst:.0%}")
        if judged:
            for i, j in np.argwhere(off & populated):
                print(f"        k_perp {arm.k_edges[i]:.2f} - {arm.k_edges[i + 1]:.2f}, omega {arm.w_edges[j]:.2f} - {arm.w_edges[j + 1]:.2f} GeV: "
                      f"shower {value[i, j]:.4f} +- {error[i, j]:.4f}, analytic {expected[i, j]:.4f}")
        if judged:
            total = abs(s["N"][0] / positive.sum() - 1) <= TOL_TOTAL + 3 * s["N"][1] / positive.sum()
            ok = bool(total and not (off & populated).any())
        print(f"    negative probability removed {guns['N_negative'].mean():.3f} per event")
    final = arm.table("finals")
    energy = np.sqrt(final["px"] ** 2 + final["py"] ** 2 + final["pz"] ** 2)
    total = np.bincount(final["event"].astype(int), energy, arm.n) / arm.E
    print(f"    final partons {len(energy) / arm.n:.2f} per event with {total.mean():.4f} +- {total.std() / np.sqrt(arm.n):.4f} of the initial energy")
    if "p_perp" in arm.ref and not arm.radiates:
        p2 = guns["py"] ** 2 + guns["pz"] ** 2
        observed = np.histogram(np.sqrt(p2), P_EDGES)[0]
        chance = arm.ref["p_perp"] * arm.n
        use = chance > 10
        chi2 = ((observed - chance)[use] ** 2 / chance[use]).sum()
        print(f"    <p_perp^2> shower {p2.mean():.2f} +- {p2.std() / np.sqrt(arm.n):.2f}, analytic {arm.ref['mean_p2']:.2f} GeV^2 "
              f"({arm.ref['n_scatterings']:.2f} scatterings); shape: chi2 = {chi2:.1f} for {use.sum()} bins")
        bins = np.abs(observed - chance) > TOL_SHELL * chance + 3 * np.sqrt(chance)
        if judged:
            ok = bool(abs(p2.mean() / arm.ref["mean_p2"] - 1) <= TOL_TOTAL + 3 * p2.std() / np.sqrt(arm.n) / arm.ref["mean_p2"] and not bins[use].any())
    if judged:
        print(f"    tolerance ({TOL_TOTAL:.0%} on the total, {TOL_SHELL:.0%} per populated shell or bin): {'within' if ok else 'EXCEEDED'}")
    return ok


INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600")
MARKERS = "osD^"


def plot_radiation(arms, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm
    first = arms[0]
    expected = first.expected()
    fig, axes = plt.subplots(2, 3, figsize=(16, 7.6), gridspec_kw=dict(height_ratios=[2, 1.1], width_ratios=[1, 1, 1.05]))
    name = "$N_0 + N_1$" if first.ref["n0"].any() else "$N_1$ (GLV, first order in opacity)"
    for col, (key, edges, axis, label) in enumerate((("omega", first.w_edges, 0, r"$\omega$ [GeV]"), ("k_perp", first.k_edges, 1, r"$k_\perp$ [GeV]"))):
        top, bottom = axes[0, col], axes[1, col]
        width, centre = np.diff(np.log(edges)), np.sqrt(edges[1:] * edges[:-1])
        ref, positive = expected.sum(axis=axis), np.clip(expected, 0, None).sum(axis=axis)
        top.stairs(ref / width, edges, color=INK, lw=2, label=name)
        top.stairs(positive / width, edges, color=INK, lw=1.2, ls=":", label="without its negative part")
        shown = positive > 1e-3 * positive.max()
        safe = np.where(shown, ref, np.nan)
        bottom.stairs(positive / safe, edges, color=INK, lw=1.2, ls=":")
        for i, arm in enumerate(arms):
            value, error = arm.spectrum()[key]
            at = centre * np.exp((i - (len(arms) - 1) / 2) * 0.16 * width)
            style = dict(color=COLORS[i], marker=MARKERS[i], ms=5, lw=0, elinewidth=1.2, mec="white", mew=0.5)
            top.errorbar(at[shown], (value / width)[shown], (error / width)[shown], label=arm.title, **style)
            bottom.errorbar(at[shown], (value / safe)[shown], (error / np.abs(safe))[shown], **style)
        bottom.axhline(1, color=INK, lw=2)
        bottom.set_ylim(0, 2)
        bottom.set_xlabel(label)
        top.set_ylabel(r"$dN/d\ln\omega$" if key == "omega" else r"$dN/d\ln k_\perp$")
        bottom.set_ylabel("ratio to analytic")
        for ax in (top, bottom):
            ax.set_xscale("log")
            ax.set_xlim(edges[:-1][shown][0] / 1.2, edges[1:][shown][-1] * 1.2)
            ax.grid(color=GRID, lw=0.7)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(fontsize=9, frameon=False)
    area = np.diff(np.log(first.k_edges))[:, None] * np.diff(np.log(first.w_edges))[None, :]
    last = arms[-1]
    if last.expected().shape != expected.shape or not np.allclose(last.w_edges, first.w_edges):
        last = first
    value, error = last.spectrum()["shells"]
    limit = max(np.abs(expected / area).max(), 1e-3)
    norm = SymLogNorm(limit / 100, vmin=-limit, vmax=limit)
    empty = lambda q: np.where(np.abs(expected) + value > 0, q / area, np.nan)  # noqa: E731
    for ax, q, title in ((axes[0, 2], expected, f"analytic: signed {name.split(' (')[0]}"), (axes[1, 2], value - expected, f"{last.title}, minus analytic")):
        im = ax.pcolormesh(first.w_edges, first.k_edges, empty(q), cmap="RdBu_r", norm=norm)
        fig.colorbar(im, ax=ax, label=r"$dN/d\ln\omega\,d\ln k_\perp$")
        ax.set(xscale="log", yscale="log", title=title, ylabel=r"$k_\perp$ [GeV]", xlim=(0.5, None), ylim=(0.35, None))
        ax.title.set_fontsize(10)
    axes[1, 2].set_xlabel(r"$\omega$ [GeV]")
    steps = first.ref["steps"]
    fig.suptitle(f"Gluons from a {first.E:.0f} GeV {'gluon' if first.cfg['suite']['PID'] == 21 else 'quark'}, T = {steps[0][2]:.2f} GeV, "
                 f"medium from {steps[0][0]:.2f} to {steps[-1][1]:.2f} fm", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def plot_elastic(arms, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 7), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    ref, edges = arms[0].ref["p_perp"][1:], P_EDGES[1:]
    width, centre = np.diff(np.log(edges)), np.sqrt(edges[1:] * edges[:-1])
    top.stairs(ref / width, edges, color=INK, lw=2, label="independent Gyulassy-Wang scatterings")
    for i, arm in enumerate(arms):
        g = arm.table("guns")
        n = np.histogram(np.hypot(g["py"], g["pz"]), edges)[0]
        value, error = n / arm.n, np.sqrt(n) / arm.n
        at, style = centre * np.exp((i - (len(arms) - 1) / 2) * 0.25 * width), dict(color=COLORS[i], marker=MARKERS[i], ms=5, lw=0, elinewidth=1.2, mec="white", mew=0.5)
        top.errorbar(at, value / width, error / width, label=arm.title, **style)
        with np.errstate(divide="ignore", invalid="ignore"):
            shown = ref * arm.n > 10
            bottom.errorbar(at[shown], (value / ref)[shown], (error / ref)[shown], **style)
    bottom.axhline(1, color=INK, lw=2)
    top.set(xscale="log", ylabel=r"$dP/d\ln p_\perp$", title=f"{arms[0].E:.0f} GeV parton after the brick")
    bottom.set(ylim=(0.7, 1.3), xlabel=r"$p_\perp$ [GeV]", ylabel="ratio to analytic")
    top.legend(fontsize=9, frameon=False)
    for ax in (top, bottom):
        ax.grid(color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def report(args):
    arms = [Arm(args.out, name) for name in args.arms]
    ok = all([report_arm(arm) for arm in arms])
    if args.plot:
        if len(arms) > len(COLORS):
            raise SystemExit(f"--plot shows at most {len(COLORS)} arms.")
        if len({a.radiates for a in arms}) > 1:
            raise SystemExit("--plot: arms with and without radiation have different figures.")
        (plot_radiation if arms[0].radiates else plot_elastic)(arms, args.plot)
        print(f"\nwrote {args.plot}")
    if not ok:
        raise SystemExit(1)


def main():
    if sys.argv[1:2] == ["_worker"]:
        return worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    if sys.argv[1:2] == ["_reference"]:
        return reference(sys.argv[2])
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    for name in ("run", "reference", "report"):
        p = commands.add_parser(name)
        p.add_argument("--arms", required=True, type=lambda s: s.split(","))
        p.add_argument("--out", default=DEFAULT_OUT, type=os.path.abspath)
        if name == "run":
            p.add_argument("--events", type=int)
            p.add_argument("--set", action="append", default=[], metavar="OPTION=VALUE")
            p.add_argument("--as", dest="name", help="name of the results, for --set")
        if name == "report":
            p.add_argument("--plot")
        else:
            p.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    if args.command == "list":
        for arm in all_arms():
            print(f"{arm:20s} {arm_config(arm)['suite']['TITLE']}")
    elif args.command == "report":
        report(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
