"""
Automatic fit of ALPHA_MAX, where the running coupling of the medium's scatterings freezes, to R_AA of high-pT charged hadrons. See README.md.

    python coupling_fit/run.py              start, or continue after any interruption
    python coupling_fit/run.py --status     what is there, without generating anything
    python coupling_fit/run.py --fit-only   repeat the fit with the events there are

Ctrl-C at any time. The same command continues.
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
import signal
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")  # One thread per worker
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path[:0] = [PROJECT, HERE]

import numpy as np  # noqa: E402
import yaml  # noqa: E402

import fit as fitting  # noqa: E402
import pool  # noqa: E402

# Everything that can change the generated events
PHYSICS_CODE = ["collision.py", "config.py", "coupling.py", "event_pipeline.py", "formation.py", "hard_particles.py", "media.py",
                "parton_evolution.py", "plasma.py", "plasma_interaction.py", "pythia.py", "radiation.py", "utilities.py",
                "vacuum_shower.py", "coupling_fit/generate.py"]  # The data (also coupling_fit/jet_data.py) can change at any time


LEAST_COUPLINGS = 4  # Simulated values of ALPHA_MAX: the surface of fit.py is curved in ln(ALPHA_MAX)


class Stop(Exception):
    """End with a message and without a traceback."""


class Output:
    """The output directory: chunks of events, state, log and results."""
    def __init__(self, path):
        self.path = path
        os.makedirs(path, exist_ok=True)

    def file(self, name):
        return os.path.join(self.path, name)

    def lock(self):
        """Only one run per directory. The lock vanishes with the process, however it ends."""
        self._lock = open(self.file("lock"), "w")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise Stop(f"Another run is using {self.path}.")

    def say(self, message):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {message}"
        with open(self.file("log.txt"), "a") as f:
            f.write(line + "\n")
        try:
            print(line, flush=True)
        except OSError:  # The terminal is gone
            pass

    def read(self, name):
        try:
            with open(self.file(name)) as f:
                return json.load(f)
        except FileNotFoundError:
            return None

    def write(self, name, content):
        tmp = self.file(name + ".tmp")
        with open(tmp, "w") as f:
            json.dump(content, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.file(name))

    def chunk(self, case, chunk):
        return fitting.chunk_path(self.path, case, chunk)

    def failure(self, case, chunk):
        return self.chunk(case, chunk)[:-len("npz")] + "failed"

    def open_tasks(self, cases, n_chunks):
        return [(case, chunk) for chunk in range(n_chunks) for case in cases
                if not os.path.exists(self.chunk(case, chunk)) and not os.path.exists(self.failure(case, chunk))]


def fingerprint(settings, ape_config, edges):
    def digest(path):
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:16]
    import pythia8  # noqa: F401  (only its version)
    hydro = os.path.expanduser(ape_config["mode"]["EVENT"])
    return {"generation settings": settings["generation"], "ape_config.yml": ape_config, "pT bins": [float(e) for e in edges],
            "hydro event": [hydro, os.path.getsize(hydro)], "Pythia version": str(getattr(pythia8, "__version__", "unknown")),
            "code": {name: digest(os.path.join(PROJECT, name)) for name in PHYSICS_CODE}}


def check_fingerprint(out, new, accept_code_change):
    """Never mix events that were made with different settings."""
    old = out.read("fingerprint.json")
    if old is not None:
        changed = [key for key in new if old.get(key) != new[key]]
        if changed == ["code"]:
            files = [name for name in PHYSICS_CODE if old["code"].get(name) != new["code"][name]]
            if not accept_code_change:
                raise Stop(f"The code has changed since the events in {out.path} were made: {', '.join(files)}.\nIf this does not "
                           "change the physics, continue with --accept-code-change. Otherwise start again with another --out.")
            out.say(f"Continuing in spite of changes in {', '.join(files)} (--accept-code-change).")
        elif changed:
            raise Stop(f"The events in {out.path} were made with different settings: {', '.join(changed)}.\n"
                       "Restore the settings, or start again with another --out.")
    out.write("fingerprint.json", new)


def number_of_workers(wanted, gb_per_worker, gb_reserve):
    with open("/proc/meminfo") as f:
        available = next(int(line.split()[1]) for line in f if line.startswith("MemAvailable")) / 1024 ** 2
    n = min(wanted, int((available - gb_reserve) / gb_per_worker))
    if n < 1:
        raise Stop(f"Only {available:.1f} GB of memory available. Close something and try again.")
    return n, available


def generate(out, cases, n_chunks, settings, edges, medium, workers):
    """Make all chunks that are missing, with regular messages on the progress."""
    from generate import run_chunk
    gen, run = settings["generation"], settings["run"]
    tasks = out.open_tasks(cases, n_chunks)
    if not tasks:
        return
    for case in cases:
        os.makedirs(os.path.dirname(out.chunk(case, 0)), exist_ok=True)
    out.say(f"Generating {n_chunks * gen['EVENTS_PER_CHUNK']} events for {', '.join(cases)}: "
            f"{len(tasks)} of {n_chunks * len(cases)} chunks to do.")
    start, last, done = time.monotonic(), time.monotonic(), 0

    def on_done(task):
        nonlocal last, done
        done += 1
        now = time.monotonic()
        if now - last > run["MESSAGE_EVERY"] or done == len(tasks):
            left = (now - start) / done * (len(tasks) - done)
            out.say(f"  {done}/{len(tasks)} chunks, about {left / 60:.0f} min left until the next fit")
            last = now

    def on_failed(task, reason):
        out.say(f"  Giving up on chunk {task[1]} of {task[0]}: {reason.strip().splitlines()[-1]}")
        with open(out.failure(*task), "w") as f:
            f.write(reason)

    def work(case, chunk):
        run_chunk(out.chunk(case, chunk), case, chunk, gen, edges, medium)

    pool.run_tasks(work, tasks, workers, timeout=run["CHUNK_TIMEOUT"], on_done=on_done, on_failed=on_failed)


def fit_and_report(out, nodes, n_chunks, settings):
    """Fit hadrons and, if settings["fit"] has JETS, jets. Returns the hadron result and {name: jet result} (None: no jets)."""
    result, plot_data = fitting.fit_all(out.path, np.array(nodes), n_chunks, settings, os.path.join(HERE, settings["fit"]["DATA"]))
    fitting.plot(out.file("fit.png"), result, plot_data, settings)
    clean = lambda r: {k: v for k, v in r.items() if k not in ("curve", "replicas")}
    summary = {**result, "main": clean(result["main"]), "cross_check": clean(result["cross_check"]),
               "other_lengths": {k: clean(v) for k, v in result["other_lengths"].items()},
               "R_AA": model_and_data(nodes, plot_data)}

    describe = lambda r: (f"ALPHA_MAX = {r['alpha_max']:.3f} +- {r['error']:.3f} (data {r['error_data']:.3f}, simulation {r['error_simulation']:.3f}), chi2/ndf = "
                          f"{r['chi2']:.1f}/{r['ndf']}" + ("" if r["interpolated"] else "  [outside the simulated couplings]"))
    info, lo_hi = result["simulation"], settings["fit"]
    out.say(f"Fit with {info['events']} events at ALPHA_MAX = {', '.join(f'{n:.2f}' for n in nodes)}:")
    out.say(f"  {lo_hi['PT_RANGE'][0]:.0f} - {lo_hi['PT_RANGE'][1]:.0f} GeV:  {describe(result['main'])}")
    check = result["cross_check"]
    out.say(f"  {lo_hi['PT_RANGE_CROSS_CHECK'][0]:.0f} - {lo_hi['PT_RANGE_CROSS_CHECK'][1]:.0f} GeV:  "
            + describe(check))
    out.say("  Other correlation lengths of the systematic errors: "
            + ", ".join(f"{k}: {v['alpha_max']:.3f} +- {v['error']:.3f}" for k, v in result["other_lengths"].items()))
    surface = result["surface"]
    out.say(f"  Surface through the simulated R_AA: chi2/ndf = {surface['chi2']:.1f}/{surface['ndf']}, -ln R_AA ~ "
            f"ALPHA_MAX^({surface['parameters'][3]:.1f} +- {surface['errors'][3]:.1f}) at 50 GeV and ALPHA_MAX = {nodes[1]:.2f}")
    if info["failed_hadronization"] or info["logged_errors"]:
        out.say(f"  Left out {info['failed_hadronization']} events without hadronization. {info['logged_errors']} errors logged"
                + (f", the last one: {info['last_error']}" if info["logged_errors"] else "."))

    jets = None
    if settings["fit"].get("JETS"):
        try:
            jets, jet_plots, _ = fitting.fit_jets(out.path, np.array(nodes), n_chunks, settings)
        except RuntimeError as e:
            out.say(f"  No fit to jets yet: {e}")
        else:
            comparison = {name: fitting.difference(r["main"], result["main"]) for name, r in jets.items()}
            fitting.plot_jets(out.file("fit_jets.png"), result["main"], jets, jet_plots, comparison)
            summary["jets"] = {name: {**r, "main": clean(r["main"]), "other_lengths": {k: clean(v) for k, v in r["other_lengths"].items()},
                                      "R_AA": model_and_data(nodes, jet_plots[name])} for name, r in jets.items()}
            summary["jets_minus_hadrons"] = comparison
            out.say("  Jets (difference: jets - hadrons, simulation errors from the same events):")
            for name, r in jets.items():
                c = comparison[name]
                out.say(f"    {name:10s} {r['pT_range'][0]:.0f} - {r['pT_range'][1]:.0f} GeV: {describe(r['main'])}; surface chi2/ndf = "
                        f"{r['surface']['chi2']:.1f}/{r['surface']['ndf']}; difference {c['difference']:+.3f} +- {c['error']:.3f} "
                        f"(simulation {c['error_simulation']:.3f})")
            main = settings["fit"]["JETS_MAIN"]
            out.say(f"    {main}, other correlation lengths: "
                    + ", ".join(f"{k}: {v['alpha_max']:.3f} +- {v['error']:.3f}" for k, v in jets[main]["other_lengths"].items()))
    out.write("result.json", summary)
    return result, jets


def model_and_data(nodes, plot_data):
    data, R, surface = plot_data["data"], plot_data["R"], plot_data["surface"]
    return {"pT_low": data["lo"].tolist(), "pT_high": data["hi"].tolist(), "data": data["R"].tolist(),
            "model": {f"{node:.2f}": r.round(4).tolist() for node, r in zip(nodes, R)},
            "model_error": {f"{node:.2f}": e.round(4).tolist() for node, e in zip(nodes, surface.sigma)}}


def next_couplings(nodes, fits, limits):
    """
    fits: [(ALPHA_MAX, its error from the simulation)], of the hadrons and of the main jet data set. The couplings stay if every fit lies
    within them, up to that error. Otherwise they move on the same grid (spacing of the nodes) to the narrowest set, at least LEAST_COUPLINGS,
    that has every fit within it up to its error, and of those the closest to the old couplings. For one fit this is a shift by one
    step. None: no such couplings within limits.
    """
    if all(nodes[0] - error <= alpha <= nodes[-1] + error for alpha, error in fits):
        return nodes
    step, origin = nodes[1] - nodes[0], nodes[0]
    low_max = math.floor(min((alpha + error - origin) / step for alpha, error in fits) + 1e-9)  # The lowest node may not lie above this
    high_min = math.ceil(max((alpha - error - origin) / step for alpha, error in fits) - 1e-9)  # the highest not below this
    steps = LEAST_COUPLINGS - 1
    if high_min - low_max >= steps:
        low, high = low_max, high_min
    else:  # The fewest nodes, lowest in [high_min - steps, low_max]: the one closest to the old lowest node (0)
        low = min(range(high_min - steps, low_max + 1), key=abs)
        high = low + steps
    shifted = [round(origin + i * step, 6) for i in range(low, high + 1)]
    return shifted if limits[0] <= shifted[0] and shifted[-1] <= limits[1] else None


def run(args):
    with open(os.path.join(HERE, "settings.yml")) as f:
        settings = yaml.safe_load(f)
    os.environ["APE_CONFIG"] = os.path.abspath(args.ape_config)
    with open(os.environ["APE_CONFIG"]) as f:
        ape_config = yaml.safe_load(f)
    if args.max_events:
        settings["run"]["MAX_EVENTS"] = args.max_events
    gen, rules = settings["generation"], settings["run"]
    size = gen["EVENTS_PER_CHUNK"]
    data = fitting.load_data(os.path.join(HERE, settings["fit"]["DATA"]), *settings["fit"]["PT_RANGE"])
    edges = fitting.bin_edges(data)

    out = Output(os.path.abspath(args.out))
    state = out.read("state.json") or {"couplings": rules["COUPLINGS"], "chunks": math.ceil(rules["FIRST_FIT_AT"] / size),
                                       "finished": False}
    cases = lambda: ["pp"] + [fitting.case_name(alpha) for alpha in state["couplings"]]
    if args.status:
        for case in cases():
            n = len(out.open_tasks([case], state["chunks"]))
            print(f"{case}: {state['chunks'] - n} of {state['chunks']} chunks with {size} events until the next fit")
        print("Finished." if state["finished"] else "Not finished.", f"Log: {out.file('log.txt')}")
        return
    out.lock()
    check_fingerprint(out, fingerprint(settings, ape_config, edges), args.accept_code_change)
    if args.fit_only:
        fit_and_report(out, state["couplings"], state["chunks"], settings)
        return

    for directory, _, files in os.walk(out.file("chunks")):
        for name in files:
            if name.endswith(".tmp") or (args.retry_failed and name.endswith(".failed")):
                os.remove(os.path.join(directory, name))

    workers, available = number_of_workers(args.workers or rules["WORKERS"], rules["GB_PER_WORKER"], rules["GB_RESERVE"])
    out.say(f"{'Continuing' if os.path.isdir(out.file('chunks')) else 'Starting'} in {out.path} with {workers} workers "
            f"({available:.1f} GB of memory available). Ctrl-C at any time, the same command continues.")
    import media
    medium = media.make_medium(ape_config["mode"]["EVENT"])

    while True:
        generate(out, cases(), state["chunks"], settings, edges, medium, workers)
        result, jets = fit_and_report(out, state["couplings"], state["chunks"], settings)
        n = state["chunks"]
        # What decides where the couplings go and when to stop: the hadrons and, with jets, the main jet data set
        controls = [("hadrons", result["main"], rules["TARGET_ERROR"])]
        if settings["fit"].get("JETS"):
            if jets is None:  # Not enough events for the jets yet
                controls.append(("jets", {"alpha_max": result["main"]["alpha_max"], "error_simulation": math.inf}, rules["TARGET_ERROR_JETS"]))
            else:
                main = settings["fit"]["JETS_MAIN"]
                controls.append((main, jets[main]["main"], rules["TARGET_ERROR_JETS"]))

        shifted = next_couplings(state["couplings"], [(c["alpha_max"], min(c["error_simulation"], 1.0)) for _, c, _ in controls],
                                 rules["COUPLING_LIMITS"])
        if shifted is None:
            out.say(f"The fit wants an ALPHA_MAX outside of COUPLING_LIMITS = {rules['COUPLING_LIMITS']}. Stopping: check the model or the limits.")
            return
        if shifted != state["couplings"]:
            out.say(f"ALPHA_MAX is outside of the simulated couplings. Moving on to {shifted}.")
            state["couplings"] = shifted
        elif all(c["error_simulation"] <= target for _, c, target in controls):
            state["finished"] = True
            out.write("state.json", state)
            out.say(f"Finished: the error of ALPHA_MAX from the simulation is below the target for {', '.join(name for name, _, _ in controls)}. "
                    f"Results: {out.file('result.json')}, {out.file('fit.png')}")
            return
        else:
            limit = rules["MAX_EVENTS"] // size
            if n >= limit:
                out.say("Stopping at MAX_EVENTS, before reaching the target errors. The fit above is valid.")
                return
            needed = max(math.ceil(1.05 * n * min(c["error_simulation"] / target, 10.0) ** 2) for _, c, target in controls)
            state["chunks"] = min(2 * n, max(needed, n + 1), limit)
            out.say(f"About {min(needed, limit) * size} events needed for the target errors from the simulation "
                    + ", ".join(f"({name}: {target})" for name, _, target in controls) + ".")
        out.write("state.json", state)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=os.path.join(HERE, "output"), help="output directory (default: coupling_fit/output)")
    parser.add_argument("--ape-config", default=os.path.join(HERE, "ape_config.yml"), help="model configuration (default: coupling_fit/ape_config.yml)")
    parser.add_argument("--max-events", type=int, help="stop at this number of events (default: MAX_EVENTS in settings.yml)")
    parser.add_argument("--workers", type=int, help="number of processes (default: WORKERS in settings.yml)")
    parser.add_argument("--status", action="store_true", help="show the progress and exit")
    parser.add_argument("--fit-only", action="store_true", help="fit with the events there are and exit")
    parser.add_argument("--retry-failed", action="store_true", help="try chunks again that crashed or hung")
    parser.add_argument("--accept-code-change", action="store_true", help="continue although the physics code has changed")
    args = parser.parse_args()

    def interrupt(signum, frame):
        raise KeyboardInterrupt
    for s in (signal.SIGTERM, signal.SIGHUP):  # Also if the terminal is closed
        signal.signal(s, interrupt)
    try:
        run(args)
    except KeyboardInterrupt:
        try:
            print("\nInterrupted. All finished chunks are saved. Run the same command to continue.", flush=True)
        except OSError:  # The terminal is gone
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(130)
    except Stop as e:
        print(e)
        sys.exit(1)


if __name__ == "__main__":
    main()
