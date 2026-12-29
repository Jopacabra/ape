"""
The cross section of the hard process of a run, from Pythia alone. A job of its own: the hard events do not need it, and small test runs neither. It is
needed for the number of hard scatterings per collision (curves with soft particles) and for absolute yields.

    python cross_section.py --config runs/X.yml [--run-name NAME] [--results-dir DIR] [--precision 0.003] [--workers N]

writes <results dir>/<run name>/cross_section.json, before, during or after the events of the run (evolve_jet.py). On SLURM, slurm/submit_run.sh submits both.

sigma is that of the scatterings which pythia.scattering returns: inside the window of pTHat and the cuts on rapidity, without events with disallowed
particles. Yield per pp collision = sigma / sigma_NN * sum(w x) / sum(w) over the events, whose weights w undo the bias of pTHat (jet.pythia.BIAS_POWER).
sigma itself does not depend on the bias, and it is generated without (pythia.cross_section_counts).

Events and cross section have the same definition of the process, pythia.hard_pythia. Both record the settings that it gave to Pythia, and load() refuses a
cross section with other settings than those of the run's events, e.g. from another version of the code.

This module must not import config when it is imported: the analysis scripts use load() without a configuration, and main() reads the command line first.
"""
import argparse
import datetime
import json
import logging
import math
import os
import socket
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import run_setup

FILE_NAME = "cross_section.json"
BATCH = 250  # Accepted events per batch. Every batch has its own Pythia and seed
SEED_KEY = 0xC5EC  # Seeds of the batches: independent of those of the tasks, which have the spawn keys (n,)


class CrossSectionError(Exception):
    """The run has no cross section, or it does not belong to its events."""


############
# Estimate #
############
def combine(batches):
    """
    The cross section [mb] from pythia.cross_section_counts, as if the batches were one long run:
    sigma without cuts, averaged over all phase-space points, times allowed / selected.
    """
    tried, selected, accepted, allowed = (sum(b[k] for b in batches) for k in ("tried", "selected", "accepted", "allowed"))
    total = sum(b["tried"] * b["sigma_total"] for b in batches) / tried
    total_err = math.sqrt(sum((b["tried"] * b["sigma_total_err"]) ** 2 for b in batches)) / tried
    if not allowed:
        return {"sigma_mb": 0.0, "error_mb": math.inf, "relative_error": math.inf, "sigma_total_mb": total, "selected": selected,
                "accepted": accepted, "allowed": allowed}
    sigma = total * allowed / selected
    relative = math.sqrt((total_err / total) ** 2 + 1.0 / allowed - 1.0 / selected)  # the second part: binomial
    return {"sigma_mb": sigma, "error_mb": sigma * relative, "relative_error": relative,
            "sigma_accepted_mb": total * accepted / selected,  # with the events that have disallowed particles
            "sigma_total_mb": total, "selected": selected, "accepted": accepted, "allowed": allowed}


def batch_seed(seed, i):
    return int(np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(SEED_KEY, i))).integers(1, run_setup.PYTHIA_MAX_SEED))


def _batch(args):
    import pythia
    n_accepted, seed, process = args
    return pythia.cross_section_counts(n_accepted, seed, **process)


def _call_batches(jobs, workers):
    """The results of the batches in order, from a pool if there is more than one worker. Stops when the generator is closed."""
    if workers <= 1:
        yield from map(_batch, jobs)
        return
    pool = ProcessPoolExecutor(workers)
    try:
        pending = [pool.submit(_batch, next(jobs)) for _ in range(workers + 1)]
        while True:
            yield pending.pop(0).result()
            pending.append(pool.submit(_batch, next(jobs)))
    finally:
        processes = list((pool._processes or {}).values())  # private API, gone after the shutdown
        pool.shutdown(wait=False, cancel_futures=True)
        for p in processes:  # the batches still running are not needed
            p.terminate()


def measure(precision, seed, workers=1, batch=BATCH, progress=None, **process):
    """
    The cross section to the relative error `precision`: the dict of combine(). The batches are used in order, so the result depends on the seed, the
    precision and the size of the batches, not on the number of workers. process: settings that differ from the configuration, see pythia.hard_pythia.
    """
    def jobs():
        i = 0
        while True:
            yield batch, batch_seed(seed, i), process
            i += 1

    if not 0 < precision < 1:
        raise ValueError(f"The precision is a relative error between 0 and 1, not {precision}.")
    batches, results = [], _call_batches(jobs(), workers)
    try:
        for counts in results:
            batches.append(counts)
            result = combine(batches)
            if progress is not None:
                progress(result)
            if result["relative_error"] <= precision:
                return result
    finally:
        results.close()


#######################
# File of a run (I/O) #
#######################
def save(run_dir, content):
    """Write the file of a run. It appears whole or not at all."""
    path = Path(run_dir) / FILE_NAME
    handle, temporary = tempfile.mkstemp(dir=run_dir, prefix=f".{FILE_NAME}.")
    with os.fdopen(handle, "w") as f:
        json.dump(content, f, indent=1)
        f.write("\n")
    os.chmod(temporary, 0o644)  # mkstemp makes it private
    os.replace(temporary, path)
    return path


def differences(ours, theirs):
    return [f"{k}: {ours.get(k)} / {theirs.get(k)}" for k in sorted({*ours, *theirs}) if ours.get(k) != theirs.get(k)]


def load(run_dir):
    """
    The content of a run's file, with sigma_mb and error_mb. Raises CrossSectionError if there is none, or if a task of the run made its events with
    other settings of the hard process. Tasks from before these settings were recorded are not checked, with a warning.
    """
    run_dir = Path(run_dir)
    path = run_dir / FILE_NAME
    if not path.exists():
        raise CrossSectionError(f"No {path}. Make it with\n    python cross_section.py --config {run_dir / 'config.yml'} --results-dir {run_dir.parent} "
                                f"--run-name {run_dir.name}\nfrom the root of the repository, or on a cluster with slurm/cross_section.sbatch.")
    with open(path) as f:
        content = json.load(f)
    unchecked = 0
    for tasks in sorted((run_dir / "tasks").glob("task_*.jsonl")):
        with open(tasks) as f:
            for line in filter(str.strip, f):
                process = json.loads(line).get("hard_process")
                if process is None:
                    unchecked += 1
                elif process != content["hard_process"]:
                    raise CrossSectionError(f"{path} is not the cross section of the events of {tasks}: the hard process differs (cross section / events) in "
                                            f"{'; '.join(differences(content['hard_process'], process))}.")
    if unchecked:
        logging.warning(f"{run_dir}: {unchecked} starts of tasks did not record the settings of their hard process. They cannot be checked against {path}.")
    return content


def run_dir_of(hepmc_dir):
    """The directory of the run that a directory hepmc/ or hepmc_<control>/ belongs to."""
    return Path(hepmc_dir).resolve().parent


def hard_per_collision(features, sigma_nn_mb, ncoll):
    """
    N_hard = <Ncoll> sigma / sigma_NN, the mean number of hard scatterings of the generated kind in a collision. features: of stage 1 of an analysis,
    with run_dir. Raises CrossSectionError without the cross section of that run.
    """
    if "run_dir" not in features:
        raise CrossSectionError("These features are from before 2026-12-29 and do not say which run they are from: make them again with stage 1.")
    try:
        sigma = load(str(features["run_dir"]))
    except CrossSectionError as error:
        raise CrossSectionError(f"{error}\nOr set include_soft = False: the hard events alone do not need it.") from None
    n_hard = ncoll * sigma["sigma_mb"] / sigma_nn_mb
    print(f"  sigma_gen = {sigma['sigma_mb']:.4g} +- {sigma['error_mb']:.1g} mb, <Ncoll> = {ncoll:.4g}, N_hard = {n_hard:.4g} per collision")
    return n_hard


################
# Command line #
################
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Cross section of the hard process of a run, in cross_section.json of its directory.")
    parser.add_argument("--config", help="configuration of the run; default: the usual one, as for evolve_jet.py")
    parser.add_argument("--run-name", help="default: the name of the configuration file without its extension")
    parser.add_argument("--results-dir", default="results", help="directory of the runs (default: results)")
    parser.add_argument("--precision", type=float, default=0.003, help="relative statistical error at which to stop (default: 0.003)")
    parser.add_argument("--workers", type=int, default=None, help="processes; default: mode.MAX_WORKERS, or if that is 0 $SLURM_CPUS_PER_TASK or all cores")
    args = parser.parse_args(argv)
    if not 0 < args.precision < 1:
        parser.error("--precision must be between 0 and 1")
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be 1 or more")
    run_setup.check_run_name(parser, args.run_name)
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.config is not None:
        os.environ["APE_CONFIG"] = os.path.abspath(args.config)  # for config.py, also in the workers
    import config
    import pythia
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(asctime)s %(message)s", force=True)
    logging.getLogger().setLevel(logging.WARNING)  # the hooks log every event: only this module's own messages
    log = logging.getLogger("cross_section")
    log.setLevel(logging.INFO)
    if config.jet.pythia.SHOWER:
        raise SystemExit("cross_section.py is only for jet.pythia.SHOWER False: with Pythia's shower, the rejected events depend on the tau0 of the medium "
                         "(claude_docs/production_analysis_notes.md).")

    run_dir = run_setup.RunDirectory(args.results_dir, args.run_name or run_setup.default_run_name(config.CONFIG_PATH), 0)
    run_dir.path.mkdir(parents=True, exist_ok=True)
    run_dir.install_config(config.CONFIG_PATH)  # Raises if the run has another configuration
    seed, seed_source = run_setup.run_seed(config.mode.SEED, config.mode.SEED_SET)
    workers = args.workers or config.mode.MAX_WORKERS or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))
    commit, diff = run_setup.git_state(os.path.dirname(os.path.abspath(__file__)))
    log.info(f"Cross section of run {run_dir.name} in {run_dir.path} to {args.precision:.2%}, {workers} workers, seed {seed} ({seed_source}).")

    start = last = time.time()

    def progress(result):
        nonlocal last
        if time.time() - last > 30:
            last = time.time()
            left = (last - start) * ((result["relative_error"] / args.precision) ** 2 - 1.0)
            log.info(f"{result['sigma_mb']:.5g} mb +- {result['relative_error']:.2%}, {result['accepted']} events, about {max(left, 0) / 60:.1f} min left.")

    result = measure(args.precision, seed, workers, progress=progress)
    path = save(run_dir.path, {
        **result, "precision": args.precision, "seed": seed, "batch": BATCH, "hard_process": pythia.process_settings(), "git_commit": commit,
        "git_dirty": bool(diff), "host": socket.gethostname(), "workers": workers, "seconds": round(time.time() - start, 1),
        "written": datetime.datetime.now().astimezone().isoformat(timespec="seconds")})
    log.info(f"sigma = {result['sigma_mb']:.6g} +- {result['error_mb']:.2g} mb ({result['relative_error']:.2%}) from {result['allowed']} events, "
             f"{1 - result['allowed'] / result['accepted']:.1%} left out for disallowed particles, in {time.time() - start:.0f} s: {path}")


if __name__ == "__main__":
    main()
