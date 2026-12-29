"""
The command line, output directory and random seeds of a run of evolve_jet.py.

A run is one configuration and a name. Any number of tasks of it (e.g. those of a SLURM job array) write to
<results dir>/<run name>/:

    config.yml              the configuration of the run: a task with a different one refuses to start
    hepmc/m, hepmc/v, hepmc/s   the HepMC files, see event_output.py
    hepmc_<control>/        the same for each of jet.thermalization.CONTROLS: its own m, and links to v and s of hepmc
    particle_dataset/       with mode.WRITE_DATAFRAME
    plots/<label>_<plot>.png    the plots of hard events, with mode.PLOTS.SAVE or --save-plots: at most mode.PLOTS.MAX_SAVED in the run
    logs/task_<n>.log       the log of task n, appended to when the task is run again
    tasks/task_<n>.jsonl    what task n ran with, one line per start: seeds, git commit, SLURM job, host, start time, and the settings that
                            define the hard process (pythia.process_settings)
    cross_section.json      the cross section of the hard process, from a job of its own: cross_section.py
    tasks/diff_<hash>.diff  the uncommitted changes of the checkout a task ran from, if any (named in its line)

mode.NUM_HARD is the number of hard events of each task.

Random numbers. The seed of the run is mode.SEED; if it is not set, a SLURM job array's tasks share one derived from its
job id (run_seed), otherwise it is random. Task n of a run with seed SEED draws its numbers from SeedSequence(SEED, spawn_key=(n,)), so the tasks of
a run differ even though they share one configuration. The Pythia seed of hard event i of task n is SEED + n * NUM_HARD + i
(within Pythia's 1 to 900 000 000), so that no two hard scatterings of a run share one, up to 900 million events; the medium
seed of a generated medium is SEED + n. The production point and the partons of the pp reference of each hard event have generators of their own
(event_rng). Task n run again therefore makes the same hard scatterings, at the same points and under the same labels, and replaces the files of its
first attempt instead of adding to them. So does a run with other settings of the medium interaction (e.g. jet.FLOW) and the same SEED and NUM_HARD:
compare the two event by event. The rest is not reproducible: which worker evolves which parton or event depends on timing. With SEED unset, an array submitted again (also for one task) is a
new job with a new seed: it adds events instead of replacing them. Set SEED for production runs.

This module must not import config: evolve_jet.py reads its command line, which picks the configuration, before config is
imported.
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

PYTHIA_MAX_SEED = 900_000_000  # Pythia's Random:seed takes 1 to 900 000 000; 0 means a seed from the clock
LABEL_RANGE = (10 ** 9, 10 ** 18)  # Labels of hard events: at least 10 digits as before, and within a signed 64-bit integer
SLURM_VARIABLES = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE",
                   "SLURM_MEM_PER_CPU", "SLURM_JOB_PARTITION")
PLOTS = ("2D", "3Dz", "3Detas")  # The plots of a hard event, see plotting.event_figure. Also for config.py


class RunConflict(Exception):
    """The run directory holds a configuration different from the one of this task."""


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Hard events in a medium (see CLAUDE.md). Without --config, the configuration is the usual one: "
                    "$APE_CONFIG, /srv/scratch/user_config.yml or user_config.yml of the repository.")
    parser.add_argument("--config", help="configuration file (YAML, see config.yml)")
    parser.add_argument("--run-name", help="name of the run, its directory in the results directory; "
                                           "default: the name of the configuration file without its extension")
    parser.add_argument("--results-dir", default="results",
                        help="directory of the runs, relative to the working directory (default: results)")
    parser.add_argument("--task", type=int, default=None,
                        help="index of this task in the run, for its seeds and log; default: $SLURM_ARRAY_TASK_ID, else 0")
    plots = dict(nargs="*", choices=PLOTS, metavar="PLOT", default=None)
    parser.add_argument("--show-plots", **plots,
                        help=f"after each hard event, show these plots of it ({', '.join(PLOTS)}; without a name: 2D) and wait until "
                             "their windows are closed. Replaces mode.PLOTS.SHOW")
    parser.add_argument("--save-plots", **plots,
                        help="save these plots of each hard event in plots/ of the run. Replaces mode.PLOTS.SAVE")
    parser.add_argument("--max-plots", type=int, default=None,
                        help="save no more plots once the run has this many. Replaces mode.PLOTS.MAX_SAVED")
    args = parser.parse_args(argv)
    if args.show_plots == []:
        args.show_plots = ["2D"]
    if args.save_plots == []:
        args.save_plots = ["2D"]
    if args.max_plots is not None and args.max_plots < 0:
        parser.error("--max-plots must be 0 or more")
    if args.task is None:
        args.task = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    if args.task < 0:
        parser.error("--task must be 0 or more")
    check_run_name(parser, args.run_name)
    return args


def check_run_name(parser, name):
    if name is not None and (not name or os.sep in name or name in (".", "..")):
        parser.error("--run-name must be a plain directory name")


def default_run_name(config_path):
    return Path(config_path).stem


def run_seed(config_seed, seed_set, environ=os.environ):
    """
    (seed of the run, where it came from). mode.SEED if set in the configuration. Otherwise, in a SLURM job array, one derived
    from the array's job id, so that its tasks share it: each one drawing its own (config.py's random fallback) could make
    the Pythia seed ranges of two tasks overlap, i.e. repeat hard scatterings. Hashed, not the job id itself: arrays
    submitted one after another have close ids, and SEED + n * NUM_HARD + i would overlap. Else config_seed, random.
    """
    if seed_set:
        return int(config_seed), "config"
    job = environ.get("SLURM_ARRAY_JOB_ID")
    if job:
        state = np.random.SeedSequence(int(job)).generate_state(1, dtype=np.uint64)[0]
        return int(state % PYTHIA_MAX_SEED), "slurm_array_job"
    return int(config_seed), "random"


class TaskSeeds:
    """The random numbers of task `task` of a run with seed `seed` and num_hard hard events per task. See the module docstring."""

    def __init__(self, seed, task, num_hard):
        self.seed, self.task, self.num_hard = int(seed), int(task), int(num_hard)
        root = np.random.SeedSequence(entropy=self.seed, spawn_key=(self.task,))
        labels, module, self._workers, hadronizer = root.spawn(4)
        self._labels = np.random.default_rng(labels)
        self.module_state = np.random.default_rng(module).bit_generator.state  # for utilities.rng
        self.hadronizer_seed = int(np.random.default_rng(hadronizer).integers(1, PYTHIA_MAX_SEED + 1))
        self.medium_seed = self.seed + self.task

    def pythia_seed(self, i):
        """Of hard event i of the task: SEED + task * num_hard + i, mapped into 1 to 900 000 000 (unchanged inside it)."""
        return 1 + (self.seed + self.task * self.num_hard + i - 1) % PYTHIA_MAX_SEED

    def event_rng(self, i, purpose):
        """A generator for hard event i of the task that does not depend on the events before. purpose: "point" (production point) or "pp" (pp reference)."""
        key = (self.task, 4, i, ("point", "pp").index(purpose))  # 0 to 3: the children of the root above
        return np.random.default_rng(np.random.SeedSequence(entropy=self.seed, spawn_key=key))

    def new_label(self):
        """The label of the next hard event: the same sequence each time the task runs."""
        return int(self._labels.integers(*LABEL_RANGE))

    def worker_seeds(self, n):
        """Seeds of the n workers of the pool. Call once."""
        return self._workers.spawn(n)


class RunDirectory:
    def __init__(self, results_dir, name, task):
        self.path = Path(results_dir).resolve() / name
        self.name, self.task = name, task
        self.hepmc = {kind: self.path / "hepmc" / kind for kind in ("m", "v", "s")}
        self.dataset = self.path / "particle_dataset"
        self.plots = self.path / "plots"
        self.log = self.path / "logs" / f"task_{task}.log"
        self.config = self.path / "config.yml"
        self.task_info = self.path / "tasks" / f"task_{task}.jsonl"

    def make(self):
        for directory in (*self.hepmc.values(), self.log.parent, self.task_info.parent):
            directory.mkdir(parents=True, exist_ok=True)

    def make_control(self, name):
        """
        Make hepmc_<name>, for the medium events of a control, and return its directory m. It links to the pp references and
        soft events of hepmc, so that combine_events.py and the analysis scripts can read it in place of hepmc.
        """
        directory = self.path / f"hepmc_{name}"
        (directory / "m").mkdir(parents=True, exist_ok=True)
        for kind in ("v", "s"):
            try:
                (directory / kind).symlink_to(Path("..") / "hepmc" / kind)  # relative: a run can be moved as a whole
            except FileExistsError:
                pass  # made by another task
        return directory / "m"

    def count_plots(self):
        return sum(1 for _ in self.plots.glob("*.png"))

    def reserve_plot(self, name, max_plots):
        """
        The path to save plot `name` (a .png) to, or None if the run has max_plots already. A plot saved before under this name is
        replaced. The path is reserved with an empty file and counted after that, so that the limit also holds for workers and
        tasks that save at the same time.
        """
        path = self.plots / name
        if path.exists():
            return path
        if self.count_plots() >= max_plots:
            return None
        self.plots.mkdir(exist_ok=True)
        path.touch()
        if self.count_plots() > max_plots:
            path.unlink()
            return None
        return path

    def install_config(self, config_path):
        """
        Copy config_path to config.yml of the run, unless it is there already. Raises RunConflict if the one there differs
        in content (comments and layout do not count). The copy appears whole or not at all (a hard link of a complete
        temporary copy), so that tasks starting together agree on it.
        """
        handle, temporary = tempfile.mkstemp(dir=self.path, prefix=".config.yml.")
        os.close(handle)
        temporary = Path(temporary)
        shutil.copyfile(config_path, temporary)
        try:
            os.link(temporary, self.config)
        except FileExistsError:
            pass
        finally:
            temporary.unlink()
        with open(config_path) as f:
            ours = yaml.safe_load(f)
        with open(self.config) as f:
            theirs = yaml.safe_load(f)
        if ours != theirs:
            raise RunConflict(f"{self.config} differs from {config_path}: use another --run-name, or the same configuration.")

    def write_task_info(self, seeds, config_path, project_path, seed_source="config", hard_process=None):
        """
        Append a line to tasks/task_<n>.jsonl: a task started again (e.g. locally, as task 0 with a random seed) keeps the
        record of the earlier start. hard_process: pythia.process_settings(). Uncommitted changes go to tasks/diff_<hash>.diff, shared by the tasks with the same.
        """
        commit, diff = git_state(project_path)
        diff_file = None
        if diff:
            diff_file = self.task_info.parent / f"diff_{hashlib.sha1(diff.encode()).hexdigest()[:12]}.diff"
            if not diff_file.exists():
                diff_file.write_text(diff)
        info = {
            "run": self.name, "task": self.task, "config": str(config_path),
            "seed": seeds.seed, "seed_source": seed_source, "medium_seed": seeds.medium_seed, "num_hard": seeds.num_hard,
            "pythia_seeds": [seeds.pythia_seed(0), seeds.pythia_seed(seeds.num_hard - 1)] if seeds.num_hard else [],
            "git_commit": commit, "git_dirty": bool(diff), "git_diff": diff_file.name if diff_file else None,
            "host": socket.gethostname(), "start": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "argv": sys.argv, "slurm": {k: os.environ[k] for k in SLURM_VARIABLES if k in os.environ},
            "hard_process": hard_process,
        }
        with open(self.task_info, "a") as f:
            f.write(json.dumps(info) + "\n")
        return info


class EventFailures:
    """
    The failed hard events of a task. A failed event (an exception in it) is logged and skipped. Too many failures end the
    task, since a systematic error would fail every event of a long job: at least min_failures, and more than max_fraction
    of the events finished. Hadronization failures are not counted: the event is dropped as before, and it is not an error.
    """

    def __init__(self, min_failures=10, max_fraction=0.1):
        self.min_failures, self.max_fraction = min_failures, max_fraction
        self.finished = self.failed = 0

    def record(self, failed):
        self.finished += 1
        self.failed += bool(failed)

    @property
    def too_many(self):
        return self.failed >= self.min_failures and self.failed > self.max_fraction * self.finished


def git_state(project_path):
    """(commit, diff of tracked files against it) of the checkout, or (None, "") outside of one or without git."""
    def git(*args):
        return subprocess.run(["git", "-C", str(project_path), *args], capture_output=True, text=True, check=True).stdout
    try:
        return git("rev-parse", "HEAD").strip(), git("diff", "HEAD")
    except (OSError, subprocess.CalledProcessError):
        return None, ""
