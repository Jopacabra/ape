"""
All standard analyses of a run in one go: hadron R_AA, jet R_AA, intrajet v_1, signed per-particle Delta j and the signed EEC, from its HepMC files
to the plots.

    python analysis/run_analysis.py /fs1/scratch/<user>/ape_results/<run>/hepmc          here
    sbatch slurm/analysis.sbatch /fs1/scratch/<user>/ape_results/<run>/hepmc             as a job on Discovery, same options

The output goes next to the HepMC files, so it needs no path: <run>/hepmc -> <run>/analysis, and for a control <run>/hepmc_keep -> <run>/analysis_keep:

    features/<analysis>/    the features of stage 1
    plots/<analysis>/       the plots of stage 2
    logs/<analysis>_stage<n>.log
    analysis.json           what was run: HepMC directory, number of files, git commit, result of each analysis

Running it again replaces these files. --plots-only makes only the plots again, from the features that are there, after a change of a stage 2.

It runs the scripts <name>_stage1.py and <name>_stage2.py of this directory one after another, each stage 1 with all workers, and hands them their
directories in the environment (APE_HEPMC_DIR, APE_FEATURE_DIR, APE_PLOT_DIR, APE_LABEL, APE_INCLUDE_SOFT). All other settings (cuts, bins, modes, the
data shown) are those at the top of each script. An analysis that fails does not stop the others; the exit status is then 1.
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import cross_section
import run_setup

ANALYSES = {   # name -> prefix of its scripts
    "hadron_raa": "RAA",
    "jet_raa": "RAA_jet",
    "intrajet_v1": "intrajet_vn",
    "signed_delta_j": "signed_delta_j_per_particle",
    "signed_eec": "signed_eec",
}
NEED_SOFT = ("signed_delta_j", "signed_eec")   # psi2_source "soft": the event plane comes from the soft events
MAX_FAILED = 0.01                              # an analysis that lost more than this fraction of a case's files counts as failed


def find_hepmc_dir(path):
    """The directory with m/ and v/: path itself, or hepmc/ in it if path is that of a run."""
    path = Path(path).resolve()
    for candidate in (path, path / "hepmc"):
        if (candidate / "m").is_dir() and (candidate / "v").is_dir():
            return candidate
    raise SystemExit(f"No HepMC output in {path}: it needs the directories m and v.")


def count_files(directory):
    """The number of HepMC files that the scripts read there (combine_events.hepmc_files, which can't be imported without a configuration)."""
    if not directory.is_dir():
        return 0
    return sum(e.name.endswith((".dat", ".dat.gz")) and not e.name.startswith(".") for e in os.scandir(directory))


def default_out_dir(hepmc_dir):
    """<run>/hepmc -> <run>/analysis, <run>/hepmc_<control> -> <run>/analysis_<control>."""
    name = hepmc_dir.name
    suffix = name[len("hepmc"):] if name.startswith("hepmc") else f"_{name}"
    return hepmc_dir.parent / f"analysis{suffix}"


def default_label(hepmc_dir):
    """The name of the run, with that of the control."""
    control = default_out_dir(hepmc_dir).name[len("analysis"):].strip("_")
    return hepmc_dir.parent.name + (f" ({control})" if control else "")


def lost_files(feature_dir, since):
    """The largest fraction of failed files (or events) in the statistics that stage 1 wrote after `since`. The scripts skip these files silently."""
    worst = 0.0
    for path in feature_dir.rglob("stats_*.json"):
        if path.stat().st_mtime < since:
            continue
        stats = json.loads(path.read_text())
        # signed_*: failed_files for files, and events and failed for hadronizations. The others: files and failed
        read = stats.get("files", stats.get("events", 0))
        failed_files, failed = stats.get("failed_files", 0), stats.get("failed", 0)
        if failed_files and not read:
            return 1.0
        if read:
            worst = max(worst, (failed_files + failed) / (read + failed_files))
    return worst


def run_script(script, args, env, log):
    """Runs a script of this directory with its output in the file `log`. Returns whether it succeeded."""
    with open(log, "w") as f:
        code = subprocess.run([sys.executable, "-u", script, *args], cwd=HERE, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    if code:
        print(f"    FAILED with status {code}, see {log}:")
        print("".join(f"      {line}\n" for line in log.read_text(errors="replace").splitlines()[-8:]), end="", flush=True)
    return code == 0


def analyse(name, out_dir, env, workers, plots_only):
    """Both stages of one analysis. Returns (status, plots made)."""
    features, plots, logs = out_dir / "features" / name, out_dir / "plots" / name, out_dir / "logs"
    for directory in (features, plots, logs):
        directory.mkdir(parents=True, exist_ok=True)
    env = {**env, "APE_FEATURE_DIR": str(features), "APE_PLOT_DIR": str(plots), "MPLBACKEND": "Agg"}
    lost = 0.0
    if not plots_only:
        start = time.time()
        one_thread = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}   # per worker
        if not run_script(f"{ANALYSES[name]}_stage1.py", [str(workers)], {**env, **one_thread}, logs / f"{name}_stage1.log"):
            return "stage 1 failed", []
        lost = lost_files(features, start - 2)   # - 2: coarse time stamps of file systems
        print(f"    stage 1: {time.time() - start:.0f} s" + (f", {lost:.2%} of the files or events FAILED, see stats_*.json" if lost else ""), flush=True)
    start = time.time()
    if not run_script(f"{ANALYSES[name]}_stage2.py", [], env, logs / f"{name}_stage2.log"):
        return "stage 2 failed", []
    made = sorted(p for p in plots.glob("*.png") if p.stat().st_mtime >= start - 2)
    print(f"    stage 2: {time.time() - start:.0f} s, {len(made)} plots", flush=True)
    return (f"{lost:.1%} of the files or events failed" if lost > MAX_FAILED else "ok"), made


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="All standard analyses of a run, from its HepMC files to the plots.")
    parser.add_argument("hepmc_dir", help="directory with m/, v/ and s/ (<run>/hepmc or <run>/hepmc_<control>), or the directory of the run")
    parser.add_argument("--out", help="output directory; default: next to hepmc_dir, <run>/analysis or <run>/analysis_<control>")
    parser.add_argument("--label", help="name of the run in the plots; default: that of its directory")
    parser.add_argument("--only", nargs="+", choices=ANALYSES, metavar="ANALYSIS", default=list(ANALYSES),
                        help=f"only these analyses: {', '.join(ANALYSES)}")
    parser.add_argument("--plots-only", action="store_true", help="only stage 2, from the features of an earlier run")
    parser.add_argument("--workers", type=int, default=None, help="processes of stage 1; default: $SLURM_CPUS_PER_TASK or all cores")
    args = parser.parse_args(argv)
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be 1 or more")
    return args


def main(argv=None):
    args = parse_args(argv)
    hepmc_dir = find_hepmc_dir(args.hepmc_dir)
    out_dir = Path(args.out).resolve() if args.out else default_out_dir(hepmc_dir)
    label = args.label or default_label(hepmc_dir)
    workers = args.workers or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))
    n_files = {case: count_files(hepmc_dir / case) for case in ("m", "v", "s")}
    if not n_files["m"] or not n_files["v"]:
        raise SystemExit(f"No HepMC files in {hepmc_dir}/m or {hepmc_dir}/v.")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"HepMC files: {hepmc_dir} ({', '.join(f'{n} in {case}/' for case, n in n_files.items())})\nOutput:      {out_dir}\nLabel:       {label}\n"
          f"Workers:     {workers}")

    # APE's modules need a valid configuration to be imported, but the analyses use nothing from it. The template is always there, and that of the run may
    # be too old for this version of the code.
    env = {"APE_CONFIG": str(HERE.parent / "config.yml"), **os.environ, "APE_HEPMC_DIR": str(hepmc_dir), "APE_LABEL": label, "APE_INCLUDE_SOFT": "1"}
    notes = []
    if not n_files["s"]:
        env["APE_INCLUDE_SOFT"] = "0"
        notes.append("No soft events in s/: hadron R_AA of the hard events alone.")
    elif not (cross_section.run_dir_of(hepmc_dir) / cross_section.FILE_NAME).exists():
        env["APE_INCLUDE_SOFT"] = "0"
        notes.append(f"No {cross_section.FILE_NAME} of the run: hadron R_AA of the hard events alone. For the curve with soft particles, make it with "
                     "cross_section.py, then --only hadron_raa --plots-only.")

    results = {}
    for name in args.only:
        print(f"\n{name}", flush=True)
        if name in NEED_SOFT and not n_files["s"]:
            status, made = "not run: no soft events in s/ for the event plane, set psi2_source in its stage 1", []
            print(f"    {status}")
        else:
            script_env = dict(env, APE_LABEL=f"APE {label}") if name in ("hadron_raa", "jet_raa") else env   # in a legend with data
            status, made = analyse(name, out_dir, script_env, workers, args.plots_only)
        results[name] = {"status": status, "plots": [str(p.relative_to(out_dir)) for p in made]}

    commit, diff = run_setup.git_state(str(HERE.parent))
    record = {"hepmc_dir": str(hepmc_dir), "files": n_files, "label": label, "plots_only": args.plots_only, "git_commit": commit, "git_dirty": bool(diff),
              "written": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "notes": notes, "analyses": results}
    (out_dir / "analysis.json").write_text(json.dumps(record, indent=1) + "\n")

    print("\nSummary")
    for name, result in results.items():
        print(f"  {name:<15} {result['status']}")
    for note in notes:
        print(f"  Note: {note}")
    print(f"  Plots: {out_dir / 'plots'}")
    return 0 if all(r["status"] == "ok" for r in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
