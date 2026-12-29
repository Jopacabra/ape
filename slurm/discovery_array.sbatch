#!/bin/bash
# One run of evolve_jet.py (one configuration) as a SLURM job array on the normal partition of NMSU Discovery
# (https://hpc.nmsu.edu/discovery/).
#
# Submit from the root of the checkout to run, with the configuration of the run:
#     slurm/submit_run.sh runs/tauf_g2.yml          this array, and the job for the cross section (cross_section.sbatch)
#     sbatch --export=ALL,CONFIG=runs/tauf_g2.yml slurm/discovery_array.sbatch          this array alone
# Optional variables: RUN_NAME (default: the configuration's file name), RESULTS_DIR (default: /scratch/$USER/ape_results),
# APE_ENV (conda environment, default: ape). The output goes to $RESULTS_DIR/<run name>/, see run_setup.py; SLURM's own
# output file (ape_<job>_<task>.out, in the submission directory) holds the same log as logs/task_<n>.log.
#
# Each array task is task $SLURM_ARRAY_TASK_ID of the run and makes mode.NUM_HARD hard events. In the configuration set:
#     mode.SEED             a fixed value: a task submitted again then replaces its events instead of adding others
#     mode.MAX_WORKERS      0: one worker per CPU of the task ($SLURM_CPUS_PER_TASK)
#     mode.PARALLEL_EVENTS  True: whole hard events per worker, without waiting at the end of each round
#     mode.EVENT            the stored hydro file, absolute or relative to the checkout's root
#     mode.NUM_HARD         what fits in --time, see the sizing below
# More events: submit this array alone again, with the same configuration and other task numbers, e.g. --array=10-19.
#
# A task that SLURM marks FAILED (exit status 1) skipped failed hard events, or ended early: after 10 failed events that
# are more than 10% of those finished, or when a worker died (often memory: raise --mem-per-cpu). Its log says which
# ("failed and is skipped", "ending the task", BrokenProcessPool), and its finished events are kept. With a fixed SEED,
# submitting that task again (--array=<n>) makes the same hard scatterings and replaces its files.
#
# Limits of normal (hpc.nmsu.edu/discovery/home/partitions/ and /slurm/qos/, read 2026-12-20): at most 10 running and 20
# submitted jobs per user, each array task counting as one, so an array has at most 20 tasks (fewer if other jobs are
# queued) of which 10 run; walltime at most 7-01:00:00, default 1 minute. A CPU is a hyperthread, 2 per core. Its nodes
# have 28 to 124 CPUs and 49 GB or more; GPU nodes are in normal too, and no feature excludes them.
#
# Sizing, measured 2026-12-20 on a laptop (pbpb_30_50_cent_10k, tauf_aniso with VACUUM, flow_sampled, PTHATMIN 1, 60
# events): 3.4 s per hard event per worker, at most 0.51 GB per process. Workers are forked and share the medium at first
# (0.69 GB for all 3 then), but shared pages become private as they are touched: plan ~0.5 GB per worker, plus the main
# process. On a hyperthread of an older node expect ~2x the time per event, so ~10k events per hour for 24 CPUs. Time the
# first run (the log has a line per event) before choosing NUM_HARD.
#
#SBATCH --job-name=ape
#SBATCH --partition=normal
#SBATCH --array=0-9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem-per-cpu=1G
#SBATCH --time=1-00:00:00
#SBATCH --output=ape_%A_%a.out
#
# --cpus-per-task=24 fits every CPU node of normal (28 CPUs and up); more CPUs per task fit fewer nodes. --mem-per-cpu=1G
# is twice the measured ~0.5 GB per worker. --array=0-9 runs all 10 tasks at once; 0-19%10 queues 20 if nothing else is.

set -eo pipefail  # not -u: conda's activation scripts read unset variables

: "${CONFIG:?set the configuration: sbatch --export=ALL,CONFIG=path/to/run.yml slurm/discovery_array.sbatch}"
RESULTS_DIR=${RESULTS_DIR:-/scratch/$USER/ape_results}

cd "${SLURM_SUBMIT_DIR:?not in a SLURM job}"  # relative paths of the configuration (mode.EVENT) are relative to the root
if [ ! -f evolve_jet.py ]; then
    echo "Submit from the root of the checkout: no evolve_jet.py in $PWD." >&2
    exit 1
fi

module load conda
eval "$(conda shell.bash hook)"  # conda activate also where the module does not define the conda shell function
conda activate "${APE_ENV:-ape}"

# One thread per worker: numerical libraries would otherwise start one per CPU of the node in every worker.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

echo "Task ${SLURM_ARRAY_TASK_ID} of array job ${SLURM_ARRAY_JOB_ID} on $(hostname), ${SLURM_CPUS_PER_TASK} CPUs, $(date)"
args=(--config "$CONFIG" --results-dir "$RESULTS_DIR" --task "${SLURM_ARRAY_TASK_ID:?not a job array}")
if [ -n "${RUN_NAME:-}" ]; then
    args+=(--run-name "$RUN_NAME")
fi
python evolve_jet.py "${args[@]}"
echo "Task ${SLURM_ARRAY_TASK_ID} ended $(date)"
