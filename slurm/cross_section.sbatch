#!/bin/bash
# The cross section of the hard process of a run, with Pythia alone (cross_section.py), on the normal partition of NMSU Discovery. One job per run,
# besides its events (discovery_array.sbatch): slurm/submit_run.sh submits both. Alone, from the root of the checkout:
#     sbatch --export=ALL,CONFIG=runs/tauf_g2.yml slurm/cross_section.sbatch
# With the same CONFIG, RUN_NAME, RESULTS_DIR and APE_ENV as the events. It writes $RESULTS_DIR/<run name>/cross_section.json, and may run before,
# during or after them, but with the same version of the code: cross_section.load compares the settings of Pythia. PRECISION: relative error, default 0.003.
#
# Time, estimated from a laptop (2026-12-29, |y| and boost < 0.1, 0.3%), with 24 CPUs at half its speed: 6 min for pTHat 10 - 360 GeV, 15 min for 2 - 10,
# 45 min for 1 - 200. It grows as 1 / PRECISION^2. Not yet timed on Discovery. It counts as one of the 10 running jobs per user.
#
#SBATCH --job-name=ape_sigma
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem-per-cpu=1G
#SBATCH --time=06:00:00
#SBATCH --output=ape_sigma_%j.out

set -eo pipefail  # not -u: conda's activation scripts read unset variables

: "${CONFIG:?set the configuration: sbatch --export=ALL,CONFIG=path/to/run.yml slurm/cross_section.sbatch}"
RESULTS_DIR=${RESULTS_DIR:-/scratch/$USER/ape_results}

cd "${SLURM_SUBMIT_DIR:?not in a SLURM job}"
if [ ! -f cross_section.py ]; then
    echo "Submit from the root of the checkout: no cross_section.py in $PWD." >&2
    exit 1
fi

module load conda
eval "$(conda shell.bash hook)"  # conda activate also where the module does not define the conda shell function
conda activate "${APE_ENV:-ape}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

args=(--config "$CONFIG" --results-dir "$RESULTS_DIR" --precision "${PRECISION:-0.003}" --workers "$SLURM_CPUS_PER_TASK")
if [ -n "${RUN_NAME:-}" ]; then
    args+=(--run-name "$RUN_NAME")
fi
python cross_section.py "${args[@]}"
