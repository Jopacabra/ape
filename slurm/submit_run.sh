#!/bin/bash
# Submit a run on NMSU Discovery: the job for its cross section (cross_section.sbatch) and its events (discovery_array.sbatch), with the same
# configuration and from the same checkout. From the root of the checkout:
#     slurm/submit_run.sh runs/tauf_g2.yml [options of sbatch for the array, e.g. --array=0-4 --time=12:00:00]
# RUN_NAME, RESULTS_DIR, APE_ENV and PRECISION are passed on if they are set, see the two files. More tasks of the same run later: submit
# discovery_array.sbatch alone, the cross section stays valid.
set -eo pipefail

CONFIG=${1:?usage: slurm/submit_run.sh path/to/run.yml [sbatch options of the array]}
shift
if [ ! -f "$CONFIG" ]; then
    echo "No configuration $CONFIG." >&2
    exit 1
fi
if [ ! -f evolve_jet.py ] || [ ! -f cross_section.py ]; then
    echo "Submit from the root of the checkout: no evolve_jet.py or cross_section.py in $PWD." >&2
    exit 1
fi
export CONFIG
sbatch --export=ALL slurm/cross_section.sbatch
sbatch --export=ALL "$@" slurm/discovery_array.sbatch
