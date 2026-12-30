#!/bin/bash
# All standard analyses of a run (analysis/run_analysis.py) as one job on the normal partition of NMSU Discovery: hadron R_AA, jet R_AA, intrajet v_1,
# signed Delta j and signed EEC. From the root of the checkout, with the HepMC directory of the run:
#     sbatch slurm/analysis.sbatch /fs1/scratch/$USER/ape_results/<run name>/hepmc [options of run_analysis.py, e.g. --label "30-50%, tauf"]
# Features, plots and logs go next to it, to <run name>/analysis/. Submit it after the events, and after cross_section.sbatch for the hadron R_AA with
# soft particles. APE_ENV: conda environment, default ape.
#
# Time, estimated from a laptop (2026-12-30, 2000 hard events with one hadronization each, gzipped: 160 s of CPU time for all analyses), with 24 CPUs at
# half its speed: about 11 min per 100k hard events, not counting slower access to many small files. Not yet timed on Discovery. Memory: at most 0.25 GB
# per process there. It counts as one of the 10 running jobs per user.
#
#SBATCH --job-name=ape_analysis
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem-per-cpu=1G
#SBATCH --time=06:00:00
#SBATCH --output=ape_analysis_%j.out

set -eo pipefail  # not -u: conda's activation scripts read unset variables

if [ $# -eq 0 ]; then
    echo "usage: sbatch slurm/analysis.sbatch path/to/<run name>/hepmc [options of analysis/run_analysis.py]" >&2
    exit 1
fi
cd "${SLURM_SUBMIT_DIR:?not in a SLURM job}"
if [ ! -f analysis/run_analysis.py ]; then
    echo "Submit from the root of the checkout: no analysis/run_analysis.py in $PWD." >&2
    exit 1
fi

module load conda
eval "$(conda shell.bash hook)"  # conda activate also where the module does not define the conda shell function
conda activate "${APE_ENV:-ape}"

python analysis/run_analysis.py "$@"
