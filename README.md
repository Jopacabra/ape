# Anisotropic Parton Evolution (APE)

APE is a Monte Carlo event generator for jets in heavy-ion collisions. It generates hard scatterings from Pythia (and optionally part of their vacuum shower), 
evolves their partons in a hydrodynamic medium, and hadronizes the result using Pythia's string hadronization and/or perturbative fragmentation functions.
Every event comes with its own pp reference, generated from the same hard scattering. The primary event output format is HepMC3.

This `tauf_shower` branch is a prototype of a sort of "**formation-time ordered shower**": vacuum and medium-induced radiation come from the same kind of calculation, a
single emitter at first order in opacity (GLV), and are ordered by the same clock, the formation time of the gluons in the soft approximation. Note that this branch employed
the use of Large Language Models for coding tasks -- see [AI Usage](#ai-usage).

**Status:** research code under active development.

**Contents:** [Physics](#physics) · [Installation](#installation) · [Quick start](#quick-start) · [Configuration](#configuration) ·
[Output](#output) · [Running on a cluster](#running-on-a-cluster) · [Analysis](#analysis) · [Tests and validation](#tests-and-validation) ·
[Code layout](#code-layout) · [AI Usage](#ai-usage) · [Citation](#citation)

## Physics

An event in APE has these general sections:

1. **Medium.** Production of a soft event background. For the Duke-QCD event generator, the workflow is: Trento initial conditions, freestreaming, viscous 2+1D hydrodynamics (osu-hydro), Cooper-Frye sampling (frzout) and UrQMD. A osu-hydro output can be
   used, and simple analytic media (e.g. a brick, a flowing slab, etc.) are built in for testing.
2. **Hard scattering.** Pythia 8 makes a dijet or photon-jet event at a production point sampled from the medium.
3. **Evolution in the medium.** Every parton moves through the medium in small time steps, and
   - *radiates*. It carries a table of the gluons it is expected to emit, in cells of transverse momentum, azimuth and energy. The table holds
     the vacuum spectrum $N_0$ and collects the medium-induced spectrum $N_1$ along the path, with corrections from the flow
     ([arXiv:2406.14628](https://arxiv.org/abs/2406.14628)). A cell is turned into actual gluons only once they have had time to form, so that the two
     spectra interfere as in GLV. Emitted partons are evolved in the same way.
   - *scatters elastically* on the same static centres as in the radiation, with sampled momentum transfers and the drift caused by the flow.
   - *thermalizes*, if enabled, once it is soft in the rest frame of the fluid. It then moves with the fluid to the end of the medium.
4. **pp reference.** The same hard scattering goes through the same vacuum shower without a medium, so that errors of the shower model largely cancel in
   ratios such as $R_{AA}$.
5. **Hadronization** with Pythia's Lund strings. Fragmentation functions (LHAPDF) can be evaluated for each parton as well.

One running coupling is used at every vertex. For scatterings on the medium it freezes at `ALPHA_MAX`, the free parameter of the model.

The vacuum shower can be made in two ways:

| Mode | Settings | Vacuum radiation |
|---|---|---|
<<<<<<< HEAD
<<<<<<< HEAD
| **"GLV" Shower** (as in `config.yml`) | `SHOWER: False`, `VACUUM: True`, `N0_SOFT: True` | APE makes the whole shower, from the hard process on, in the same soft approximation as $N_1$. |
| **"GLV"/Pythia hybrid shower** | `SHOWER: True`, `FSR_TAUF_VETO: True`, `VACUUM: True`, `N0_SOFT: False` | Pythia makes what forms before the medium starts, APE does the rest, but does not employ the soft approximation for $N_0$ for consistency with Pythia's shower. |
=======
| **Shells only** (as in `config.yml`) | `SHOWER: False`, `VACUUM: True`, `N0_SOFT: True` | APE makes the whole shower, from the hard process on, in the same soft approximation as $N_1$ |
| **Hybrid with Pythia** | `SHOWER: True`, `FSR_TAUF_VETO: True`, `VACUUM: True`, `N0_SOFT: False` | Pythia makes what forms before the medium starts, APE the rest. It runs, but has not been validated with the present settings |
>>>>>>> ccf7440 (docs: the hybrid with Pythia's shower runs again; species and flavours.)
=======
| **"GLV" Shower** (as in `config.yml`) | `SHOWER: False`, `VACUUM: True`, `N0_SOFT: True` | APE makes the whole shower, from the hard process on, in the same soft approximation as $N_1$. |
| **"GLV"/Pythia hybrid shower** | `SHOWER: True`, `FSR_TAUF_VETO: True`, `VACUUM: True`, `N0_SOFT: False` | Pythia makes what forms before the medium starts, APE does the rest, but does not employ the soft approximation for $N_0$ for consistency with Pythia's shower. |
>>>>>>> 3503302 (docs: accepted flavours of the hybrid, accepted for now and to be revisited.)

The model aims for consistent physics from simple ingredients, not for agreement with Pythia: comparisons with Pythia and pp data are diagnostics, and
nothing is tuned to them. [`claude_docs/tauf_shower_overview.md`](claude_docs/tauf_shower_overview.md) introduces the model and its limits.

## Installation

The scripts in `local/` are written for Ubuntu. They install everything into a conda environment called `ape`.

```bash
git clone --recurse-submodules --branch tauf_shower https://github.com/Jopacabra/ape.git
cd ape

bash local/install_miniconda.sh      # only if you have no conda. Restart the terminal afterwards
bash local/ubuntu_prereqs.sh         # compilers, CMake, Boost, HDF5 (asks for sudo)
bash local/ubuntu_conda.sh           # the environment and the fragmentation functions. Can take more than an hour
bash local/ubuntu_install_duke.sh    # builds the medium codes below into the environment
conda activate ape
```

If you cloned without `--recurse-submodules`, run `git submodule update --init --recursive` before the last script.

**The environment** has Python 3.12 with numpy, scipy, cython, h5py, pandas, pyyaml, pyarrow, matplotlib and jupyter, and Pythia 8, LHAPDF, FastJet and pyhepmc with
their Python interfaces. The string hadronization does not need LHAPDF; `jet.hadronization.FRAG` uses its set `JAM20-SIDIS_FF_hadron_nlo`.

**The medium codes** are submodules: [trento](https://github.com/Jopacabra/trento), [freestream](https://github.com/Duke-QCD/freestream),
[osu-hydro](https://github.com/Jopacabra/osu-hydro), [frzout](https://github.com/Duke-QCD/frzout),
[urqmd-afterburner](https://github.com/jbernhard/urqmd-afterburner) and [hic](https://github.com/Duke-QCD/hic). They need C, C++ and Fortran compilers. If CMake
finds no Fortran compiler, install `gfortran`.

## Quick start

There is no default configuration: copy the template and edit the copy. Run everything from the root of the repository.

```bash
mkdir -p runs
cp config.yml runs/brick.yml
```

For a first test, set these in `runs/brick.yml`:

```yaml
mode:
      NUM_HARD: 5     # hard events
      EVENT: brick    # a uniform, static medium: needs no hydro
      MAX_WORKERS: 4  # worker processes. The template's 0 takes every CPU: allow about 0.5 GB of memory for each
```

The template's own `EVENT` is the path of a saved hydro event, which is not part of the repository. Then run:

```bash
conda activate ape
python evolve_jet.py --config runs/brick.yml
```

This takes less than a minute. The output is in `results/brick/`. Look into `results/brick/logs/task_0.log` for errors: an exception while a parton is evolved is logged and ends the
evolution of that parton, but not the run.

Two warnings in the log are normal: `BEAM REMNANT REQUIRED` (an extra parton closes the colours of the event for the hadronization), and, for analytic media, that there are
no soft particles.

### With a hydrodynamic medium

- **New medium:** `EVENT: Duke` makes one fluctuating event and `EVENT: Duke_avg` one with initial conditions averaged over many trento events. This is slow. The
  collision system, impact parameter and transport coefficients are set in `soft_transport`. With `KEEP_EVENT: True` the medium is saved in
  `stored_events/<Duke or Duke_avg>/event_<nn>/`. Don't use `KEEP_EVENT` in a job array: tasks can race for the same directory.
- **Saved medium:** `EVENT: stored_events/Duke_avg/event_00/viscous_14_moments_evo.dat`. The other files in its directory (`observables.json`,
  `particles_out.dat`) provide the properties and soft particles of the medium.
- **More soft particles for a saved medium,** without running the hydro again: `python tools/resample_soft.py SOURCE_DIR OUT_DIR --samples 2000`.

## Configuration

[`config.yml`](config.yml) describes every option. It is only a template and never read. The configuration of a run is the first of:

1. the file given with `--config`,
2. the file named by the environment variable `APE_CONFIG`,
3. `/srv/scratch/user_config.yml` (for containers),
4. `user_config.yml` in the root of the repository.

**Everything else that uses APE's modules needs a configuration too:** `combine_events.py`, the scripts in `analysis/` and the tests. They have no `--config`, so
set the variable (or keep a `user_config.yml`):

```bash
export APE_CONFIG=$PWD/runs/brick.yml
```

The options you are most likely to change:

| Option | Meaning |
|---|---|
| `mode.EVENT` | The medium: path of a saved one, `Duke`, `Duke_avg`, or an analytic one (`brick`, `BI-brick`, `slab`, ..., see `media.ANALYTIC`) |
| `mode.NUM_HARD` | Hard events per task |
| `mode.SEED` | Seed of the run. Set it for productions |
| `mode.MAX_WORKERS` | Worker processes. 0: as many as SLURM gives, else one per CPU. Allow about 0.5 GB of memory for each |
| `mode.PARALLEL_EVENTS` | `True`: each worker evolves whole events. `False`: the partons of one event are evolved in parallel |
| `jet.pythia.TYPE` | `dijet` or `gamma-jet` sets the hardQCD processes available to Pythia for the hard scattering. |
| `jet.pythia.PTHATMIN`, `PTHATMAX`, `BIAS_POWER` | Range and bias of the hard scattering's $\hat{p}_T$. Events are weighted, see [Output](#output) |
| `jet.pythia.SHOWER`, `jet.tauf.VACUUM`, `jet.tauf.N0_SOFT` | The mode of the vacuum shower, see [Physics](#physics) |
| `jet.RAD_MODEL` | `tauf_aniso`: the shower described here (`tauf_aniso_nn` in configs from before 2026-12-28). `None`: no radiation |
| `jet.COL_MODEL` | `flow_sampled` (standard), `flow_sampled_exact` (all orders in $q/E$), `flow` (mean drift only) or `None` |
| `jet.FLOW` | `full`: partons see the flow of the medium. `isotropic`: none across each parton, at the same scattering rate, as a baseline for effects of the flow on directions. `none`: no transverse flow at all, for the scattering rate and thermalized partons too; needs its own `ALPHA_MAX` |
| `jet.hadronization.REPEAT` | String hadronizations of each hard event |
| `global_constants.ALPHA_MAX` | The coupling to the medium |
| `global_constants.ROOT_S` | Collision energy per nucleon pair. Also change `soft_transport.trento.CROSS_SECTION` |

Some blocks are optional, and their defaults in `config.py` can differ from the template. In particular, vacuum radiation in the shells is off if
`jet.tauf.VACUUM` is missing. Start from a copy of the template.

## Output

A **run** is one configuration and a name, by default that of the configuration file (`--run-name` changes it, `--results-dir` the parent directory). Any number
of **tasks** (`--task N`) add events to the same run, each with its own random numbers. A task with a different configuration refuses to start.

```
results/<run name>/
    config.yml                  the configuration of the run
    hepmc/m/<label>.dat         a hard event after the medium
    hepmc/v/vac_<label>.dat     its pp reference
    hepmc/s/<medium_id>.dat     the soft particles of the medium, shared by its hard events (hydrodynamic media only)
    hepmc_<control>/            with jet.thermalization.CONTROLS: the same events with other directions of the thermalized partons
    particle_dataset/           with mode.WRITE_DATAFRAME: the partons, as parquet
    logs/task_<n>.log           the log of each task
    tasks/task_<n>.jsonl        seeds, git commit and host of each task
```

- The files are HepMC3 and can be read alone with Rivet or pyhepmc. Each contains one event per hadronization, or per soft sample in `s/`. `event_output.py`
  documents their attributes.
- **Use the event weights.** Hard events are generated with a bias in $\hat{p}_T$, and the hadronizations of one hard event share its weight.
- With a fixed `SEED`, running a task again makes the same hard scatterings and replaces its files. Other task numbers add new events.
- `evolve_jet.py` exits with a non-zero status if a hard event failed or the task ended early. Events that cannot be hadronized (none in the
  standard mode so far) are only logged, and have no files.

`combine_events.py` puts hard and soft particles together into whole collisions, for example for Rivet (installed separately), without storing them:

```bash
mkfifo /tmp/ape_aa.hepmc
python combine_events.py results/<run name>/hepmc /tmp/ape_aa.hepmc --stream aa --centrality 40 &
rivet -a ANALYSIS:cent=GEN /tmp/ape_aa.hepmc
```

Its other streams are `truth` (hard events only), `pp` and `soft`. The streams `aa` and `soft` need the soft particles of a hydrodynamic medium. All need a
configuration, see [Configuration](#configuration).

## Running on a cluster

`slurm/discovery_array.sbatch` runs one configuration as a SLURM job array, on the `normal` partition of NMSU's Discovery cluster:

```bash
slurm/submit_run.sh runs/X.yml       # the array, and a job for the cross section of the run
sbatch --export=ALL,CONFIG=runs/X.yml slurm/discovery_array.sbatch      # the array alone, e.g. for more events
```

Its header explains which settings to use, the limits of the partition, and how to estimate the size of the jobs. For another cluster, adapt the `#SBATCH`
lines and the loading of conda.

**Cross section.** Absolute yields, and curves with the soft particles of the medium, need the cross section of the hard process. It is not in the events: `cross_section.py` makes it from
Pythia alone, for runs without Pythia's shower, and writes `cross_section.json` in the run's directory. The analysis scripts and `combine_events.py` read it there. It can also run locally, at any time:

```bash
python cross_section.py --config runs/X.yml       # to 0.3%; hours of CPU time. --precision 0.02 takes minutes
```

The files in `osg/`, for the Open Science Grid, are **out of date** and do not work with this version: they call a script that no longer exists.

## Analysis

The scripts in `analysis/` make jet and hadron observables from the HepMC files:

| Script | Observable |
|---|---|
| `RAA_stage1.py`, `RAA_stage2.py` | $R_{AA}$ of hadrons |
| `RAA_jet_stage1.py`, `RAA_jet_stage2.py` | $R_{AA}$ of jets |
| `vn_chargedparticles_stage1.py`, `_stage2.py` | $v_n(p_T)$ of charged hadrons |
| `intrajet_vn_stage1.py`, `_stage2.py` | Azimuthal anisotropy inside of jets |
| `signed_delta_j_per_particle_stage1.py`, `_stage2.py` | Signed deflection of jet constituents relative to the event plane |
| `signed_eec_stage1.py`, `_stage2.py` | Signed energy-energy correlator of jets |
| `signed_aco_gammajet.py`, `signed_delta_j.py`, `jet_deltaphi_deltaeta.py`, `N_PID.py` | Photon-jet acoplanarity, jet deflection, jet shapes in $(\Delta\phi, \Delta\eta)$, particle content |

**All standard analyses of a run in one go** (both $R_{AA}$, intrajet $v_1$, signed deflection and signed correlator), from its HepMC files to the plots:

```bash
python analysis/run_analysis.py results/X/hepmc --workers 6                 # here
sbatch slurm/analysis.sbatch /fs1/scratch/$USER/ape_results/X/hepmc         # as a job on Discovery
```

Features, plots and logs go next to the HepMC files, to `results/X/analysis/`. `--only` picks analyses, `--plots-only` makes the plots again after a change of a second stage,
and `--label` names the run in the plots. The cuts, bins and data shown are the settings at the top of each script.

To run a script alone, edit the settings at its top, in particular the directory of the HepMC files, and run it **from inside `analysis/`**.
In the scripts with two stages, the first extracts features in parallel, and the second makes cuts, errors and plots:

```bash
cd analysis
python RAA_stage1.py 6     # number of processes
python RAA_stage2.py
```

Read [`claude_docs/production_analysis_notes.md`](claude_docs/production_analysis_notes.md) before a production or a comparison with data. It explains the statistics of
weighted events, the treatment of the soft background, and where the model can be compared with data.

`coupling_fit/` fits `ALPHA_MAX` to measured $R_{AA}$, from the generation of events to the plot. This takes hours and can be interrupted, see its
[README](coupling_fit/README.md).

## Tests and validation

The unit tests take about 5 minutes. They read the configuration as well, here the template:

```bash
export APE_CONFIG=$PWD/config.yml
python -m unittest tests.test_plasma tests.test_coupling tests.test_radiation tests.test_tauf_radiation tests.test_elastic_sampler \
    tests.test_fsr_veto tests.test_vacuum_shells tests.test_coupling_fit tests.test_event_pipeline tests.test_media tests.test_event_output \
    tests.test_run_setup tests.test_cross_section tests.test_brick_suite tests.test_plotting tests.test_run_analysis \
    tests.test_docs
```

**Known failures.** `tests/test_parton_propagation.py` is not in the list because it uses an old interface and fails.

These scripts check the physics. Their docstrings explain the options:

| Script | Compares |
|---|---|
| `tests/validate_tauf_glv_brick.py` | The radiation of a fixed emitter in a brick with analytic GLV |
| `tests/brick_suite.py` | The full shower in a brick with GLV, with effects switched on one by one ([results](claude_docs/brick_suite.md)) |
| `tests/validate_emission_position.py` | Where the gluons appear ([derivation](claude_docs/emission_position.md)) |
<<<<<<< HEAD
<<<<<<< HEAD
| `tests/validate_fsr_veto_pp.py` | The vacuum shower with Pythia's |
| `tests/validate_pp_data.py` | pp events with data at 5.02 TeV ([results](claude_docs/pp_comparison.md)) |
=======
| `tests/validate_fsr_veto_pp.py` | The vacuum shower with Pythia's, for the hybrid mode |
| `tests/validate_pp_data.py` | pp events with data at 5.02 TeV; only the arms without Pythia's shower work at the moment ([results](claude_docs/pp_comparison.md)) |
>>>>>>> ccf7440 (docs: the hybrid with Pythia's shower runs again; species and flavours.)
=======
| `tests/validate_fsr_veto_pp.py` | The vacuum shower with Pythia's |
| `tests/validate_pp_data.py` | pp events with data at 5.02 TeV ([results](claude_docs/pp_comparison.md)) |
>>>>>>> 3503302 (docs: accepted flavours of the hybrid, accepted for now and to be revisited.)

## Code layout

| File | Content |
|---|---|
| `evolve_jet.py` | The primary driver / event workflow script. |
| `run_setup.py` | The command line tool for running groups of jobs. |
| `cross_section.py` | The cross section of the hard process of a run. |
| `event_pipeline.py` | The steps of one hard event as functions. Use these to call APE modules from your own code. |
| `config.py` | Reads the user-provided configuration file and generates the active class referenced during runs. |
| `media.py`, `collision.py`, `plasma.py` | Making, loading and interpolating the medium. |
| `pythia.py`, `hard_particles.py` | Hard scattering, string hadronization, the event record, Pythia shower if used. |
| `parton_evolution.py` | Loop to evolve a single parton in a medium. |
| `plasma_interaction.py` | Script containing most of the physics of the parton's interaction with the medium. |
| `radiation.py`, `vacuum_shower.py` | The spectra $N_1$ and $N_0$. |
| `coupling.py`, `formation.py` | The running coupling; the formation time at the seam with Pythia's shower |
| `fragmentation.py` | Fragmentation functions and their usage for the optional fragmentation mode. |
| `event_output.py`, `event_dataset.py`, `combine_events.py` | HepMC and parquet output; combining hard and soft events |
| `observables.py`, `jet_background.py`, `plotting.py` | Tools for analyzing and visualizing events. |

Inside the code, partons live in Cartesian lab coordinates $(t, x, y, z)$, and the medium is queried in Milne coordinates $(\tau, x, y, \eta_s)$. Positions are in fm, momenta
and temperatures in GeV. Positions in the HepMC files are in mm to comply with format conventions.

## AI Usage

This project, from the development of branch `tauf_shower` onwards, used AI, primarily Anthropic's Sonnet 5.5 and 5.6, extensively. 
Code has been inspected by the author and tested to verify it reproduces the intended behavior. However, this is a large project, and uncaught errors or inconsistencies may exist.
Use this code at your own risk and under your own responsibility.

## Citation

If you use APE, please cite it with the metadata in [`citation.cff`](citation.cff). Depending on your usage mode, please also cite the codes it is built on: Pythia 8, LHAPDF and the fragmentation
functions, FastJet, and the medium codes [listed above](#installation), which follow Duke's
[hic-eventgen](https://github.com/Duke-QCD/hic-eventgen).
