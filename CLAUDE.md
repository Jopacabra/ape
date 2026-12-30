# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Rules

- `claude_docs/open_points.md` is the only list of open points, decided but unfinished work, and things left on purpose. Look there first. Remove an item when it is settled and record the result in its document; do not start other lists.
- **Keep the documentation current, in the same branch as the change.** Before finishing work that changes behaviour, settings, decisions or numbers, update the documents concerned, `open_points.md` and this file.
  - Describe the present state and replace what is outdated, instead of adding to it. The history is in git. Keep a rejected alternative only with its reason, if someone might try it again.
  - Every number says how it was made: date or commit, settings that differ from the baseline. Mark what was not measured again after a change that affects it.
  - State a fact in one document and refer to it elsewhere, by file and section number. Do not renumber sections without need.
  - Record who decided a choice: "(user, date)" for the user's. Mark Claude's own proposals as such.
  - If the user committed code since the documents were last changed, check what it means for them, and tell the user.
  - `python -m unittest tests.test_docs` (1 s) checks references between documents and the quoted baseline. It cannot check whether the text is true.
- `claude_docs/tauf_hybrid_summary.md` summarizes the formation-time ordered shower: goal, what is built, design decisions. Use it for orientation on radiation or elastic physics. The detailed documents, `claude_docs/HANDOFF_tauf_hybrid.md` (medium radiation, elastic) and `claude_docs/tauf_vacuum_shower.md` (Pythia seam, vacuum radiation), are references: consult the relevant section when a change needs it. Update the summary when a decision changes.
- The goal is the most principled shower procedure with simple ingredients. Judge it by physics consistency (correct limits, no double counting, conservation, frame independence), not by agreement with Pythia. The comparison with Pythia's vacuum shower is a diagnostic: explain differences, do not tune them away.
- The baseline is shells only: `SHOWER: False`, `VACUUM: True`, `N0_SOFT: True`, as in `config.yml`. The hybrid with Pythia's shower comes later: it runs, but its results have not been repeated with the present settings.
- `claude_docs/brick_suite.md` records what `tests/brick_suite.py` found: where the shower departs from the analytic brick, and why. Update it when an arm is
  added or the shower changes a number in it.
- `claude_docs/event_storage.md` has the details of what is open in the HepMC output (`event_output.py`, `combine_events.py`). Update it when one is settled or found.
- `claude_docs/production_analysis_notes.md` collects what production settings mean for an analysis and the conventions of the `analysis/` scripts (truth vs. soft background, comparability with data). Update it when one is settled or found.
- `claude_docs/signed_delta_j.md` records the update of the signed per-particle Δj analysis and the background subtraction strategies tried for jet observables with the soft background (constituent subtraction, background cones, cone minus mean soft), with their closure numbers. Consult it before changing that analysis or `jet_background.py`.
- `claude_docs/signed_eec.md` records the update of the signed jet EEC, its background subtraction for pairs (cone minus background pairs), and its closure numbers. Consult it before changing that analysis.
- `claude_docs/running_coupling.md` records the running coupling (`coupling.py`): the scale of each vertex and which of them are choices, why `ALPHA_MAX` is the free
  parameter, what it changes, and its uncertainties. Consult it before changing how alpha_s enters the radiation or the elastic scattering; update it when a choice is
  made. The exchange vertices of N_1 and of the elastic scattering must have the same coupling, and the emission vertex of N_1 that of N_0. Never change one side alone.
- `claude_docs/emission_position.md` records where gluons appear (`jet.tauf.C1` = 0.6, the scattering centres as the source of N_1): derivation, what is a choice, and how secure it is.
  Consult it before changing the placement, and never change c_1 or tau_f for N_0 or N_1 alone.
- `claude_docs/recoil_schemes.md` (energy conservation in N_0 and N_1, how they share the recoil, what is dropped), `claude_docs/turning_emitter.md` (radiation of a parton that turns, `FRAME`),
  `claude_docs/subeikonal_terms_and_frames.md` (kinematic cuts, T2 - T4) and `claude_docs/coherence_and_angular_ordering.md`: consult the one concerned before changing that part. The recoil has to treat N_0 and N_1 alike.
- `claude_docs/thermal_direction.md` records the controls for the flow that thermalized partons pick up (`jet.thermalization.CONTROLS`): what each version of an event keeps, first numbers, and
  why a boost-invariant medium gives no signed asymmetry along the beam. Update it when a study with them gives a result.
- The hard process has one definition, `pythia.hard_pythia`, and one selection of events, `pythia.next_hard_event`, for the events and for their cross section (`cross_section.py`). Never set up Pythia for it elsewhere. Never use
  Pythia's `sigmaGen` of the biased events: with our cuts it is up to 10 times too large (`claude_docs/production_analysis_notes.md`, "Cross section per run").
- The Pythia FSR veto and the vacuum fill of the shells must use the identical seam criterion (`formation.py`). Never change one side alone.
- Tests may use several cores, but fewer than half of those available (at most 7 of 16). Check free memory first: a process with the hydro event needs ~0.7 GB.
- Keep test runs under ~5 min. Ask before any full event generation or anything in `osg/`.
- Commit only in the `ape-claude` clone, on a `claude/<topic>` branch made from the latest
  `origin/tauf_shower`. Never commit in the user's checkout (`ape`), and never push, merge, or
  change any other branch. Make small commits with one logical change each. State in the message
  what was tested and what was not. The user reviews, edits, and integrates the work.
- End every commit message with the trailer `Assisted-by: Claude:<model-id>`, using the exact
  model ID you are running as (e.g. `claude-opus-5-5`), not one copied from earlier commits.
  If another model wrote part of the change, add a trailer for it too. Never add `Co-Authored-By`.

## Commands

Run everything from the repo root, in the conda env (`ape` by default; created by `local/ubuntu_conda.sh`):

```bash
conda activate ape

# Maintained tests (284 tests, ~3-5 min)
python -m unittest tests.test_plasma tests.test_coupling tests.test_radiation tests.test_tauf_radiation tests.test_elastic_sampler tests.test_fsr_veto tests.test_vacuum_shells tests.test_coupling_fit tests.test_event_pipeline tests.test_media tests.test_event_output tests.test_run_setup tests.test_cross_section tests.test_brick_suite tests.test_plotting tests.test_run_analysis tests.test_docs -v
# Single test
python -m unittest tests.test_tauf_radiation.TestShellAccumulator.test_release_cadence -v

# Radiation vs. explicit N=1 GLV in a brick (~3.5 min; --events sets MC size)
python tests/validate_tauf_glv_brick.py --nsub 32 --events 300

# How far is the shower from GLV? The production pipeline in a brick with any set of effects on, against the analytic N_0 and N_1.
# Arms: tests/brick_configs/*.yml. Under 6 min for each batch of one or two arms. Results: claude_docs/brick_suite.md
python tests/brick_suite.py list
python tests/brick_suite.py run --arms n1_fixed,n1
python tests/brick_suite.py report --arms n1_fixed,n1 --plot FILE.png

# Numbers behind the position of the gluons (c_1, scattering centres). ~20 s. Results: claude_docs/emission_position.md
python tests/validate_emission_position.py

# pp diagnostic, not pass/fail: FSR veto alone (veto_*) and veto + vacuum shells (shells_*), against plain Pythia. Run few arms at a time to stay
# under 5 min: ~1-2 min per veto arm at 20k events, ~3-5 min per shell arm at 6k. One report needs equal --events.
python tests/validate_fsr_veto_pp.py run --out DIR --arms none,shells_0.37 --events 6000 --mpi off --workers 7
python tests/validate_fsr_veto_pp.py report --out DIR --mpi off

# pp at 5.02 TeV against data, hadron level (jets, charged hadrons, D(z)); not pass/fail. 1-5 min per arm. Results: claude_docs/pp_comparison.md
python tests/validate_pp_data.py run --out DIR --arms glv,glv_118
python tests/validate_pp_data.py report --out DIR --plot FILE.png

# Full run: medium + NUM_HARD hard events. Ask first. Output in results/<run name>/, see run_setup.py.
python evolve_jet.py                      # usual config; run name = config file name (user_config)
python evolve_jet.py --config runs/X.yml --run-name X --task 3   # --task defaults to $SLURM_ARRAY_TASK_ID, else 0
# Plots of each hard event (2D, 3Dz, 3Detas): shown, stopping until the windows are closed, or saved in results/<run name>/plots/. Also mode.PLOTS
python evolve_jet.py --show-plots 2D
python evolve_jet.py --save-plots 2D 3Dz --max-plots 50
# The same as a job array on NMSU Discovery's normal partition (limits, sizing and config settings in its header), with a job for the cross section. Ask first.
slurm/submit_run.sh runs/X.yml
sbatch --export=ALL,CONFIG=runs/X.yml slurm/discovery_array.sbatch    # the array alone, e.g. for more tasks
# Cross section of a run's hard process, into results/<run name>/cross_section.json. Only for production. 0.3% by default: hours of CPU time, 2% takes minutes
python cross_section.py --config runs/X.yml --precision 0.02 --workers 6

# All standard analyses of a run: hadron and jet R_AA, intrajet v_1, signed Delta j, signed EEC. Features, plots and logs go to <run>/analysis/ (hepmc_keep: analysis_keep/)
python analysis/run_analysis.py results/X/hepmc --workers 6       # --only NAME ..., --plots-only, --label TEXT
sbatch slurm/analysis.sbatch /fs1/scratch/$USER/ape_results/X/hepmc      # the same as a job on Discovery

# Automatic fit of ALPHA_MAX to R_AA (coupling_fit/README.md): resumable, takes hours. Ask first.
python coupling_fit/run.py
```

**Test status** (2026-12-30, branch `claude/no-flow` with `config.yml`): all maintained tests pass. This is not a regression of a new change:
- `tests/test_parton_propagation.py` fails with `TypeError`: it still uses the old Milne API (`Particle(tau=...)`, `prop(dtau=...)`).

First-time setup: `local/ubuntu_prereqs.sh`, `local/ubuntu_conda.sh`, then `local/ubuntu_install_duke.sh`, which builds the submodules (trento, freestream, osu-hydro, frzout, urqmd-afterburner, hic) into the env.

## Configuration

- `config.py` loads YAML at import time into nested classes (`config.jet.RAD_MODEL`, ...) and raises if there is none. It tries `/srv/scratch/user_config.yml` (OSG) first, then `user_config.yml` in the repo root. `config.yml` is only the documented template and is never read.
  The environment variable `APE_CONFIG` overrides both, and `coupling_fit/` uses it for its own fixed `ape_config.yml`.
- A new option needs an entry in `config.py` and `config.yml`. The `jet.tauf` and `jet.elastic` blocks are optional in the user's file, with defaults in `config.py`.
- `evolve_jet.py --config FILE` sets `APE_CONFIG` before `config` is imported (`run_setup.py` must not import `config`). A run is one config and a name: all its tasks write to `results/<run name>/` (`config.yml`, `hepmc/{m,v,s}/`, `logs/task_<n>.log`, `tasks/task_<n>.jsonl`, one line per start with seeds and git commit, `tasks/diff_<hash>.diff` if the checkout was dirty), and a task whose config differs in content from the run's `config.yml` refuses to start. `mode.NUM_HARD` is per task.
- Many function defaults bind `config` values at definition time, so changing `config` afterwards does not affect them.
- `mode.EVENT` picks the medium: a path to a saved hydro file (`stored_events/.../viscous_14_moments_evo.dat`), `Duke` / `Duke_avg` (generates a new hydro event, slow), or an analytic medium (`brick`, `BI-brick`, `slab`, ...) with its parameters in `media.ANALYTIC`. `media.make_medium` builds it. `mode.HARD_AXIS` fixes the azimuth of the hard scattering's axis in the lab frame, in any medium: radians, as a number or an expression such as `3.14/2` or `pi/4` (`config.angle`).

## Architecture

`evolve_jet.py` is the driver: a top-level script with no main guard, so do not import it. It makes the medium (with `media.py`), the worker pool and the output; the steps of each hard event are the functions of `event_pipeline.py`, which the coupling fit and tests call directly. The flow is:

1. **Medium** (`media.make_medium`): `collision.py` runs trento → freestream → osu-hydro → frzout/UrQMD, or a saved/analytic medium is used. The result is a `plasma.plasma` object, which must stay picklable (raw arrays, no closures) because it is sent to worker processes.
2. **Hard event** (`make_hard_event`): `pythia.scattering` returns a `hard_particles.EventRecord` of `Particle`s. The pp reference (`pp_reference`, a copy; with `jet.tauf.VACUUM` showered by `parton_evolution.evolve_event_in_vacuum`) is hadronized first.
3. **Evolution** (`evolve_in_medium`): `spawn_child_particles()` creates live copies of the final-state partons, and only these are modified by the medium. They are evolved in rounds; `evolve_jet.py` evolves the partons of a round in a `ProcessPoolExecutor`, or with `mode.PARALLEL_EVENTS` (off by default) whole events, one per worker, each in one process. Each call to `parton_evolution.evolve_particle` returns emitted gluons (with `jet.tauf.VACUUM` also quark pairs that replace a gluon, see `particle.emission_info`), which become new particles evolved in the next round. Only partons of generation < `RAD_GENS` radiate (`Particle.generation`: 0 for the hard event's partons, emitter's + 1 for an emission; `null` = no limit); later ones are still evolved, with elastic scattering only. Workers return modified copies that replace `hard_event.particles[tag]`, so a particle's `tag` must equal its list index.
4. **Hadronization and output** (`hadronize_n`, `fragment`): `pythia.ape_to_pythia` (string, `jet.hadronization.REPEAT` times) and/or `fragmentation.py` (LHAPDF fragmentation functions), then HepMC files through `event_output.py`: `results/<run>/hepmc/m/<label>.dat` (medium) and `hepmc/v/vac_<label>.dat` (vacuum), one GenEvent per hadronization, which share a random label per event; and once per medium `hepmc/s/<medium_id>.dat`, its UrQMD soft particles, one GenEvent per oversample. `combine_events.py` puts soft and hard events together into whole collisions for Rivet, at analysis time. Optionally parquet through `event_dataset.py`. `hadronize_repeated` hadronizes the same partons many times, building the Pythia record once.

`evolve_particle` dispatches on two config strings, implemented in `plasma_interaction.py`:

- `RAD_MODEL`: `tauf_aniso` (per-parton `ShellAccumulator` releases gluons after their formation time; with `jet.tauf.VACUUM` and `jet.pythia.FSR_TAUF_VETO` it also makes the late part of the vacuum shower), `None`. `radiation.py` integrates the spectrum directly.
- `jet.FLOW` (`full`, `isotropic`, `none`): the fluid velocity that both see, from `plasma_interaction.fluid_velocity`. Never read the medium's velocity elsewhere in an interaction; for the motion of a fluid cell
  (thermalized partons) take `plasma_interaction.medium_velocity`. `isotropic` is a control without flow across the parton at the same p.u, `none` one without any transverse flow, which needs its own `ALPHA_MAX`
  (`claude_docs/subeikonal_terms_and_frames.md` section 5).
- `COL_MODEL`: `flow_sampled` (sampled kicks, first order in q/E), `flow_sampled_exact` (all orders), `flow` (exact mean moments), `None`. Its momentum-transfer cutoff is the one of the radiation (`momentum_transfer_cutoff`): never change one alone.

`analysis/` scripts are standalone, configured by editing the settings block at the top, and must be run from inside `analysis/` (they use `../` paths and import `observables.py`). Newer ones are split: `*_stage1` extracts features from HepMC in parallel (`python X_stage1.py [nproc]`) and later stages cut, bootstrap and plot, so `feature_dir` and cuts must be compatible with stage 1. `*_bak*` files are old copies.
`analysis/run_analysis.py` runs the standard ones on a run and hands them their directories and label in `APE_*` environment variables, which replace the settings of the same purpose; it finds failed files in their `stats_*.json`. A script added to it has to read them (`tests/test_run_analysis.py`).

## Conventions and pitfalls

- Partons are stored and stepped in lab-frame Cartesian coordinates (t, x, y, z; `DT` is lab time). The medium is queried in Milne coordinates (tau, x, y, eta_s): pass `particle.coords_milne`, not `coords_cart`. Positions are in fm, momenta and temperature in GeV.
- **Species list.** Heavy quarks are not allowed: `pythia.scattering` rejects events with an entry, of any status, for which `hard_particles.allowed_in_event` is false, and draws again; a `Particle` of an unknown
  species raises `ValueError`. With shells only this removes the 5 - 8% of the cross section with heavy quarks. Diquarks are allowed only as beam remnants (`SHOWER: True`) and are never evolved.
  `vacuum_shower.FLAVOURS` (u, d, s) sets g -> q qbar in the shells and in Pythia's showers (`make_hard_pythia`): never change one side alone.
- Errors inside `evolve_particle` are logged and end that parton's evolution rather than raising. After changing the physics, check `results/<run>/logs/task_<n>.log` for tracebacks: a "successful" run may have done no evolution.
- An exception in a hard event (outside `evolve_particle`) is logged and the event skipped, with no files; at least 10 failed events that are more than 10% of those finished end the task (`run_setup.EventFailures`), and so does a dead worker (`BrokenProcessPool`, e.g. out of memory). `evolve_jet.py` exits with status 1 if any event failed or the task ended early (130 on Ctrl-C), so SLURM marks it FAILED: look for "failed and is skipped" in the log. Hadronization failures are drops, not failures.
- Every random number of task n comes from `SeedSequence(mode.SEED, spawn_key=(n,))` (`run_setup.TaskSeeds`): tasks of a run differ, and a task run again makes the same hard scatterings, production points and partons of the pp reference under the same labels (`TaskSeeds.event_rng`), so it replaces its earlier files instead of duplicating them. Runs that differ only in the medium interaction are paired in the same way. The rest is not reproducible: which worker gets which parton or event depends on timing. Pythia seeds are `SEED + n * NUM_HARD + i`, distinct within a run up to 9e8 events; a generated medium gets `SEED + n`. With `SEED` unset (`mode.SEED_SET` false), the tasks of a SLURM job array share a seed hashed from `SLURM_ARRAY_JOB_ID` (`run_setup.run_seed`); resubmitting then makes new events instead of replacing, so set `SEED` for production.
- Hard event labels are random integers in [1e9, 1e18), unique within a run in practice (about 0.005 expected collisions at 1e8 events); analysis features store them as i8 or str.
- `--show-plots`, `--save-plots` and `--max-plots` each replace their option of `mode.PLOTS` (`SHOW`, `SAVE`, `MAX_SAVED`, 100 images by default). The limit counts the images in the run's `plots/`, so all
  tasks and restarts share it. Showing turns `mode.PARALLEL_EVENTS` off, and stops the task at once without a display. An error in a plot is logged and does not fail the event.
- Hard events whose hadronization fails ("pp event hadronization failure") are dropped with no files. With beam remnants, ISR or MPI that was 2.6 - 4%, all examined ones with a diquark; with shells only there are none.
- `mode.KEEP_EVENT` with a generated medium (`Duke`, `Duke_avg`) stores it in `<repo>/stored_events/<event>/event_<nn>`, the lowest free of 00-99 (`media.new_stored_event_dir`): concurrent tasks can race for one, and it stops at 100. Not for job arrays until fixed (e.g. a directory named by run and task).
- The OSG path is out of date: `osg/ebe_ape.sh` calls `ebe_ape.py`, which no longer exists (the driver is now `evolve_jet.py`), and collects `.pickle` files, which are no longer written.
