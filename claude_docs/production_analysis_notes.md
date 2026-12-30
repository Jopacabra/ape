# Production and analysis notes

What matters when producing events for an analysis, and what the analysis scripts in `analysis/` assume. The HepMC
format itself and its open points are in `event_storage.md`, the list of all open points is `open_points.md`. Update this file when a point is settled or found.

**The numbers of 2026-12-18 to 20 are from earlier versions of the shower,** with Pythia's shower and a fixed coupling. The advice holds, the numbers should be measured again in pilot runs.

## Production

- **Skipped hard events (2026-12-20).** A hard event that raises is skipped (`evolve_jet.py`, logged as "failed and is
  skipped"), as are those whose hadronization fails (~2.6% with Pythia's shower, none with shells only). If the failures depend on the event (pTHat, flavour, a
  rare medium region), the sample is biased by them: count them per run from the logs before an analysis, and look at
  what the failed events have in common if they are more than a few per mille.
- **No heavy quarks (2026-12-28).** Events with c, b or t quarks are rejected and drawn again. In the baseline that is 5 - 8% of the cross section, those with a heavy quark from the
  proton. pp and medium lack them alike, but a sample of jets has no heavy-flavour jets, and the stored cross section still counts them (`event_storage.md`).
  With Pythia's shower, its g -> c cbar and b bbar are switched off as well (`tauf_vacuum_shower.md` section 3).
- **Dijets do not balance exactly.** Each jet takes up its vacuum recoil locally: A_J is about a third larger than with a global rebuild, in pp and in the medium (`recoil_schemes.md`). State it with
  dijet asymmetry, photon-jet and hadron-jet balance, and acoplanarity.
- **Thermalized partons.** For every observable, check what the treatment of soft partons does to it, by varying `PU_OVER_MU` and with `jet.thermalization.CONTROLS`. That variation is noise of the model.
- **Effective sample size of weighted hard events.** Pythia's hard events are generated with a pTHat bias
  (`jet.pythia.BIAS_POWER`) and carry weights. With `PTHATMIN: 1` and `BIAS_POWER: 4`, a few low-pTHat events get
  enormous weights: in the 30-50% run of `ape/results` (2026-12), 5221 hard events have a Kish effective size
  (sum w)^2 / sum w^2 of 73, and per pT bin of charged hadrons only 3 - 60 (3 in 4 - 6 GeV). Every inclusive hadron
  observable (R_AA, v_n) is then dominated by a handful of events, whatever the number generated: the low-pT errors of
  R_AA (~0.8 on 0.67 at 1 - 2.4 GeV) and v_n (~0.1) come from this. Check (sum w)^2 / sum w^2 per bin before
  trusting a result.
  For inclusive hadrons, generate instead in pTHat slices (several runs with `PTHATMIN` / `PTHATMAX` windows, combined
  with their cross sections), or with a `PTHATMIN` matched to the lowest pT of interest (hadrons of pT come mostly from
  pTHat >~ pT) and a gentler bias. The coupling fit (`coupling_fit/`) already restricts itself to useful pTHat.
  Planned: two pTHat runs, see "Production plan" below.
- **Where the outliers come from.** In the medium (`m/`) only: low-pTHat events in which a parton thermalized in the
  flowing medium (`jet.thermalization`, below `PU_OVER_MU` mu in the fluid frame) comes out much harder than in pp.
  `parton_evolution.thermalize` lets it co-move with its fluid cell until T < T_HRG and gives it a thermal momentum
  there, so a strongly flowing cell can boost it to several GeV, and Lund strings with its neighbours make the hadron.
  Examples (2026-12-18, `ape/results`, `PTHATMIN` 2, `BIAS_POWER` 4, `COL_MODEL` flow_sampled): pTHat 3.35 GeV gives a
  6.0 GeV proton in m/ (hardest hadron 2.1 GeV in v/), pTHat 2.96 a 4.1 GeV kaon (2.9), pTHat 9.3 a 10.1 GeV kaon
  (3.2). With weights ~ pTHat^-4, single such events carry 42% and 82% of the 4 - 6 and 6 - 8 GeV bins. Within the
  model this is medium response, not an error; but it also distorts R_AA at intermediate pT, and makes the
  effective sample tiny wherever the weights span a large range.
- **Soft oversamples per medium.** The soft particles of a medium (`s/`) are as many oversamples as frzout made
  (`soft_transport.frzout`). The stored `Duke_avg/pbpb_30_50_cent_10k` medium has a single one (2901 particles), so the
  soft v_n and the soft term of R_AA have large statistical errors (soft v_2 ~ +- 0.1 per pT bin), and its reference flow
  vector for v_n is that of one event (v_2 = 0.040 from it, against 0.09 - 0.10 from 8 - 12 new oversamples).
  `tools/resample_soft.py` makes new oversamples from the stored `surface.dat` (frzout and UrQMD, no new hydro), into a
  new stored-event directory. UrQMD (`urqmd-afterburner`, pinned submodule) was installed into the `ape` env on
  2026-12-18 with `local/ubuntu_install_duke.sh`'s commands. A resampled medium has a new medium id (the hash of its
  `particles_out.dat`): hard events made before keep the old one, so new hard events are needed with it.
  How many: the error of v_n per pT bin is ~ 1 / sqrt(2 N); a 30-50% oversample has ~93, 39, 15, 2, 1 charged hadrons
  (|eta| < 1) in 1-1.5, 1.5-2, 2-3, 3-4, 4-6 GeV, so 2000 oversamples give ~0.002, 0.003, 0.004, 0.011, 0.016. Above
  ~4 GeV the hard particles take over the yield. 2000 oversamples take ~1.7 GB on disk (`particles_in/out.dat`), and
  each production's `s/<medium_id>.dat` grows to ~0.8 GB.
  Done for `Duke_avg/pbpb_30_50_cent_10k` on 2026-12-18: 2000 oversamples in 20 min on 7 workers, made in the
  `ape-claude` clone (`stored_events/Duke_avg/pbpb_30_50_cent_10k_os2000`, medium id abe1fcabdf12; its links point to the
  source in `ape/stored_events`). Soft v_2 = 0.087 with Psi_2 = 0.005 and v_3 = 0.0007 (the smooth, aligned medium has
  Psi_2 = 0 and v_3 = 0). Charged-hadron v_2{SP}(pT) (|eta| < 1, reference 1 <= |eta| < 2): 0.141 +- 0.002, 0.181 +-
  0.003, 0.232 +- 0.005, 0.307 +- 0.014, 0.38 +- 0.03 in the bins above, equal to <cos 2 phi> about the known plane
  Psi_2 = 0 (a check of the method); v_3{SP} is undefined (reference correlation <= 0).
- **Rapidity window of the hard process.** `RAP_MAX` / `BOOST_MAX` of 0.1 generate hard scatterings near midrapidity
  only. Ratios (R_AA, v_n of hard particles) are hardly affected, but the absolute hard yield per collision in |eta| < 1
  is underestimated: hard partons at |y| < 1 from all scatterings are 550 times those of the window for pTHat 2 - 10 GeV and 350 times for 10 - 360 (2026-12-29, process level, light flavours).
  In every curve with soft particles, the hard part is then far too small and the soft term of R_AA far too large. A constant factor cannot repair it. **Do not use curves with soft particles made with this window**,
  where soft particles contribute. Planned: "Inclusive observables with an open rapidity window" below.
- **Fixed axis of the hard scattering (`mode.HARD_AXIS`, 2026-12-28).** An azimuth in the lab frame, in radians from the +x axis
  of the medium's grid, for any medium. +x is the direction of the flow in the slabs and `brick`, of the impact parameter in a
  trento event, and of the participant planes in `Duke_avg`. In a single hydro event the event plane is not at 0: the angle to
  it is `HARD_AXIS` - `medium_psi_2`. Pythia's event is turned as a whole about the beam, with the pp reference, so weights and
  vacuum physics do not change, and the same Pythia seed gives the same hard scattering for every axis. The axis is that of the
  two hard partons before initial-state radiation and primordial k_T, which spread the partons around it: the leading parton
  before final-state radiation is off by 0.10 rad in the median (90% within 0.31) at pThat 10-20 GeV, and by 0.05 (0.20) at
  100-120 GeV. Both ends are populated equally: with 0 in a slab, half of the leading partons go against the flow, so separate
  the two by azimuth, or a signed effect averages out. v_n and other observables that need a uniform azimuth have no meaning with it.
- **Baseline without flow across the partons (`jet.FLOW: "isotropic"`, 2026-12-29).** Radiation and elastic scattering have no preferred side, at the same scattering rate and `ALPHA_MAX`
  (`subeikonal_terms_and_frames.md` section 5). Full minus isotropic is the effect of the flow on directions; the geometry of the medium is in both. Make it as a second run with the same `SEED`, `NUM_HARD` and
  number of tasks: both then have the same hard scatterings, production points and partons of the pp reference under the same labels (`run_setup.TaskSeeds.event_rng`), so take differences event by event. The showers in the
  medium and all hadronizations are independent. Thermalized partons still get the flow of their fluid cell: use `jet.thermalization.CONTROLS: ["keep"]` in both runs and read `hepmc_keep/`. The soft
  event has its flow in any case.
- **Baseline without transverse flow (`jet.FLOW: "none"`, user, 2026-12-30).** For what is left in "isotropic": its scattering rate still depends on the direction of a parton relative to the flow
  (`subeikonal_terms_and_frames.md` section 5). Reason: the runs without flow across the partons have an in-plane excess of about 4 - 6% in the signed per-particle Δj at |Δj| > 0.4, in flow, `uniform` and `keep` alike, with pp close to
  zero (user, 100k events). Not yet run. How to use it:
  - Thermalized partons have no transverse flow, so read `hepmc/`. The soft event keeps its flow: use truth mode for Δj.
  - It needs its own `ALPHA_MAX` (`running_coupling.md` section 7). Take the same `SEED`, `NUM_HARD` and number of tasks as the "isotropic" run, and compare A of PbPb alone, not PbPb / pp.
  - If A stays, it is geometry. If it mostly disappears, it was the flow left in p·u. The new coupling changes the quenching as well, so compare R_AA before concluding.

## Production plan (2026-12-18, not yet run)

Goals: (a) hard particles of 1 - 5 GeV and how the hard treatment (sub-eikonal elastic and radiation kernels,
flow-modified broadening) matches onto the soft one; (b) substructure of high-pT jets (anisotropic radiation) and their
low-pT anisotropic broadening.

**How the plan was made.** The current events were reweighted to other settings, without generating any: an event sampled
with density g (pTHat^4 here) gets, under density g' (pTHat window, power p), the factor r = g'/g (normalized to mean 1
over the sample, 0 outside the window), and the expected effective sample per generated event of a bin with per-event
count x is mean(w x)^2 / mean(w^2 x^2 / r). For 9226 medium events of `ape/results`, per 10k generated events:

| setting (pTHat range, power) | hadrons 1-2 / 2-4 / 4-6 / 6-8 / 8-20 / 20-60 / 60-200 GeV | jets 20-40 / 40-80 / 80-160 / 160-360 GeV |
|---|---|---|
| current, 2 - 360, power 4 | 95 / 58 / 6 / 2 / 28-77 / 22-40 / 30-86 | 1047 / 1328 / 1390 / 1182 |
| single, 5 - 360, power 3.5 | x13 / x11 / x20 / x100 / x1.5-2 / x0.9-1.5 / x0.6 of current | x1.4 / x1.0 / x0.7 / x0.5 |
| slice A, 2 - 15, power 1 - 2 | ~3000 / 1200 / 150 / 40 / - | - |
| slice B, 15 - 360, power 4 | ~1300 / 1200 / 550 / 210 / 90-140 / 26-46 / 35-99 | 1216 / 1550 / 1617 / 1373 |

The slices were evaluated with the boundary at 15 GeV; the plan below uses 10. These are rough at intermediate pT, where the source sample has almost no effective events, and were made with
`flow_sampled`: the outlier rate may change with other physics settings. Measure them in pilot runs.

**Single setting**, if only one run: `PTHATMIN` 5, `BIAS_POWER` 3.5. Below pTHat ~ 5, 2 -> 2 scatterings are part of the
bulk that trento + hydro already describe (double counting), and they carry the outliers. The cut removes 40 - 60% of the
hard yield at hadron pT < 6 GeV, irrelevant next to the soft one there (~20 : 1 with the old cross section, about 11 times too large, so more), and the hard-only curves there are
not comparable with data anyway. It does not serve goal (a).

**Two runs** on the same medium and with the same physics settings (their hadrons overlap at 5 - 15 GeV, so they must come
from the same model), combined by weight x sigma_run / sum w over the run:
- **A, matching:** pTHat 2 - 10, `BIAS_POWER` 1.5 - 2 (nearly uniform weights, so a rare event is just rare),
  `REPEAT` 1 - 3, `WRITE_DATAFRAME` on for parton-level analysis. Cheap events: 30 - 50k, plus ~10k for each threshold
  variant below. Below pTHat 2 the 2 -> 2 process is unreliable and belongs to the bulk; the low-energy partons that
  matter also come from the radiation of harder jets (run B), and the thermalization threshold applies to all of them.
- **B, jets:** pTHat 10 - 360, `BIAS_POWER` 4 (balanced for jets of 20 - 300 GeV, where low-pT anisotropic broadening is
  largest at the low end), `REPEAT` ~5 for substructure and high-pT hadrons (disk: ~165 KB per hard event and
  hadronization now; the coupling fit's 200 - 300 repetitions are only affordable without HepMC).
- **Physics settings:** `COL_MODEL: flow_sampled_exact` (all orders): `flow_sampled` is first order in q/E, not valid for
  E ~ 2 - 5 GeV (see `config.yml`). Medium: the resampled `Duke_avg/pbpb_30_50_cent_10k_os2000` (known plane, precise soft
  v_2(pT)); event-by-event media later, for comparison with data.
- **The matching test** is the threshold dependence, not agreement alone: below `PU_OVER_MU` mu a parton is made part of
  the fluid, so it agrees with hydro largely by construction. Run A with `PU_OVER_MU` 2, 3, 5 and `ENABLED: False`; the
  pT above which they agree is where the kinetic treatment has taken over. Compare at parton level (final momenta against
  the local thermal + flow expectation) and hadron level: thermalized partons hadronize with strings, the bulk with
  Cooper-Frye + UrQMD, so hadron v_2 need not agree even when the partons do (mass ordering, baryons).
- **Known double counting:** no medium response (energy lost by hard partons is not given to the fluid), and pTHat
  2 - 5 scatterings overlap the bulk. For curves with soft particles ~5% of the yield at 1 - 2 GeV (~7 hard vs 141 soft
  hadrons per collision), more towards 4 GeV. *Made with the old, wrong cross section, about 11 times too large: the hard part is
  smaller by that factor. Not measured again.*

**Code needed before production:**
1. *Done:* a cross section per run, from a job of its own (see below).
2. Combination of runs in the analysis stages (R_AA, v_n): several runs per sample, weight x sigma_run / sum w.
3. A parton-level matching analysis from the dataframe output (check that it records `particle.thermalized`).
4. Pilot runs of a few thousand events per run, to measure the effective samples above.

**Cross section per run.** A job of its own (user, 2026-12-29), `cross_section.py`: only production runs need it, and only for N_hard and absolute yields. It runs Pythia alone and writes
`cross_section.json` in the run's directory, before, during or after the events. `slurm/submit_run.sh` submits it together with the array.

*The bias must not enter.* A yield is sigma x sum(w x) / sum(w). The weights w undo the bias of pTHat (`BIAS_POWER`), and sigma belongs to the process and its cuts, not to the sampling. Without cuts, Pythia's
`sigmaGen` is indeed the same with bias 4 and without: 2.299 and 2.299 mb (pTHat 10 - 360 GeV), 1004 and 1005 mb (1 - 200), each +- 0.15%.

*`sigmaGen` is wrong with the bias and our cuts.* The cuts on rapidity are a veto. Pythia takes the cross section before it times accepted / selected events, counted without their weights. The bias favours high
pTHat, which passes the cuts more often, so the result is too large:

| pTHat, cuts (shells only, 2026-12-29) | `sigmaGen`, bias 4 | without bias | too large by |
|---|---|---|---|
| 10 - 360 GeV, 0.1 | 0.0039 mb | 0.00197 mb +- 2% | 2 |
| 1 - 200 GeV, 0.1 | 1.25 - 1.35 mb | 0.125 mb +- 5% | 10 |
| 20 - 600 GeV, 3.0 | 0.1521 mb | 0.1261 mb +- 0.1% | 1.21 |

("0.1": |y| and boost below 0.1. Both columns still contain the events with heavy quarks.) Counting the selected and accepted events of the biased run with their weights gives 0.1266 mb +- 0.4% in the last row: it agrees
with the unbiased one. That would work too, but at |y| < 0.1 it needs over 10 times the events for the same error.

*What is done* (`pythia.cross_section_counts`, `cross_section.combine`): sigma = sigma without cuts x allowed / selected, both without bias. "Allowed" are the scatterings that pass the cuts and have no disallowed particles, as
`pythia.scattering` returns them. The error is Pythia's and the binomial one. Many independent batches, used in a fixed order, so the number of workers does not matter.

*Events and cross section cannot drift apart:* both come from `pythia.hard_pythia`, the only definition of the process, and `pythia.next_hard_event`, the only selection. `tests/test_cross_section.py` compares all settings of the two Pythias.
Every task of `evolve_jet.py` records its settings (`pythia.process_settings`), and `cross_section.load` refuses a cross section with others, e.g. from another version of the code. Runs from before 2026-12-29 did not record them: a warning.

*Size* (shells only, |y| and boost < 0.1, 2026-12-29). About 0.1% or less of the selected scatterings pass, so events are slow. Statistical errors are those of the short runs that gave the numbers:

| pTHat | sigma | without disallowed particles | CPU time for 0.3%, laptop |
|---|---|---|---|
| 10 - 360 GeV | 0.00188 mb +- 2.0% | 4.8% left out | 1.2 h |
| 2 - 10 GeV | 0.129 mb +- 3.2% | 1.8% | 2.9 h |
| 2 - 360 GeV | 0.131 mb +- 3.2% | 1.3% | - |
| 1 - 200 GeV | 0.122 mb +- 4.6% | 2.8% | 9 h |

The default error is 0.3% (Claude's proposal, accepted by the user, 2026-12-29). With 24 CPUs at half the laptop's speed that is about 6, 15 and 45 min; not timed on Discovery. The time grows as 1 / error^2.

*Not supported:* `SHOWER: True`. Pythia's shower and MPI add rejected events, which depend on the tau0 of the medium. The function can do it, `cross_section.py` refuses it until the hybrid is taken up.

*Runs with several windows of pTHat* can now be combined by weight x sigma_run / sum w. The analysis scripts do not do it yet.

## Inclusive observables with an open rapidity window (planned, not started)

**The plan** (user, 2026-12-29), for R_AA and v_n of hadrons, in particular with soft particles: one sample of hard scatterings, process level only, with a hard cut `PTHATMIN` = 1 GeV and the rapidity window open
(`RAP_MAX`, `BOOST_MAX`). All radiation is from our shower. No sample of soft production or MPI from Pythia is joined to it: that would need a matching point, a parameter that can hide physics. The cut is also the
lower limit of what can be studied, with a safety factor of about 2: observables from 2 GeV.

**Why the cut is harmless above it** (user; Claude agrees): a hadron takes a part of the momentum of one parton, so one at 2 GeV does not come from a scattering below 1 GeV. What could still lift one over the limit:
coalescence, primordial k_T, and in the medium the flow that a thermalized parton picks up and elastic kicks. Expected to be small, not measured. Check: the results from pTHatMin 1 and 2 GeV have to agree above about 4 GeV.
Pythia itself does not go below 1 GeV: with `PTHATMIN` 0.5, sigma and spectra are the same as with 1 (probably its `PhaseSpace:pTHatMinDiverge`).

**MPI are not missing.** sigma counts scatterings, not collisions: sigma / sigma_NN is their mean number per pp collision, with those that Pythia calls MPI. Adding MPI to the events would count them twice: parton yields of 52 instead
of 17 mb at 4 - 6 GeV (pTHat > 2 GeV).

**What the cut does not settle: the rate at 2 - 4 GeV** (Claude). That results do not depend on the cut does not make them right. The leading-order cross section grows too fast there: 1005 mb from 1 GeV, 14 scatterings per pp collision.
Partons at |y| < 1 in mb, 5.02 TeV, without ISR, FSR and hadronization, all flavours, statistical errors up to a few percent (2026-12-29):

| parton p_T [GeV] | process level, pTHat > 1 GeV | the same, damped | Pythia's `SoftQCD:nonDiffractive` with MPI |
|---|---|---|---|
| 1 - 2 | 211 | 14 | 14 |
| 2 - 3 | 91 | 23 | 18 |
| 3 - 4 | 29 | 13 | 15 |
| 4 - 6 | 17 | 11 | 15 |
| 6 - 8 | 4.6 | 3.7 | 5.0 |
| 8 - 12 | 2.1 | 1.9 | 2.4 |

- R_AA of the hard events alone: the rate mostly cancels, only its slope in p_T matters. Usable from about 2 GeV, if the check above holds.
- Curves with soft particles, and absolute yields: nothing cancels. By this table the hard part is about 5 times too large at 2 - 3 GeV, 2 times at 3 - 4, and right to 10 - 15% above 4. Pythia is a model too, so data have to decide.
- "Damped" is the factor of Pythia's MPI, p_T^4 / (p_T^2 + p_T0^2)^2 and alpha_s at p_T^2 + p_T0^2, with p_T0 = 2.12 GeV from its tune. *Not adopted:* the user prefers the hard cut. Consider it only if the comparison with pp data
  fails at 2 - 4 GeV. It would be a weight of the events and of sigma, without a boundary, but with a parameter.

**Steps:**
1. pp first: charged hadrons with the open window and `PTHATMIN` 1 against CMS, in absolute terms, without the factor K of `tests/validate_pp_data.py`. It shows down to which p_T the rate is right, and so where curves with soft particles are valid.
2. pTHatMin 1 against 2 GeV, in pp and in the medium: tests the safety factor of 2.
3. Overlap with hydro in Pb-Pb: the undamped sample has about 1000 partons with p_T > 1 GeV at |y| < 1 per collision at 30 - 50% (Ncoll 194), the damped one 190. Many thermalize, and the hydro contains them already. Idea (Claude): use
   the existing criterion of thermalization to decide which ones are not counted twice, without a new parameter. Open: how, since strings connect them to the others.
4. Then R_AA and v_n with soft particles again, with a cross section for the new window (much faster than for 0.1, as most scatterings pass).

To decide: how this fits with the two runs of the production plan above, which have a window of 0.1. Jets and their substructure can keep it (Claude's proposal). `RAP_MAX_EVOLVE` limits which partons see the medium.

## Analysis conventions

- **All analyses of a run (2026-12-30).** `analysis/run_analysis.py` (on Discovery `slurm/analysis.sbatch`) runs hadron and jet R_AA, intrajet v_1, signed Δj and the signed EEC on a
  HepMC directory and writes to `<run>/analysis/`, for a control `hepmc_<control>` to `<run>/analysis_<control>/` (Claude's proposal). What to know when reading its results:
  - Cuts, bins, modes (Δj and EEC at truth level by default) and the data shown (30-50% for jets) are the settings of the scripts, whatever the run is. The label is the name of the run: the
    centrality is not known from the events.
  - Without `cross_section.json`, or without soft events, hadron R_AA is that of the hard events alone, with a note. With a `cross_section.json` that does not belong to the events it fails.
  - Δj and the EEC need the soft events in `s/`, for the event plane.
  - The scripts skip files that they can't read. The driver reports them, and more than 1% count as a failure (Claude's choice).
  - Intrajet v_1 uses only the first hadronization of each hard event, the others all of them (`jet.hadronization.REPEAT`). This costs it precision, it is no bias.
- **Output of a run (2026-12-20).** `evolve_jet.py` now writes to `results/<run name>/hepmc/{m,v,s}/` (see
  `run_setup.py`), not `results/hepmc/`. The stage-1 scripts and the older analysis scripts still default to
  `../results/hepmc/`: point their settings at the run. Labels are now up to 18 digits (i8 and str both hold them).
  A run of many tasks shares one directory; each task's seeds and git commit are in `tasks/task_<n>.jsonl`.

- **Truth level and soft background.** Each observable can be computed for the hard events alone (`m/`, "truth") or
  with the soft particles of their medium (`s/`). For yields and other observables additive in particles, the soft part
  is added per collision: a collision has N_hard = <Ncoll> sigma_gen / sigma_NN hard scatterings of the generated kind
  (`RAA_stage2.py`, `vn_chargedparticles_stage2.py`). Observables conditioned on a hard event (jets, intrajet) need the
  events combined one to one, as `combine_events.py --stream aa` does (N_hard = 1). sigma_NN is a setting of stage 2:
  10 x trento's `CROSS_SECTION` [fm^2] of the run. sigma_gen is `cross_section.json` of the run (see above). Without it the two scripts stop, unless `include_soft = False`: the hard events alone do not need it.
  Features of stage 1 from before 2026-12-29 have to be made again. Curves with soft particles from before that date used the wrong `sigmaGen`.
- **Low pT is not comparable with data for R_AA,** and how to judge it below about 6 GeV is open: partons from MPI would be quenched too, soft particles come from the hydro, and pp lacks its
  normalization. The pp reference holds only the generated hard scatterings (no soft
  pp, nothing outside the pTHat and rapidity windows; MPI above pTHatMin are in the cross section, see the plan above), about 2% of the real pp yield at 1 - 2 GeV (with the old cross section, about 11 times too large, so less; not measured again). So both R_AA
  curves are cross-hatched below `pT_comparable_min` (6 GeV). For v_n, the curve with soft particles is comparable at all
  pT (the soft bulk dominates the yield there), the hard-only one only above 6 GeV.
- **Jet R_AA (2026-12-21).** `RAA_jet_stage1.py` / `_stage2.py`: truth level only, because the data are corrected for the
  background and unfolded to particle level. Jets are E-scheme anti-kT, as in the measurements, not WTA as in the other jet
  analyses. Full jets (without neutrinos, |eta| < 2) go against ATLAS and CMS, charged-particle jets (|eta| < 0.9 - R)
  against ALICE. The yields are per hard event, including those without jets. `PTHATMAX` biases the bins near it: with 360,
  R_AA at 251 - 316 GeV is low by ~5-7% (estimated from the pTHat distribution of the jets in the bin, medium jets come
  from harder scatterings than pp ones). Raise it to compare with CMS at 300 - 400 GeV.
- **Species.** Charged hadrons are `observables.CHARGED_HADRONS` (pi, K, p, Sigma+-, Xi-, Omega-, c tau > 1 cm), in
  |eta| < 1, as CMS. The soft and hard parts decay differently (see `event_storage.md`).
- **v_n method.** Scalar product with the soft particles in 1 <= |eta| < 2 as reference, not CMS's 3 < |eta| < 5: the
  soft event has flow only up to |eta| ~ 2 (frzout samples |y| < 2). An averaged medium has no fluctuations: its v_2
  lacks their part, and its v_3 is ~0 (its v_3 reference is noise). Compare v_3 only with event-by-event media.
- **Bootstrap.** Over hard events; the pp and medium versions of a hard event are resampled together (`hard_label`).
  The soft part: Poisson replicas of the counts (R_AA), or random particle groups of each oversample (v_n).

## Jet observables with the soft background (2026-12-19)

**Status.** The background subtraction of the jet analyses (cone minus mean soft for Δj, cone minus
background pairs for the EEC) is a placeholder for a more detailed look, not a settled method. Open choices, such as the
jet input threshold of Δj and the EEC normalization, are deferred to it.

Found with the signed per-particle deflection Δj; the details, the strategies tried and their numbers are in
`signed_delta_j.md`.

- **The soft event.** frzout samples |y| < 2 (`ymax=2` in `collision.generate_event`): soft particles are flat in eta
  (dN/deta ~ 640, rho ~ 73 GeV per unit area, pT-weighted v_2 ~ 0.12) up to |eta| ~ 1.75. That is enough for jets at
  |y| < 0.3 with R <= 1. For a boost-invariant medium a wider range is exact and costs proportionally:
  `tools/resample_soft.py --ymax 3` extends the plateau to |eta| ~ 3.
- **Constituent subtraction (CS) is for pT-flow observables.** `jet_background.py` (event-wide CS, rho modulated by the
  background's v_2, v_4; a flat rho leaves a fake in-plane bias) is right for finding jets and for jet pT, mass, and
  substructure. It does not conserve particle number, so for observables that count particles it biases the
  shape and the azimuthal asymmetry, by an amount that depends on the jet.
- **Counting observables: cone minus mean soft.** Count the particles within R of the axis of a jet found on the CS
  event, without subtraction, and subtract the mean soft content of the same cone over all oversamples of the medium.
  Soft and hard particles are independent and add in this model, so this is exact on average, up to the bias of
  selecting jets on the embedded event (~+1 particle per jet).
- **Pair observables: cone minus background pairs.** For pair sums (EEC) the same principle needs four terms,
  Π(S) - Π(S x B) + Π(B x B') - Π(B), with cones B, B' of other oversamples (`signed_eec.md`). It is exact for pair
  sums; a per-jet normalization by the CS jet pT, which holds residual soft of the same cone, biases it where the
  soft terms dominate (R = 1, R_L > 0.2: -5 to -14%).
- **Jet input threshold before CS, not after.** Cluster the CS event from all particles and apply pT cuts only to the
  particles an observable uses. A 1 GeV threshold after CS drops the soft survivors that make up for the pT CS took from
  hard particles: CS jets came out ~9% below their truth jets (median). Without it they agree at R = 0.4 (0.985) and
  are ~3% above at R = 1 (CS keeps upward fluctuations). The Δj stage 1 still uses the threshold.
- **Event plane of an averaged medium.** Take it from many soft oversamples, not from the `medium_psi_n` attribute
  (see `event_storage.md`).
- **Closure tests are unweighted.** With N_eff ~ 100 the weighted results are noise, and a background artifact does
  not depend on the event weight.

## Data references in `analysis/`

- `HEPData-ins1511868-v1-csv/`: CMS charged-hadron v_2{SP}, v_3{SP} (and cumulants), PbPb 5.02 TeV, up to 100 GeV
  (arXiv:1702.00630). Committed.
- `HEPData-ins1673184-v1-csv/`: ATLAS jet R_AA, PbPb 5.02 TeV, R = 0.4 (arXiv:1805.05635), read by `RAA_jet_stage2.py`.
  30-40% and 40-50% (tables 22, 23), no 30-50%. The <T_AA> uncertainty column is fractional, the luminosity one absolute.
- `HEPData-ins1848440-v1-csv/`: CMS jet R_AA, PbPb 5.02 TeV, R = 0.2 - 1.0 (arXiv:2102.13080), 30-50%, pT > 200 GeV.
- `HEPData-ins2637686-v1-csv/`: ALICE charged-particle jets, PbPb 5.02 TeV, R = 0.2, 0.4, 0.6 (arXiv:2303.00592), 30-50%.
  The R_AA tables for R = 0.4, 30-50% (`Figure4bmiddleML.csv`, and the first point at least of `Figure4bmiddleAB.csv`)
  disagree with the figure of the paper: the ML values are one pT bin too high. `RAA_jet_stage2.py` takes the ratio of the
  spectra (Fig. 3b) instead, which reproduces the four R_AA tables checked (R = 0.2 30-50%; all R 0-10%) with their errors.
  The <T_AA> normalization uncertainty is not tabulated.
- `HEPData-ins1496050-v2-csv/`: CMS charged-hadron R_AA, PbPb 5.02 TeV (arXiv:1611.01664), read by `RAA_stage2.py`.
  0-5%, 30-50% and 50-70% (tables 8, 11, 12).
