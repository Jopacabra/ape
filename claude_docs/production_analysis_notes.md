# Production and analysis notes

What matters when producing events for an analysis, and what the analysis scripts in `analysis/` assume. The HepMC
format itself and its open points are in `event_storage.md`. Update this file when a point is settled or found.

## Production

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
  is underestimated, and with it N_hard below (the soft term of R_AA is then too large).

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
hard yield at hadron pT < 6 GeV, irrelevant next to the soft one there (~20 : 1), and the hard-only curves there are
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
  hadrons per collision), more towards 4 GeV.

**Code needed before production:**
1. A cross section per run from a large Pythia-only run at the start of each batch (see below).
2. Combination of runs in the analysis stages (R_AA, v_n): several runs per sample, weight x sigma_run / sum w.
3. A parton-level matching analysis from the dataframe output (check that it records `particle.thermalized`).
4. Pilot runs of a few thousand events per run, to measure the effective samples above.

**Cross section per run.** Pythia has no cross section per event. `pythia.scattering` uses one cached Pythia per worker
process (`_initialized_hard_pythia`), and `info.sigmaGen()` is that instance's running Monte Carlo estimate over all its
events so far: what each hard event stores as GenCrossSection is a snapshot (1.25 - 3.7 mb between events in
`ape/results`). The rapidity window is a process-level veto, which Pythia's estimate accounts for. The rejections for
disallowed particles in `scattering` happen after the shower, and Pythia counts those events as accepted (the open issue
in `event_storage.md`).

Decided (2026-12-18): every batch starts with one large Pythia-only run that estimates the cross section, before any
event is made, and the hard events store that value. It is cheap (no medium, no hadronization) and more precise than
the snapshots of the production itself. Requirements:
- the same Pythia settings and hooks as the production: `pythia.scattering` itself with the batch's arguments (process,
  pTHat window, bias power, rapidity and boost windows, and the FSR formation-time veto with the medium's tau0, which
  changes the shower and hence the rejections), only without medium and hadronization;
- the same rejection of disallowed particles, with the rejected weight counted: sigma = sigmaGen x (accepted weight) /
  (weight of all events Pythia accepted), so that the open issue of `event_storage.md` is settled at the same time;
- enough events for the precision wanted, from Pythia's sigmaErr (with biased weights its error is larger than
  1 / sqrt(N)); ~0.1 - 0.3% should take minutes;
- stored with the batch (e.g. as each hard event's GenCrossSection, or a file next to the HepMC output), with its error
  and the number of events, so that runs can be combined by weight x sigma_run / sum w.
Not implemented yet. The earlier idea, the last snapshot of each Pythia instance with a count of its rejections, is
not needed then.

## Analysis conventions

- **Truth level and soft background.** Each observable can be computed for the hard events alone (`m/`, "truth") or
  with the soft particles of their medium (`s/`). For yields and other observables additive in particles, the soft part
  is added per collision: a collision has N_hard = <Ncoll> sigma_gen / sigma_NN hard scatterings of the generated kind
  (`RAA_stage2.py`, `vn_chargedparticles_stage2.py`). Observables conditioned on a hard event (jets, intrajet) need the
  events combined one to one, as `combine_events.py --stream aa` does (N_hard = 1). sigma_NN is a setting of stage 2:
  10 x trento's `CROSS_SECTION` [fm^2] of the run.
- **Low pT is not comparable with data for R_AA.** The pp reference holds only the generated hard scatterings (no soft
  or MPI pp, nothing outside the pTHat and rapidity windows), about 2% of the real pp yield at 1 - 2 GeV. So both R_AA
  curves are cross-hatched below `pT_comparable_min` (6 GeV). For v_n, the curve with soft particles is comparable at all
  pT (the soft bulk dominates the yield there), the hard-only one only above 6 GeV.
- **Species.** Charged hadrons are `observables.CHARGED_HADRONS` (pi, K, p, Sigma+-, Xi-, Omega-, c tau > 1 cm), in
  |eta| < 1, as CMS. The soft and hard parts decay differently (see `event_storage.md`).
- **v_n method.** Scalar product with the soft particles in 1 <= |eta| < 2 as reference, not CMS's 3 < |eta| < 5: the
  soft event has flow only up to |eta| ~ 2 (frzout samples |y| < 2). An averaged medium has no fluctuations: its v_2
  lacks their part, and its v_3 is ~0 (its v_3 reference is noise). Compare v_3 only with event-by-event media.
- **Bootstrap.** Over hard events; the pp and medium versions of a hard event are resampled together (`hard_label`).
  The soft part: Poisson replicas of the counts (R_AA), or random particle groups of each oversample (v_n).

## Jet observables with the soft background (2026-12-19)

Studied for the signed per-particle deflection Δj (`signed_delta_j_per_particle_stage1/2.py`), pp and medium jets of
`ape/results` (30-50% PbPb, averaged medium) embedded one to one in oversamples of the same hydro event (300 of the
resampled abe1fcabdf12), jets 20-160 GeV, |y| < 0.3, constituents above 1 GeV, unweighted.

- **The soft event.** frzout samples |y| < 2 (`ymax=2` in `collision.generate_event`): soft particles are flat in eta
  (dN/deta ~ 640, pT density rho ~ 73 GeV per unit area, pT-weighted v_2 ~ 0.12) up to |eta| ~ 1.75 and fall beyond.
  Jets at |y| < 0.3 with R <= 1 need |eta| < 1.3, so this range is enough here. For a boost-invariant medium a wider
  range is exact and costs proportionally: `tools/resample_soft.py --ymax 3` gives the same plateau to |eta| ~ 3
  (tested with 6 oversamples). It matters for forward jets or a forward event-plane reference, not for these jets.
- **Constituent subtraction (CS) does not fit a per-particle count.** `jet_background.py` implements event-wide CS
  (fjcontrib's ConstituentSubtractor is compiled in the env but has no Python binding), with rho(phi) modulated by
  the background's v_2, v_4. A flat rho leaves the modulated background (more of it on the in-plane side of every cone),
  which mimics the signal. Even with the modulation, CS keeps pT flow, not particle number. For pp jets of R = 1:
  - it removes ~40% of the jet's particles above 1 GeV, the tails most;
  - its soft survivors are ~40% of the constituents, and 2.4 times as many as in a cone of background alone (the
    jet's particles take the ghosts);
  - the modulation strips more pT from the in-plane side of the jet (A± -0.02), while the residual adds +0.09.
  The net fake asymmetry for pp jets is A± = +0.010 ± 0.005 (R = 0.75) and +0.021 ± 0.005 (R = 1), with shape errors of
  10-35%. Subtracting a background cone placed in another oversample does not fix it, because the residual depends on
  the jet. CS stays the right tool for pT-flow observables (jet pT, mass, substructure): it is used to find the jets.
- **Cone minus mean soft.** Count all particles within R of the jet axis, found on the CS event, without subtraction.
  Then subtract the mean soft content of the same cone over all oversamples of the medium. In this model soft and
  hard particles are independent and add, so this is exact on average. The flow at all orders, its eta dependence and
  the frzout edge all enter, with no estimate of rho. Closure, against the truth-level cone:
  - pp: the shape within a few % in all bins, A± equal within errors;
  - medium jets: A± truth +0.010, +0.023, +0.024 against +0.015, +0.030, +0.029 (R = 0.4, 0.75, 1), each ± 0.005-0.008;
    pp truth −0.009, −0.004, −0.003;
  - the bias of selecting jets on the embedded event: about +1 particle per jet (+1% of the soft content at R = 1);
  - the cost: errors on A± 1.0-1.5 times those of truth, from the soft fluctuations of the cone (~70 soft particles
    above 1 GeV in R = 1).
  This is the default of the embedded mode. The truth "constituents" (anti-kT) and the "cone" differ by ~10-15% in the
  outer bins: compare truth and embedded with the same definition (`particles = "cone"` in truth mode).
- **The event plane.** The `medium_psi_n`, `medium_v_n` attributes come from the stored medium's `observables.json`,
  computed from the oversamples it had: one for `stored_events/Duke_avg/pbpb_30_50_cent_10k`, whose psi_2 = -0.23,
  v_2 = 0.040. 2000 oversamples give psi_2 = 0.005, v_2 = 0.087. Stage 1's `psi2_source = "soft"` takes psi_2 from the
  soft samples it is given (soft_file).
- **The particle on the axis.** The WTA axis is the direction of a constituent, so each jet has one particle with
  Δj = 0 exactly. Before 2026-12 it was counted in the bin just below 0; now it is left out.

## Data references in `analysis/`

- `HEPData-ins1511868-v1-csv/`: CMS charged-hadron v_2{SP}, v_3{SP} (and cumulants), PbPb 5.02 TeV, up to 100 GeV
  (arXiv:1702.00630). Committed.
- `HEPData-ins1496050-v2-csv/`: CMS charged-hadron R_AA, PbPb 5.02 TeV (arXiv:1611.01664), read by `RAA_stage2.py`.
  Not in the repository (only in the `ape` checkout).
