# Open points

The one list of what is open, decided but not done, or deliberately left (user's list of 2026-12-28, checked against the code of 40f7142). The other documents have the
details and refer to it. Remove an item when it is settled, and record the result in its document.

**Where the model stands.** Baseline: shells only (`SHOWER: False`, `N0_SOFT: True`, two loops, `N0_KT_MIN` 0.65 GeV, `C1` 0.6, `FRAME` "birth"). The preliminary fit with this
radiation physics gives **`ALPHA_MAX` = 0.40** (`running_coupling.md` section 7).

## First

- **`N0_KT_MIN`: confirm and justify.** 0.65 GeV was chosen because alpha_s at two loops breaks down below (pole at 0.38 GeV; Pythia refuses 0.60). It has no other physical meaning, but wide-angle
  radiation and the pp jet rate depend on it (`tauf_vacuum_shower.md` section 4). Settle the value and the range to vary.

## Radiation (N_0 and N_1)

- **(k.u)^2 in T4** is not Lorentz invariant; with it, N_1 varies by up to 15% with rapidity. Check the derivation (`subeikonal_terms_and_frames.md` section 4).
- **cos phi flow term:** does its size agree with a boost? Not tested yet; the comparison is subtle (same section).
- **Does N_0 follow a turning emitter?** Derived only for an abelian emitter. Idea: N = 1 GLV at finite x with a narrow source (`turning_emitter.md` section 3).
- **Uncertainty of c_1.** 0.6 is a matching coefficient: the step at c_1 tau_f that has formed as many gluons at any time as the weight 1 - cos of GLV. Another condition gives another value. Part of the
  theory uncertainty: vary 0.4 - 1 (`emission_position.md`).
- **N_1 in the first window** starts too early relative to the mean of its contributions, more than in later windows. Would another c_1 remove this? c_1 moves all windows alike, so it cannot remove the
  *difference* between them; whether what is left matters is open (`emission_position.md` section 4).
- **Uncertainty of the coupling's scales.** At leading order the scales k_perp^2 and q^2 are choices. The estimates are from one loop and have to be repeated with two. The emission vertex freezes at
  `N0_KT_MIN`, which also cuts N_0: a clean variation needs its own setting (`running_coupling.md` section 6).
- **Vacuum radiation with k_perp < mu in the medium.** It waits until the medium has cooled or ended. To check against the literature on the Ter-Mikayelian effect and transition radiation, in
  particular near k_perp ~ mu, where the rule probably keeps too many gluons (`tauf_vacuum_shower.md` section 4).

## Recoil (`recoil_schemes.md`)

- **Recoil exactly along the emitter (B'),** for N_0 and N_1 together. Keeps k_perp exact and removes the tilt of the pair at the seam.
- **Order of releases.** An emission is checked against momenta that can contain the recoil of one that forms later but was released earlier. Possibly no more than a local uncertainty of energy and momentum.
- **Dijets are unbalanced** by the local recoil: A_J is about a third larger than with a global rebuild. Accepted. State it with every result that it may affect.

*Settled:* dropping what the emitter cannot afford is exact, and the change of x between filling and emission is negligible with `N0_SOFT` (section 7 there).

## Colour coherence (`coherence_and_angular_ordering.md`)

- **Angular ordering of N_0:** off. The default is to be decided on physics.
- **Wrong angle of the colour partner:** partons that radiated in Pythia often get the angle to their own gluon. Fix planned. Matters only with Pythia's shower and ordering on.
- **Missing interference in N_1:** narrow pairs radiate as independent emitters, probably too much. First measure the share of N_1 from daughters within 1 / m_D of their sibling.
- **Antenna calculation** for N_0 and N_1 together: possible at first order in opacity, but a large change.

## Hybrid with Pythia's shower (after shells only)

- **Revisit the accepted flavours** when the hybrid workflow is run (user, 2026-12-28). For now: u, d, s, gluons and photons, diquarks only as beam remnants, and no heavy quarks in Pythia's showers or in the
  shells (`tauf_hybrid_summary.md` section 3, `tauf_vacuum_shower.md` section 3). What to look at (Claude):
  - *Chemistry of the jets:* Pythia's own shower has g -> c cbar and b bbar, and we leave them out, in pp and medium alike. How much does that change what is compared with data?
  - *Events rejected because of MPI* (2.8%): more likely the more MPI an event has, so the sample is slightly biased towards low activity.
  - *Allowing heavy quarks* would need masses in the kernels of the shells, N_0 and N_1, and the same flavours on both sides of the seam.
- **Seam comparison with c_1 = 0.6.** All results have c_1 = 1, and five flavours in g -> q qbar (`tauf_vacuum_shower.md` section 6).
- **Soft formation time in the veto,** instead of the full one, to be consistent with the shells (user, 2026-12-28). Not implemented (`tauf_vacuum_shower.md` section 7).
- **Release time of Pythia's kept emissions:** the same rule as in the shells (user, 2026-12-28). c_1 is shared already; tau_f follows with the point above.
- **Quark masses:** Pythia has them, the shells do not. Heavy quarks are therefore not allowed.

## Deliberately left

- **First elastic kick of a vacuum gluon:** also part of N_1, through the diagram in which the emitted gluon scatters. About 19% of N_1 when last measured. To check, and to measure again with the present
  positions of the gluons (`HANDOFF_tauf_hybrid.md` section 3).
- **Screened gluons:** N_1 can scatter a gluon from below the lower limit of k_perp to above it, while N_0 still holds it and emits it later. By our argument a double count; its size is not measured
  (`tauf_vacuum_shower.md` section 4).
- **R_AA below about 6 GeV:** not clear how to judge it. MPI partons that are quenched, the soft particles from hydro, and the normalization of pp. The plan for an open rapidity window addresses the normalization
  (`production_analysis_notes.md`).

## Soft partons and thermalization

- **Matching to hydro:** vary `PU_OVER_MU` (2, 3, 5, off) and find the p_T above which results agree.
- **Model noise:** check for every observable what the treatment of thermalized partons does to it. Comparisons of schemes with high statistics have not been made (`thermal_direction.md`).

## Baseline without transverse flow (`jet.FLOW` "none")

- **Fit `ALPHA_MAX`** with `coupling_fit/ape_config_no_flow.yml`, then a **production** paired with the "isotropic" run, to see whether its in-plane excess in Δj is geometry (user, 2026-12-30). The mode is built and tested,
  neither has been run (`production_analysis_notes.md`, "Baseline without transverse flow").

## Validation (`brick_suite.md`)

- **Not covered:** flow, hard process, handover from Pythia, production settings. Only E = 100 GeV and T = 0.3 GeV.
- **Shell grid:** loses about 6% of the (soft) gluons with the 3 x 2 points of production.

## Production and event output (`event_storage.md`, `production_analysis_notes.md`)

- **Inclusive observables with an open rapidity window** (user, 2026-12-29; not started): one process-level sample with a hard cut at pTHat 1 GeV and our shower, for observables from 2 GeV. The present window of 0.1 makes the hard part of
  curves with soft particles hundreds of times too small. First a comparison with pp hadrons, since the leading-order rate is probably too large at 2 - 4 GeV. Steps in `production_analysis_notes.md`, "Inclusive observables with an open rapidity window".
- **Two pT-hat runs:** matching (2 - 10 GeV) and jets (10 - 360 GeV). Needs pilots, code to combine runs (each now has its cross section), and a parton-level analysis of the matching.
- **Cross section with Pythia's shower:** `cross_section.py` refuses `SHOWER: True`, whose rejected events depend on the medium's tau0. Settle with the hybrid (`production_analysis_notes.md`, "Cross section per run").
- **Curves with soft particles** (R_AA, v_n) from before 2026-12-29 used a cross section about 10 times too large. The numbers in the documents that came from it are marked, not made again. The window of
  rapidity makes such curves wrong with the right cross section too (point above).
- **Decays:** UrQMD keeps pi0, K0, Lambda etc., Pythia decays them. Possibly decay the soft hadrons with Pythia.
- **Centrality** is not determined when the medium is made.
- **Hard scatterings per collision:** `--stream aa` has one per soft event. It should have a Poisson number with mean N_hard = <N_coll> sigma_gen / sigma_NN.
- **`--pairing all`** is too expensive with many oversamples: add a fixed number per hadronization.
- **Two files per hard event:** write one stream per task.
- **`KEEP_EVENT` in job arrays:** tasks race for a directory, and it stops at 100.

## Analysis (`signed_delta_j.md`, `signed_eec.md`)

- **Background subtraction for jets:** the methods for Delta j and the EEC are placeholders for a more detailed look, which includes the next three points.
- **Jet input threshold of Delta j:** 1 GeV after subtraction lowers the jet p_T by about 9%. The EEC has none.
- **Normalization of the EEC:** 1 / p_T^2 of every jet biases large R_L at R = 1. Alternatives: a ratio of sums, or a fixed p_T per bin.
- **Selection of jets:** upward fluctuations of the background help jets to pass. Measure it with matched truth jets.
- **Errors of the EEC:** the weighted bootstrap is not robust. Use percentiles.
- **Untested:** gamma-jet, the "eta" direction, event-by-event media. For real data, the background has to come from data.

## Code

- **`tests/validate_elastic_overlap_brick.py`** exists only in the user's checkout, not in git. The numbers of the double count of the first elastic kick come from it (`HANDOFF_tauf_hybrid.md` section 3).
- **`== np.nan` is always false:** `observables.py:398`, `487`, `593`.
- **`osg/`** calls `ebe_ape.py`, which no longer exists.
- **`tests/test_parton_propagation.py`** uses the old interface and fails.
- **`fragz0`** uses the initial momentum of the partons, not the showered pp reference.
