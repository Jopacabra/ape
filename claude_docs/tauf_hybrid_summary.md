# Formation-time hybrid shower: summary

Short reference for the project: goal, what counts as success, what exists, what was decided and why, what is open.
Details, derivations and numbers are in `HANDOFF_tauf_hybrid.md` (radiation, elastic scattering, known issues) and
`tauf_vacuum_shower.md` (seam with Pythia, vacuum radiation). Look there when a task touches that part.

## 1. Goal and criteria for success

Build the most principled jet shower in a medium that simple ingredients allow: single-emitter GLV spectra at first order
in opacity, ordered in formation time, with vacuum (N_0) and medium-induced (N_1) radiation interfering.

**Success means physics consistency, not agreement with Pythia.** A change is judged by these questions:

- **Right limits.** Does it reproduce the calculation it is built from where that applies (N=1 GLV in a brick, leading-order
  splitting kernels, exact elastic moments)?
- **No double counting and no holes.** Is every emission made exactly once, by Pythia or by the shells? Results should then
  depend only weakly on where the seam is placed (tau_0).
- **Conservation.** Flavour and colour in every branching. Four-momentum too, counting what the static centres and the hard process take up: momentum,
  but no energy in their rest frame. What this leaves out (the balance of the two jets of a dijet) is stated.
- **Frame independence.** Rates and the seam do not depend on rapidity in a boost-invariant medium.
- **Validity.** Is each ingredient used only where its approximations hold (strong ordering of virtualities, small
  angles), and is what happens outside explicit?
- **Nearly-pure GLV first** (user, 2026-12-24). The baseline shows what a minimal GLV cascade predicts. Distance from pp data is not a fault of it, and neither is missing
  coherence between emitters, which GLV does not contain. Other treatments can be layered on top later.
- **Derived, not tuned.** Every limit or scale has a physical reason. Model choices are labelled as such and varied to
  estimate uncertainty. None is fixed by fitting Pythia.

**The comparison with plain Pythia is a diagnostic.** `tests/validate_fsr_veto_pp.py` stays useful for finding bugs, holes
and double counting, and for seeing the effect of a model choice. A difference is a prompt to find its origin. If the
origin is a known difference between the models, it is acceptable and needs no correction. Do not add or choose physics
only because it improves the agreement, and do not take agreement as proof that the physics is right.

## 2. What is built

| Part | Where | Evidence |
|---|---|---|
| Formation-time ordered medium radiation, `tauf_aniso_nn` | `plasma_interaction.ShellAccumulator` | N=1 GLV in a brick, shell by shell, where L >~ pi tau_f |
| Spectrum N_1 of one step by direct integration | `radiation.py` | `tests/test_radiation.py`, against 2D integration over q |
| Its inputs in the frame with u_z = 0, limits at p.u | `plasma_interaction.aniso_rad_dist` | boost-invariance and rapidity tests |
| Running coupling of every vertex, `ALPHA_MAX` | `coupling.py` | `tests/test_coupling.py`, `tests/test_radiation.py`, `tests/test_elastic_sampler.py` |
| Elastic scattering: sampled kicks, exact moments | `plasma_interaction.py` | `tests/test_elastic_sampler.py` |
| Veto of Pythia emissions that form after tau_0 | `pythia.ApeUserHooks`, `formation.py` | `tests/test_fsr_veto.py` |
| Vacuum radiation in the same shells, g -> q qbar, inherited limits | `ShellAccumulator`, `vacuum_shower.py` | `tests/test_vacuum_shells.py` |
| pp reference through the same shells without medium | `parton_evolution.evolve_event_in_vacuum` | - |

The vacuum part needs both `jet.pythia.FSR_TAUF_VETO` and `jet.tauf.VACUUM`, on in `config.yml` since 2026-12-24 and off in a config without them. It has been tested in pp
at parton level. In a medium it has only run in two single trial events (2026-12-15), made before the frame fix, and in the small
test of section 5.

## 3. Design decisions

**Medium radiation**
- A shell releases every 2 pi tau_f of path: at leading log those windows are positive, windows of pi alternate in sign.
- The release only decides that there is an emission. The gluon appears on the parent's recorded path.
- **Position: c_1 tau_f after its source, c_1 = 0.6, tau_f = 2 omega / k_perp^2** (user, 2026-12-24, `emission_position.md`). The source of N_0 is the creation of the parton, that of N_1 the mean of the window's scattering
  centres, and a gluon takes the mean of the two with its share of N_1. That both form with 1 - cos of the phase since their source is GLV at first and second order. 0.6 is the step that forms the same number of gluons:
  derived once the prescription is chosen, not a prediction. Vary 0.4 - 1. With Pythia's shower, the same c_1, but the tau_f of the seam.
- Until the release, the parent is scattered and radiates without the recoil: an error of order x.
- **N_1 alone conserves the energy in the fluid's rest frame** (2026-12-17; together with N_0 see below), like the elastic scatterings: static centres take up momentum, but no
  energy. The parent keeps E - omega and the direction of p - k there. The centres take up ~ 1 / tau_f, the longitudinal transfer that GLV
  needs for an emission anyway. Before, the three-momentum was conserved, and the parent of a gluon with k_perp kept
  ~ k_perp^2 / (2 x (1 - x) E) too much energy (HANDOFF section 2, "Recoil").
- Emission does not reset the parent's clock. This is a model choice beyond N=1.
- Shells are fixed in omega = x E, so recoil does not move them.
- **Radiation follows the parent until it forms, and is fixed in the lab from then on** (`FRAME` "birth", user, 2026-12-24, `turning_emitter.md`). N_1 of every step is turned into cells fixed in the
  lab with the parent's direction, flow and density in that step, and with its sign. N_0 turns with the parent until c_1 tau_f. Every cell counts its own phase relative to the turning parent, and the full
  window of 2 pi contributes to each emission. That N_0 follows is derived for an abelian emitter only. A calculation with a narrow source could check it (section 3 there, not started).
  Rejected: emitting in the step that a gluon comes from, which is a local rate.
- The scattering rate is that of the radiated gluon on quarks and gluons, the same 1 / lambda_g as in the elastic model.
- The sub-eikonal sin(omega_k z) terms (T3 + T4, 21% of N_1 at u = 0) are part of the paper's result and are kept.
- The cuts on k_perp and x use the invariant energy p.u and live in `radiation.py`. The one on q is shared with the elastic
  scattering (`plasma_interaction.momentum_transfer_cutoff`). Every energy in the formula itself is E',
  the one in the frame with u_z = 0 (`subeikonal_terms_and_frames.md`).

- The spectrum is integrated directly, without a network (2026-12-17). In T1 the angle between k and k - q can be integrated in
  closed form, which leaves one smooth 1D integral. This is faster than the network was, more accurate, and has no training domain
  (HANDOFF section 2).

**Coupling** (2026-12-23, `running_coupling.md`)
- **One running alpha_s for every vertex, no fixed-coupling mode.** N_0 and the emission vertex of N_1: alpha_s(k_perp^2), at the k_perp that the gluon has when it is
  emitted, which is k - q if it scatters afterwards. That scale is forced: N_1 has to move the gluons of N_0. Exchanged gluon, in N_1 and in the elastic
  scattering alike: alpha_s^2(q^2), frozen at `ALPHA_MAX`. Debye mass: at 2 pi T, at most `ALPHA_MAX`.
- **`ALPHA_MAX` is the free parameter of the medium** instead of g. The normalization, alpha_s(M_Z), is Pythia's and N_0's. It acts as the effective strength of a soft
  scattering, not as a measured infrared limit of QCD.
- **Next production: shells only (`SHOWER: False`) with alpha_s(M_Z) = 0.118 at two loops** (`ALPHA_S: "two_loop"`, `N0_KT_MIN: 0.65`), decided by the user on 2026-12-23 as the
  principled choice, independent of the comparison with pp data. 0.1365 is an effective value of Pythia's shower. Two loops are the default, `SHOWER: False` has to be set. The brick suite stays at one loop.
- N_1 at u = 0 replaces the removed `iso_analytic`; `flow_lla` is removed too.

**Elastic scattering**
- Static Gyulassy-Wang centres, as in the radiation. No recoil (Braaten-Thoma) energy loss: it would contradict them.
- **One cutoff of the momentum transfer** for the radiation integral and the elastic scattering, Q^2 = Q_FACTOR * energy * mu, from one
  function (2026-12-17). `CUTOFF_FRAME` chooses the energy for both: p.u ("rest", default), or E ("lab", depends on rapidity).
- **The cutoff limits the invariant transfer -t**, because the potential depends on it ("rest"). In the lab this region is tilted: a disk of
  q_perp moved along the flow. The few hard kicks that this adds at the edge make up 20 - 40% of the flow drift, so it cannot be neglected.
  A centred disk in the lab would push partons sideways in the rest frame, where the medium is isotropic. The radiation keeps q_perp < Q,
  since its q integral converges and the tilt is an effect of about 2% (2026-12-17, HANDOFF section 3).
- **The edge is expanded to first order in `flow_sampled`, like its kernel** (2026-12-17). Its mean drift is then within 3% of the exact one for
  p.u > 3 mu (checked up to u_perp = 0.7). Before, the unexpanded edge gave up to 50% too much drift below 10 GeV, so earlier `flow_sampled` results have to be redone
  where soft partons in strong transverse flow matter.
- `flow_sampled` (the standard) samples the SSV kernel, of first order in q/E like the flow corrections of the radiation. It is not
  valid below p.u ~ 3 mu, where it heats partons, so thermalization is on by default with it.
- `flow_sampled_exact` is the alternative to all orders in q/E: the momentum is rotated in the fluid's rest frame, p.u is conserved at
  any energy, and the flow drift follows from the boost. It goes beyond the accuracy of the radiation.

**Soft partons**
- There is no fixed minimum energy (2026-12-17). Radiation ends at p.u = 2 sqrt(2) mu, the limit in `radiation.kinematic_domain`.
  Before, partons with a lab energy below `EMIN` = 3 GeV got a thermal momentum. This stopped radiation far above its threshold
  (3 GeV is 2 sqrt(2) mu at T = 0.46 GeV) and depended on rapidity.
- **Validity:** at p.u = 3 mu the cutoff Q reaches p.u. Below, neither the expansion in q/E nor static centres hold.
- `jet.thermalization` takes partons below p.u = 3 mu out of the shower. They follow their fluid cell to the end of the medium and get
  a thermal momentum in its frame there. Their energy is lost. It is on by default with `flow`
  and `flow_sampled`, and off with `flow_sampled_exact`.
- The boost gives these partons the flow of the medium. `jet.thermalization.CONTROLS` also writes every event with a random azimuth
  or with their direction from before, from the same shower (2026-12-26, `thermal_direction.md`).
- **Uncertainty:** static centres never thermalize a parton. They only make its direction isotropic in the fluid's frame, so
  `flow_sampled_exact` without thermalization keeps too many soft partons (with the Braaten-Thoma estimate, real ones have
  E / (dE/dx) ~ 2.6 fm at 2 GeV and T = 0.3 GeV). Thermalizing at once removes too many. Observables that differ much between the two
  are not predictions of this model.
- In the stored 30-50% event (120 cascades of 50 GeV gluons with N_0), partons below 3 GeV carry 13% of the energy at the end with
  `flow_sampled`, 18% with `flow_sampled_exact` (10% with thermalization), and 5% with the old `EMIN`. The energy within 0.4 of the
  axis is 0.70, 0.73 (0.74) and 0.69 of the initial one.

**Seam with Pythia**
- An emission belongs to Pythia if it forms at proper time below tau_0. Proper time is the medium's clock and makes the cut
  boost invariant.
- Veto and fill share one implementation (`formation.py`). Any difference double-counts or leaves a hole.
- One c_1 = 0.6 (`jet.tauf.C1`) for veto, fill and all positions (user, 2026-12-25; the seam had 1 before). Not validated in pp yet: the primary mode, shells only, comes first.
- With `SHOWER: False` there is no seam: the shells make the whole shower from the hard process on, also before the medium
  (2026-12-21, `tauf_vacuum_shower.md` section 1).

**Vacuum radiation**
- **Shells only, with N_0 in the soft form of N_1** is the baseline (`N0_SOFT`, user, 2026-12-24): no g -> q qbar. With Pythia's shower: full leading-order kernels, continuous with it at the seam.
- For gluons, N_0 and N_1 both end at x = 1/2 (N_1 since 2026-12-22): the gluons are identical, and the shower follows the harder one as the emitter, with its
  clock (`tauf_vacuum_shower.md` section 3).
- **One lower limit of k_perp** (user, 2026-12-24): max(mu, `N0_KT_MIN`) in the medium for N_0 and N_1, `N0_KT_MIN` outside. N_0 below mu is screened, not lost: its clock starts again when mu(T) has fallen
  below its k_perp, or at the exit. Until then it has no interaction with the medium: in the hydro event these gluons miss 25 - 30% of the scattering centres. Details: `tauf_vacuum_shower.md` section 4.
- N_0 + N_1 are released together when the first window closes, so that medium suppression removes real vacuum emissions
  instead of being clipped. There is no separate release phase for N_0 any more: it only served to place gluons earlier.
- A g -> q qbar ends the gluon when it happens. Whatever the gluon emitted later is dropped, and the quarks take over.
- **Every daughter is a complete GLV emitter from its birth,** with full N_0 and N_1 (user, 2026-12-24). The virtuality ceiling (`N0_KAPPA`) is gone: it reduced N_0 but not N_1. That a
  daughter is created over a finite time is a known limitation of iterating GLV, not patched in one place. The price is more wide-angle radiation, which depends on
  `N0_KT_MIN` (`tauf_vacuum_shower.md` section 4).
- A parton's own emissions, N_0 or N_1, do not limit it: its clock orders them, and off one emitter they are independent.
- Partons from Pythia get the scale where their shower *started*, not `event[i].scale()`, which would lose vetoed emissions.
- `RAD_GENS` counts the generations that radiate, N_0 and N_1 alike (2026-12-20); later ones only scatter. `null`, no limit, is the
  standard. `RAD_GENS = 1` (only the handed-over partons radiate) is meant to stay close to single-emitter GLV.
- Emissions that recoil has made impossible are dropped, not sampled again, for N_0 and N_1 (since 2026-12-23). Their expected numbers cover the whole phase space
  that was open when the shell was filled, so this gives the Poisson number of the part that is still open.
- **N_0 conserves the energy in the rest frame of the hard process,** which takes up the momentum (2026-12-23, `recoil_schemes.md`). Before, it conserved the
  three-momentum, and partons gained energy. omega and k_perp of an emission are defined in that frame. Accepted: the jets of a dijet no longer balance exactly.
- **N_0 and N_1 on an equal footing** (2026-12-23). They interfere, so a gluon has no definite origin. Every emission shares its recoil between hard process and
  scattering centres, in proportion to N_0 : N_1 in its shell; both drop what recoil has closed; both appear at the same place for the same share, c_1 tau_f of their own omega and k_perp after their source.
- Its kinematic edges are taken where the parton has rapidity 0 (E -> p_T), so N_0 does not depend on rapidity.
- No limit to half of each colour dipole. It improves agreement with Pythia, but goes beyond a single GLV emitter.
- The pp reference uses the same shells, so that errors of the shower model largely cancel in medium / vacuum ratios.

**Implementation**
- Pythia is initialized once per run and reseeded for every event (2026-12-17), instead of once per event. Event by event this is
  identical for equal initialization, and the distribution does not depend on it as long as the estimated maximum cross section holds
  (no violation in 10^8 trials). A fixed `mode.SEED` gives other hard events than before.
- Together with direct medium interpolation and faster cosines in T1, this makes production 2.4 times faster, with the same results to
  rounding (`tauf_shower_overview.md`, section 3.6).

## 4. What the Pythia diagnostic shows

Parton-level jets have about 1.2 times Pythia's multiplicity and mean mass. The likely origin is wide-angle radiation from
hard-process partons: a GLV emitter fills its forward hemisphere, while Pythia shares each dipole between its two ends.
This is supported by a test, not proven, and accepted as a model difference. Moving tau_0 from 0.1 to 0.6 fm changes multiplicity and mass by
only a few percent. The jet rate changes by about 11% since the new recoil (5% before): Pythia and the shells take up recoil differently. A test with the old
seam function shows that this is not a hole in the seam (`recoil_schemes.md` section 8).

## 5. Open

- **Medium:** runs with the vacuum shells and current code, checking the log, the `rad_*` diagnostics and energy loss. A first
  test (12 dijets in the stored 30-50% event) ran cleanly. There is no large production with the current code yet. Events made
  before the energy-conserving recoil of N_1 (2026-12-17) have partons that lose too little energy.
- **Frame of a turning parton** (2026-12-24): "birth" is the default everywhere, also without an entry in the config. The name got a new meaning: configs from before that say "birth" now run
  with it. Open: whether N_0 follows the emitter in QCD (`turning_emitter.md` section 3). `ALPHA_MAX` has not been fitted with it. *Effect on the fitted g of the two older choices* (2026-12-22, same hard
  events, see **Coupling** below): 2.126 +- 0.100 with "current", 2.124 +- 0.098 with the old "birth".
- **Angular ordering of N_0** (off by default): to be decided on physics, see `tauf_vacuum_shower.md` section 7.
- **Position of the gluons** (new on 2026-12-24): the effect on R_AA is not measured and `ALPHA_MAX` not refitted with it. N_1 of the first window and at the exit still starts somewhat early
  (`emission_position.md` section 4).
- **Release time of Pythia's kept emissions** (c_1 tau_f after birth) is provisional.
- **For the work on Pythia's shower, after the changes to shells only** (user, 2026-12-25): the pp comparison with c_1 = 0.6 at the seam, and whether the seam should use the soft formation time 2 x E / k_perp^2 like the
  rest of the shells. Arguments and recommended assumptions: `tauf_vacuum_shower.md` section 7, point 4.
- **Double count of screened gluons** (noted 2026-12-24, left as it is): N_1 above the lower limit contains gluons scattered up from below it, which N_0 still holds and emits when the mask lifts. Size not
  measured (`tauf_vacuum_shower.md` section 4).
- **Overlap of N_1 with elastic scattering (pinned indefinitely, 2026-12-16):** the first elastic kick of a vacuum gluon is also part of
  N_1. A first-order double count of about 19% of N_1 in a 4 fm brick (8% when gluons appeared at pi tau_f). It changes the
  k_perp shape, not the number of gluons. No correction for now: consistency of the shower picture comes before any change
  to the elastic scatterings. Keep an eye on the size (`tests/validate_elastic_overlap_brick.py`). See
  `HANDOFF_tauf_hybrid.md` section 3.
- **Medium results from before 2026-12-16** used a wrong normalization of N_1 and have to be redone (HANDOFF section 2).
- **The (k.u)^2 part of term 4** is not Lorentz invariant and makes N_1 vary with rapidity by up to 15%. To be checked in the
  derivation.
- **pp comparison** (section 4) was made before the change of N_0's edges, which reduces N_0 of forward partons.
- **pp against data** (2026-12-23, `pp_comparison.md`): with today's coupling the shells fragment too softly, with and without Pythia's shower. alpha_s(M_Z) = 0.118 at
  two loops removes most of it, but needs an infrared cutoff of 0.65 GeV, which gives about half of the effect in D(z). Without ISR and MPI, jets
  below about 80 GeV are missing. A pilot in the 30-50% hydro event
  with shells only and 0.118 (2026-12-23, 100 events, `evolve_jet.py`) ran without errors; it tested the workflow, not the physics. Values of `ALPHA_MAX` from one loop do not carry over.
- **Default `ALPHA_MAX` = 0.36, preliminary** (2026-12-23, shells only, two loops, stopped at 12770 events): CMS hadrons 19 - 165 GeV 0.358 +- 0.084, 48 - 165 GeV 0.226 +- 0.100,
  ATLAS jets R = 0.4 0.253 +- 0.026. At the hadrons' value the ATLAS jet R_AA is 0.88 of the data. A precise fit waits until
  `N0_KT_MIN` is settled. This value is from before the virtuality ceiling was removed and N_0 got the soft form. Details: `running_coupling.md` section 7.
- **Without the virtuality ceiling** (2026-12-24): in pp the rate of parton-level jets (R = 0.4, 40 - 160 GeV) falls from 0.83 - 0.94 to 0.53 - 0.60 of Pythia's, and the energy of a 100 GeV gluon outside 0.4 rad
  grows from 0.20 to 0.23 at `N0_KT_MIN` = 1.5 GeV and from 0.21 to 0.32 at 0.65 GeV. Against pp data (shells only, 0.118, `pp_comparison.md`)
  the rate of R = 0.4 jets changes by a factor 1.5 between cutoffs of 0.65 and 1.5 GeV, jets of R = 1.0 relative to R = 0.2 are 1.75 to 1.09 of the data (0.80 before), and no cutoff describes
  D(z). This comes from the iteration: with `RAD_GENS: 1` the jet rate and the ratios of radii do not depend on the cutoff. R_AA and `ALPHA_MAX` have to be redone, with `N0_KT_MIN` varied.
- **After the new recoil** (2026-12-23, `recoil_schemes.md`): no R_AA with useful precision yet. All earlier medium results and fits of
  the coupling, with vacuum radiation, are from before it: jets then had too much energy, in the medium and in the pp reference. For later review: recoil exactly
  along the emitter (B') for N_0 and N_1, and the density of dropped emissions.
- **Earlier fit of ALPHA_MAX, one loop with Pythia's shower** (2026-12-23, code of 96870f0, stopped at 4424 events): hadrons 0.266 +- 0.055, ATLAS jets R = 0.4 0.157 +- 0.015. The running does
  not clearly reduce the disagreement of hadrons and jets: at the hadrons' coupling the ATLAS jet R_AA is 0.79 of the data, 0.76 with fixed g. Details: `running_coupling.md`
  section 7.
- **Fits of the fixed coupling g, until 2026-12-23.** Last one for hadrons (2026-12-22, code of 2c3d14a: N_1 of gluons up to x = 1/2 and the new virtuality ceiling included): CMS charged
  hadrons, 30-50%, 19 - 165 GeV, 9324 events, `FRAME` "current": **g = 2.126 +- 0.100** (data 0.096, simulation 0.029), chi^2/ndf = 7.2/11,
  alpha_s = 0.36. 48 - 165 GeV alone: 1.938 +- 0.175. "birth": 2.124 +- 0.098. The fit of 2026-12-18 ("birth", older code) gave 2.176 +- 0.091;
  at fixed g, R_AA is now 0.02 - 0.04 lower on average over the bins. As before, the model's R_AA rises more slowly with p_T than the data's. Results:
  `coupling_fit/output_2026-12-22_{current,birth}/` (not in git).
- **Jets against hadrons** (2026-12-23, code of 36dfc9f, `FRAME` "current", no soft-parton limit, 9324 events, the same events for hadrons and
  jets; `coupling_fit/output_jets_36dfc9f/`, not in git). Separate fits of g; differences with the simulation error from shared bootstrap replicas:

  | data | g | g - g(hadrons) |
  |---|---|---|
  | CMS charged hadrons, 19 - 165 GeV | 2.118 +- 0.094 | |
  | hadrons 19 - 48 / 48 - 165 GeV | 2.126 +- 0.093 / 1.930 +- 0.181 | |
  | ATLAS jets R = 0.4, 79 - 199 GeV (30-40% + 40-50%) | 1.844 +- 0.059 | -0.27 +- 0.11 |
  | CMS jets R = 0.4 / 0.6 / 1.0, 250 - 400 GeV | 1.754 +- 0.119 / 1.616 +- 0.148 / 1.552 +- 0.196 | -0.36 / -0.50 / -0.57 (+- 0.15 - 0.22) |
  | ALICE charged jets R = 0.4 / 0.6, 30 - 120 GeV | 1.992 +- 0.143 / 2.094 +- 0.225 | -0.13 +- 0.17 / -0.02 +- 0.24 |

  - The jet data agree with each other (ATLAS - CMS at R = 0.4: 0.09 +- 0.13; ALICE lies between jets and hadrons, within ~1 sigma of both,
    because of its 17 - 23% systematic errors). The tension is between hadrons and jets: ~2.5 sigma for ATLAS.
  - Within the hadrons, 19 - 48 GeV minus 48 - 165 GeV is +0.20 +- 0.13 (correlated data errors included; +0.17 +- 0.11 to +0.30 +- 0.10 for
    correlation lengths 0 to infinity): a hint, not established, that the model's loss has the wrong dependence on energy, with the
    high-pT hadrons (1.93) on the side of the jets. The full hadron fit is ~ the low-pT one because those bins have the smallest errors.
  - g falling with R in CMS (1.75, 1.62, 1.55) is what the missing medium response would do; restoring it would raise the jets' g, towards
    the hadrons. The fixed coupling was a candidate for the energy dependence: hence the running one.
  - The soft-parton limit of the fit (5 GeV or 5% of pTHat) does not matter for hadrons (2.126 vs 2.118) but raises jet R_AA by 15 - 35%
    (pilot, `coupling_fit/README.md`); it is now off.
- **Soft form of N_1** (noted 2026-12-22): N_0 uses the full leading-order splitting functions, N_1 the soft limit of GLV. That limit is more than
  P(x) -> 2 C_R / x: it also drops the emitter's own scattering after the split and the (1 - x) in the formation time. Ending N_1 of gluons at
  x = 1/2 is exact for a kernel symmetric in x <-> 1 - x, but the soft form is symmetric only to leading order in x.
  - *It does not cause the loss of hard gluons with recoil:* that appears in vacuum too, with the full splitting functions. The emitter has less than
    2 omega left when the gluon is due (`brick_suite.md`).
  - *Size,* a rough estimate for N_1 of a 100 GeV gluon in the 4 fm brick: 4.19 gluons and 33 GeV now; 3.98 and 31 with the full P(x) as a factor; 4.33 and 38
    with tau_f from x (1 - x) as well. The two partly cancel, so do not add P(x) alone. Quark: 1.91 and 18, 1.75 and 14, 2.00 and 26 (the last
    depends on x -> 1).
  - *Possible next step, not decided:* the full-x result at first order in opacity in a static medium as a comparison in the brick suite. Starting points,
    not read yet: arXiv:1804.07593 (gluon jets), 1103.1074 and 1109.5619, 1903.06170 (all channels). No full-x result with flow is known to us.
- **The soft form everywhere** (`N0_SOFT`, 2026-12-24; planned by the user since 2026-12-22): N_0 uses P(x) = 2 C_R / x like N_1, without g -> q qbar, with shells only, so all
  radiation is the same approximation at all times (`tauf_vacuum_shower.md` section 3). **It is the baseline** (user, 2026-12-24): on in `config.yml` and in the configs of the coupling
  fit. A config without the entry still gets the full kernel (`config.py`). The other parts of the soft limit
  above (the emitter's scattering after the split, 1 - x in the formation time) are the same for N_0 and N_1, up to the seam, which it does not have.
- **Older radiation models:** `aniso_NN` still conserves three-momentum, not energy, and lets a gluon emit the harder gluon.
- **Soft heavy quarks** are evolved with massless kinematics, also near and below their mass, where `EMIN` used to stop them.
- **Heavy quarks:** soft gluons off them always stay with Pythia. Q^2 - m^2 in the seam would fix it.
