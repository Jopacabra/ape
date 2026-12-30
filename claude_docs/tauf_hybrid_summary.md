# Formation-time shower: summary

Short reference for the project: goal, criteria, what exists, what was decided and why. Brought up to date on 2026-12-28 (branch `claude/species-list`).

- **What is open:** `open_points.md`, the only list.
- **Details:** `HANDOFF_tauf_hybrid.md` (N_1, elastic scattering), `tauf_vacuum_shower.md` (N_0, seam with Pythia), and the documents named below.
- **Introduction for colleagues:** `tauf_shower_overview.md`.

## 1. Goal and criteria for success

Build the most principled jet shower in a medium that simple ingredients allow: single-emitter GLV spectra at first order
in opacity, ordered in formation time, with vacuum (N_0) and medium-induced (N_1) radiation interfering.

**Success means physics consistency, not agreement with Pythia.** A change is judged by these questions:

- **Right limits.** Does it reproduce the calculation it is built from where that applies (N=1 GLV in a brick, leading-order
  splitting kernels, exact elastic moments)?
- **No double counting and no holes.** Is every emission made exactly once? With Pythia's shower, results should then
  depend only weakly on where the seam is placed (tau_0).
- **Conservation.** Flavour and colour in every branching. Four-momentum too, counting what the static centres and the hard process take up: momentum,
  but no energy in their rest frame. What this leaves out (the balance of the two jets of a dijet) is stated.
- **Frame independence.** Rates and the seam do not depend on rapidity in a boost-invariant medium.
- **Validity.** Is each ingredient used only where its approximations hold, and is what happens outside explicit?
- **Nearly-pure GLV first** (user, 2026-12-24). The baseline shows what a minimal GLV cascade predicts. Distance from pp data is not a fault of it, and neither is missing
  coherence between emitters, which GLV does not contain. Other treatments can be layered on top later. No partial treatments: nothing that acts on only one of N_0 and N_1, or on some terms of N_1.
- **Derived, not tuned.** Every limit or scale has a physical reason. Model choices are labelled as such and varied to
  estimate uncertainty. None is fixed by fitting Pythia.

**The comparison with plain Pythia is a diagnostic,** for bugs, holes and double counting, and for the effect of a model choice. A difference is a prompt to find its origin. If that
is a known difference between the models, it is acceptable. Do not add or choose physics only because it improves the agreement, and do not take agreement as proof.

## 2. What is built

| Mode | Settings | State |
|---|---|---|
| **Shells only, the baseline** | `SHOWER: False`, `FSR_TAUF_VETO: True`, `VACUUM: True`, `N0_SOFT: True` (as in `config.yml`) | in use |
| Hybrid with Pythia's shower | `SHOWER: True`, `FSR_TAUF_VETO: True`, `VACUUM: True`, `N0_SOFT: False` | runs, not validated with the present settings, see `open_points.md` |

| Part | Where | Evidence |
|---|---|---|
| Formation-time ordered radiation, `tauf_aniso` | `plasma_interaction.ShellAccumulator`, `LabShellAccumulator` (`FRAME` "birth") | N=1 GLV in a brick, shell by shell, where L >~ pi tau_f |
| Spectrum N_1 of one step by direct integration | `radiation.py` | `tests/test_radiation.py`, against 2D integration over q |
| Its inputs in the frame with u_z = 0, limits at p.u | `plasma_interaction.aniso_rad_dist` | boost-invariance and rapidity tests |
| Running coupling of every vertex, `ALPHA_MAX` | `coupling.py` | `tests/test_coupling.py`, `tests/test_radiation.py`, `tests/test_elastic_sampler.py` |
| Elastic scattering: sampled kicks, exact moments | `plasma_interaction.py` | `tests/test_elastic_sampler.py` |
| Vacuum radiation in the same shells | `ShellAccumulator`, `vacuum_shower.py` | `tests/test_vacuum_shells.py` |
| pp reference through the same shells without medium | `parton_evolution.evolve_event_in_vacuum` | - |
| Veto of Pythia emissions that form after tau_0 | `pythia.ApeUserHooks`, `formation.py` | `tests/test_fsr_veto.py` |
| Production pipeline in a brick against GLV | `tests/brick_suite.py` | `brick_suite.md` |
| Fit of `ALPHA_MAX` to R_AA of hadrons and jets | `coupling_fit/` | `coupling_fit/README.md` |

## 3. Design decisions

**Hard process**
- Dijets or photon-jet from Pythia, with weights. Without `SHOWER` there is no ISR, MPI or beam remnant.
- **Light quarks, gluons and photons only** (user, 2026-12-28), because the kernels are massless. An event with a heavy quark anywhere in Pythia's record is rejected and drawn again. In the baseline this
  removes 5 - 8% of the hard scatterings, nearly independent of pT-hat (measured at |y| < 0.1): those with a c or b from the sea of the proton. This changes the chemistry of the jets. Diquarks do not occur there.
  - *With Pythia's shower* (proposed by Claude, accepted for now by the user, 2026-12-28; to be revisited, `open_points.md`): diquarks are accepted as beam remnants, and only as such (`hard_particles.allowed_in_event`). They are not evolved, and
    the strings need them. The showers of Pythia have three flavours (`tauf_vacuum_shower.md` section 3), so that what is rejected is nearly only heavy quarks of the hard process, 6.5%, and with MPI also
    2.8% for heavy pairs (1.6%) and quarkonia (1.0%) made there and lepton pairs. (p_T-hat 50 - 200 GeV, |y| < 1, 5000 - 10000 events per setting, 2026-12-28.)
- A fixed `mode.SEED` gives the same hard scatterings again. Pythia is initialized once per run and reseeded for every event.

**Medium radiation**
- **The window is the physics to keep.** A shell releases every 2 pi tau_f of path: at leading log those windows are positive, windows of pi alternate in sign. The release only decides that there is
  an emission, and the full window contributes to it. Emitting in the step that a gluon comes from would be a local rate (rejected).
- **Position: c_1 tau_f after its source, c_1 = 0.6, tau_f = 2 omega / k_perp^2** (`emission_position.md`). The source of N_0 is the creation of the parton, that of N_1 the mean of the window's scattering
  centres; a gluon takes the mean of the two with its share of N_1. That both form with 1 - cos of the phase since their source is GLV at first and second order. 0.6 is a matching coefficient, not a
  prediction.
- **Radiation follows the parent until it forms, and is fixed in the lab from then on** (`FRAME` "birth", `turning_emitter.md`). That N_0 follows is derived for an abelian emitter only.
- Emission does not reset the parent's clock. This is a model choice beyond N=1.
- Shells are fixed in omega = x E, so recoil does not move them.
- The scattering rate is that of the radiated gluon on quarks and gluons, the same 1 / lambda_g as in the elastic model.
- The sub-eikonal terms (T2 - T4; T3 + T4 are 21% of N_1 at u = 0) are part of the published result and are kept.
- The cuts on k_perp and x use the invariant energy p.u and live in `radiation.py`. Every energy in the formula itself is E', the one in the frame with u_z = 0 (`subeikonal_terms_and_frames.md`).

**Coupling** (`running_coupling.md`)
- **One running alpha_s for every vertex.** N_0 and the emission vertex of N_1: alpha_s(k_perp^2), at the k_perp that the gluon has when it is
  emitted, which is k - q if it scatters afterwards. That scale is forced: N_1 has to move the gluons of N_0. Exchanged gluon, in N_1 and in the elastic
  scattering alike: alpha_s^2(q^2), frozen at `ALPHA_MAX`. Debye mass: at 2 pi T, at most `ALPHA_MAX`.
- **alpha_s(M_Z) = 0.118 at two loops** (user, 2026-12-23), as the principled choice, independent of pp data. It needs `N0_KT_MIN` >= 0.65 GeV. The brick suite stays at one loop.
- **`ALPHA_MAX` is the free parameter of the medium,** the effective strength of a soft scattering. The preliminary fit with the present radiation gives 0.40 (hadrons 0.403 +- 0.087).

**Vacuum radiation** (`tauf_vacuum_shower.md`)
- **Soft form, as in N_1** (`N0_SOFT`): P(x) = 2 C_R / x, no g -> q qbar. All radiation is then the same approximation.
- For gluons, N_0 and N_1 both end at x = 1/2: the gluons are identical, and the shower follows the harder one as the emitter, with its clock.
- **One lower limit of k_perp:** max(mu, `N0_KT_MIN`) in the medium for N_0 and N_1, `N0_KT_MIN` outside. N_0 below mu is screened, not lost: its clock starts again when mu(T) has fallen
  below its k_perp, or at the exit.
- N_0 + N_1 are released together when the first window closes, so that medium suppression removes real vacuum emissions instead of being clipped.
- **Every daughter is a complete GLV emitter from its birth,** with full N_0 and N_1. That a daughter is created over a finite time is a known limitation of iterating GLV. The price is more
  wide-angle radiation, which depends on `N0_KT_MIN`.
- A parton's own emissions do not limit it: its clock orders them, and off one emitter they are independent.
- `RAD_GENS` counts the generations that radiate, N_0 and N_1 alike; later ones only scatter. `null`, no limit, is the standard.
- The kinematic edges are taken where the parton has rapidity 0 (E -> p_T), so N_0 does not depend on rapidity.
- No angular ordering (option, off) and no limit to half of each colour dipole: neither is part of a single GLV emitter.
- The pp reference uses the same shells, so that errors of the shower model largely cancel in medium / vacuum ratios.

**Recoil** (`recoil_schemes.md`)
- **Energy is conserved in the rest frame of what takes up the momentum:** the hard process for N_0, the fluid (static centres) for N_1. The parent keeps E - omega and the direction of p - k there. The
  momentum that is taken up, ~ 1 / tau_f, is the longitudinal transfer that GLV needs for an emission anyway.
- **N_0 and N_1 on an equal footing.** They interfere, so a gluon has no definite origin. Every emission shares its recoil between hard process and scattering centres, in proportion to N_0 : N_1 in its shell.
- **Emissions that recoil has made impossible are dropped, not sampled again.** The expected numbers cover the phase space that was open when the shell was filled, so this gives the Poisson number of the
  part that is still open. With the soft spectra, what is left inside also has the right density (to 2 - 4%).
- Accepted: the jets of a dijet do not balance exactly. State it with dijet results.

**Elastic scattering** (HANDOFF section 3)
- Static Gyulassy-Wang centres, as in the radiation. No recoil (Braaten-Thoma) energy loss: it would contradict them.
- **One cutoff of the momentum transfer** for the radiation integral and the elastic scattering, Q^2 = Q_FACTOR (p.u) mu, from one function. It limits the invariant transfer -t; the radiation keeps q_perp < Q.
- `flow_sampled` (the standard) samples the kernel of first order in q/E, like the flow corrections of the radiation. It is not valid below p.u ~ 3 mu, so thermalization is on by default with it.
- `flow_sampled_exact` is the alternative to all orders in q/E, beyond the accuracy of the radiation.
- **Control without flow across the parton,** `jet.FLOW: "isotropic"`, for radiation and elastic scattering together (`subeikonal_terms_and_frames.md` section 5).
- **Control without transverse flow,** `jet.FLOW: "none"` (user, 2026-12-30): also not in the scattering rate and for thermalized partons. The longitudinal expansion stays. Needs its own `ALPHA_MAX` (same section).

**Soft partons**
- There is no fixed minimum energy. Radiation ends at p.u = 2 sqrt(2) mu, the limit in `radiation.kinematic_domain`.
- `jet.thermalization` takes partons below p.u = 3 mu out of the shower. They follow their fluid cell to the end of the medium and get
  a thermal momentum in its frame there. Their energy is lost. `CONTROLS` also writes every event with other directions for these partons (`thermal_direction.md`).
- **Uncertainty:** static centres never thermalize a parton, so without thermalization too many soft partons are left; thermalizing at once removes too many. Observables that differ much between the two
  are not predictions of this model.

**Seam with Pythia** (hybrid mode, `tauf_vacuum_shower.md` section 2)
- An emission belongs to Pythia if it forms at proper time below tau_0. Veto and fill share one implementation (`formation.py`). Any difference double-counts or leaves a hole.
- One c_1 for veto, fill and all positions.
- Decided, not implemented (user, 2026-12-28): the soft formation time at the seam too, and Pythia's kept emissions placed like those of the shells.
- Partons from Pythia get the scale where their shower *started*, not `event[i].scale()`, which would lose vetoed emissions.

## 4. What the diagnostics show

- **Brick:** with a fixed emitter, N_0 + N_1 is reproduced to 3 - 5%, the error of the shell grid. With recoil there is less radiation, because the energy is limited (`brick_suite.md`).
- **pp data, shells only:** the rate of jets and their shape depend strongly on `N0_KT_MIN`, and no value describes the fragmentation function. This is what the minimal cascade predicts, not a
  fault to repair (`pp_comparison.md`).
- **Plain Pythia, parton level, hybrid mode:** about 1.2 times Pythia's multiplicity and mean mass, probably from wide-angle radiation of the partons of the hard process, made with c_1 = 1 and the
  virtuality ceiling that no longer exists. Moving tau_0 from 0.1 to 0.6 fm changes the two by a few percent and the jet rate by about 11% (`tauf_vacuum_shower.md` section 6, `recoil_schemes.md` section 8).
- **R_AA:** `running_coupling.md` section 7.

## 5. Which older results can be used

| Results from before | Problem |
|---|---|
| 2026-12-16 | wrong normalization of N_1: not usable |
| 2026-12-17 | recoil of N_1 without energy conservation: partons lose too little energy. Too much drift in `flow_sampled` below 10 GeV |
| 2026-12-23 | recoil of N_0 without energy conservation: jets have too much energy, in the medium and in pp. Fixed coupling g |
| 2026-12-24 | virtuality ceiling of daughters, full splitting functions in N_0, other positions of the gluons and another treatment of turning partons |
| 2026-12-28 | hard scatterings with heavy quarks are included |
