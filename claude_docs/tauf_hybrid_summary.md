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
- **Conservation.** Three-momentum, flavour and colour in every branching. Known violations (energy) are stated.
- **Frame independence.** Rates and the seam do not depend on rapidity in a boost-invariant medium.
- **Validity.** Is each ingredient used only where its approximations hold (strong ordering of virtualities, small
  angles), and is what happens outside explicit?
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
| Elastic scattering: sampled kicks, exact moments, leading log | `plasma_interaction.py` | `tests/test_elastic_sampler.py` |
| Veto of Pythia emissions that form after tau_0 | `pythia.ApeUserHooks`, `formation.py` | `tests/test_fsr_veto.py` |
| Vacuum radiation in the same shells, g -> q qbar, inherited limits | `ShellAccumulator`, `vacuum_shower.py` | `tests/test_vacuum_shells.py` |
| pp reference through the same shells without medium | `parton_evolution.evolve_event_in_vacuum` | - |

The vacuum part is off by default and needs both `jet.pythia.FSR_TAUF_VETO` and `jet.tauf.VACUUM`. It has been tested in pp
at parton level. In a medium it has only run in two single trial events (2026-12-15), made before the frame fix, and in the small
test of section 5.

## 3. Design decisions

**Medium radiation**
- A shell releases every 2 pi tau_f of path: at leading log those windows are positive, windows of pi alternate in sign.
- The release only decides that there is an emission. The gluon appears c_1 tau_f after its window opened, on the parent's
  recorded path, with the c_1 of the seam. It can appear before a scattering that contributed to it: GLV contains both orders
  and their interference, but the interference averages out beyond one window. That is why later windows do not count from birth.
- Until the release, the parent is scattered and radiates without the recoil: an error of order x. Momentum is conserved.
- Emission does not reset the parent's clock. This is a model choice beyond N=1.
- Shells are fixed in omega = x E and in the parton's birth frame, so recoil does not move them.
- The scattering rate is that of the radiated gluon on quarks and gluons, the same 1 / lambda_g as in the elastic model.
- The sub-eikonal sin(omega_k z) terms (T3 + T4, 21% of N_1 at u = 0) are part of the paper's result and are kept.
- The cuts on k_perp, x and q use the invariant energy p.u and live in `radiation.py`. Every energy in the formula itself is E',
  the one in the frame with u_z = 0 (`subeikonal_terms_and_frames.md`).

- The spectrum is integrated directly, without a network (2026-12-17). In T1 the angle between k and k - q can be integrated in
  closed form, which leaves one smooth 1D integral. This is faster than the network was, more accurate, and has no training domain
  (HANDOFF section 2).

**Elastic scattering**
- Static Gyulassy-Wang centres, as in the radiation. No recoil (Braaten-Thoma) energy loss: it would contradict them.
- Every scattering is exact (2026-12-17): the momentum is rotated in the fluid's rest frame, so p.u is conserved and the flow drift
  follows from the boost. The expansion in q/E used before heated partons below a few mu (HANDOFF section 3).
- Limit |q|^2 < 3 (p.u) mu in the rest frame, so that elastic and radiative processes see the same medium, and < 4 (p.u)^2.

**Soft partons**
- There is no minimum energy (2026-12-17). Partons radiate down to p.u = 2 sqrt(2) mu, the limit in `radiation.kinematic_domain`, and
  below they only scatter. With static centres this keeps p.u, makes the direction isotropic in the fluid's frame, and lets the flow
  drag the parton and the expansion cool it. There is no approach to the temperature: that needs recoiling centres.
- Until then, partons with a lab energy below `EMIN` = 3 GeV got a thermal momentum. This removed their energy from the event, stopped
  radiation far above its threshold (3 GeV is 2 sqrt(2) mu at T = 0.46 GeV), and depended on rapidity.
- **Validity:** below about 3 mu, neither the eikonal approximation nor static centres hold. Real partons lose energy to recoil there
  (with the Braaten-Thoma estimate, E / (dE/dx) ~ 2.6 fm at 2 GeV and T = 0.3 GeV), so the model keeps too many of them.
- **Uncertainty:** `jet.thermalization.ENABLED` (off by default) thermalizes partons below p.u = 3 mu at once, which removes too
  many. Observables that differ much between the two are not predictions of this model. Such a parton follows its fluid cell to the
  end of the medium and gets a thermal momentum in the cell's frame there. `RAD_GENS` uses the same function. Its energy is lost.
- In the stored 30-50% event (gluon cascades with N_0), partons below 3 GeV carry 17% of a 50 GeV gluon's energy at the end, 10% with
  the switch, and 4% with the old `EMIN`. The energy within 0.4 of its axis is the same within the statistics (0.73 - 0.75).

**Seam with Pythia**
- An emission belongs to Pythia if it forms at proper time below tau_0. Proper time is the medium's clock and makes the cut
  boost invariant.
- Veto and fill share one implementation (`formation.py`). Any difference double-counts or leaves a hole.
- c_1 = 1: Pythia keeps the early, hard splittings.

**Vacuum radiation**
- Full leading-order kernels and running coupling, continuous with Pythia at the seam. N_1 keeps its fixed medium coupling,
  and the mismatch is accepted.
- N_0 + N_1 are released together when the first window closes, so that medium suppression removes real vacuum emissions
  instead of being clipped. There is no separate release phase for N_0 any more: it only served to place gluons earlier.
- A g -> q qbar ends the gluon when it happens. Whatever the gluon emitted later is dropped, and the quarks take over.
- Every daughter inherits a virtuality ceiling, because independent emissions are valid only for strongly ordered
  virtualities. kappa in {1/2, 1, 2} is its uncertainty band, not a tuning parameter.
- Partons from Pythia get the scale where their shower *started*, not `event[i].scale()`, which would lose vetoed emissions.
- N_1 is never limited: its virtuality comes from the medium after the daughter exists.
- Emissions that recoil has made impossible are dropped, not sampled again.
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
This is supported by a test, not proven, and accepted as a model difference. Moving tau_0 from 0.1 to 0.6 fm changes the
results by only a few percent, which is direct evidence that the seam is consistent.

## 5. Open

- **Medium:** runs with the vacuum shells and current code, checking the log, the `rad_*` diagnostics and energy loss. A first
  test (12 dijets in the stored 30-50% event) ran cleanly. A large production (p_T-hat 1-360 GeV) is running since 2026-12-17.
- **Angular ordering of N_0** (off by default): to be decided on physics, see `tauf_vacuum_shower.md` section 7.
- **Release time of Pythia's kept emissions** (tau_f after birth) is provisional.
- **Overlap of N_1 with elastic scattering (pinned indefinitely, 2026-12-16):** the first elastic kick of a vacuum gluon is also part of
  N_1. A first-order double count of about 19% of N_1 in a 4 fm brick (8% when gluons appeared at pi tau_f). It changes the
  k_perp shape, not the number of gluons. No correction for now: consistency of the shower picture comes before any change
  to the elastic scatterings. Keep an eye on the size (`tests/validate_elastic_overlap_brick.py`). See
  `HANDOFF_tauf_hybrid.md` section 3.
- **Medium results from before 2026-12-16** used a wrong normalization of N_1 and have to be redone (HANDOFF section 2).
- **The (k.u)^2 part of term 4** is not Lorentz invariant and makes N_1 vary with rapidity by up to 15%. To be checked in the
  derivation.
- **pp comparison** (section 4) was made before the change of N_0's edges, which reduces N_0 of forward partons.
- **Energy in soft emissions:** branchings conserve three-momentum, not energy. In a 4 fm brick at T = 0.3 GeV (no flow, no N_0) the
  summed energy of a gluon and its emissions grows by 12 / 20 / 22 / 14% at 3 / 5 / 10 / 30 GeV. It was 8 / 18 / 12% at 5 / 10 / 30 GeV
  with `EMIN`. `FRAME` "current" lowers it by a few points: a soft parent has turned away from its birth axis by the time it emits.
- **Soft heavy quarks** are evolved with massless kinematics, also near and below their mass, where `EMIN` used to stop them.
- **Heavy quarks:** soft gluons off them always stay with Pythia. Q^2 - m^2 in the seam would fix it.
