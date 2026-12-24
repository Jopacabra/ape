# Vacuum radiation in the formation-time shells

How APE splits the vacuum shower between Pythia and its own radiation shells, every design decision behind it, and why.
Background on the shells themselves and on the elastic model is in `HANDOFF_tauf_hybrid.md`. Overview and criteria for
success: `tauf_hybrid_summary.md`.

**Status:** implemented and tested in pp at parton level. Off by default. Not yet used in a full event generation.

## 1. The idea

Radiation that forms before the medium exists (proper time below tau_0) is made by Pythia. Radiation that forms later is
made by APE's shells, where the vacuum spectrum N_0 and the medium-induced spectrum N_1 share the same shells. They
interfere: where the medium suppresses radiation (N_1 < 0), it removes real vacuum emissions instead of being clipped.

The aim is the most principled shower that can be built from simple ingredients: single-emitter GLV spectra, ordered in
formation time. It is judged by physics consistency and is **not** meant to reproduce Pythia. Differences from Pythia are
acceptable where they follow from the model, but their origin should be known (section 6).

### Using it

In `user_config.yml`, both switches are needed (`config.py` raises an error for `VACUUM` without the veto):

```yaml
jet:
    pythia:
        FSR_TAUF_VETO: True
    RAD_MODEL: "tauf_aniso_nn"
    tauf:
        VACUUM: True
```

| Setting | Default | Meaning |
|---|---|---|
| `jet.tauf.C1` | 0.6 | c_1: where gluons appear (`emission_position.md`), and with Pythia's shower also the seam, for the veto and the fill. Replaces `jet.pythia.FSR_TAUF_C1` (1 until 2026-12-25) |
| `jet.tauf.N0_KT_MIN` | 0.5 GeV | infrared cutoff of N_0, and of N_1 next to it where mu is lower. Equal to Pythia's `TimeShower:pTmin`. With `ALPHA_S` "two_loop" 0.65 GeV, also the lowest allowed |
| `jet.tauf.N0_ANGULAR_ORDERING` | off | soft-gluon coherence for N_0 |
| `jet.tauf.N0_GTOQQ` | on | g -> q qbar in N_0 |
| `jet.tauf.N0_SOFT` | on in `config.yml` and the coupling fit, off if the entry is missing | soft limit of the splitting functions, as in N_1, and no g -> q qbar. Needs `SHOWER: False` |

### Hard process only (2026-12-21)

With `jet.pythia.SHOWER: False` (and the two switches above), Pythia gives only the partons of the hard process, and the shells make the
whole shower.

- **The seam is at proper time 0** instead of tau_0 (`parton_evolution.seam_tau0`), and the hard scale is the upper limit of k_perp (`kt_max`).
- **The shells start at birth,** not with the medium. Shells whose first window closes before tau_0 release pure vacuum radiation there. The
  others collect N_1 from tau_0 on and release N_0 + N_1. Starting them at tau_0, as with Pythia's shower, would place early gluons too late.
- **For a comparison with Pythia's shower** use `jet.pythia.ISR: False` and `MPI: False` there: without `SHOWER` neither exists. The hard process of
  a seed is then the same in both (200 of 200 events).
- **Recoil:** the hardest branchings are now in the shells, so the recoil scheme matters most here (`recoil_schemes.md`). Until 2026-12-23, N_0 conserved
  momentum, not energy, and dijets of pT-hat 100 - 150 GeV gained 7.7 +- 0.4% energy in vacuum (200 events). Now the energy is conserved, and the jets of
  a dijet do not balance exactly.
- With `STRING`, `proximity_color` adds artificial beam remnants (status 1, |p_z| = 50 GeV). They do not radiate.

### Where the code is

- `formation.py`: formation point, proper time, and the seam as an upper limit on k_perp. Used by both sides.
- `pythia.py`: `ApeUserHooks` (the veto, birth points, `shower_start`), `ape_partons` (hands the limits to each `Particle`).
- `vacuum_shower.py`: running coupling and splitting kernels.
- `plasma_interaction.ShellAccumulator`: `_fill_vacuum`, `vacuum_kt2_max` (all limits in one place), `_release_vacuum`.
- `parton_evolution.py`: `evolve_particle` (medium), `evolve_in_vacuum`, `evolve_event_in_vacuum` (pp reference).
- `hard_particles.EventRecord`: `spawn_emissions`, `spawn_splitting`.

## 2. The seam between Pythia and the shells

**An emission a -> b c forms at** x_birth^mu + 2 c_1 hbar c p_a^mu / Q^2, with p_a = p_b + p_c and Q^2 = p_a^2 from the
daughters' lab four-momenta. It belongs to Pythia if that point has proper time below tau_0, and to the shells otherwise.

- *Why actual four-momenta:* Pythia's evolution variables live in the dipole frame, and the recoiler absorbs momentum.
- *Why proper time:* it is the medium's clock, and the cut is then boost invariant.
- *Why one shared implementation:* any difference between the two sides double-counts or leaves a hole. In the shells the
  criterion is solved for k_perp with the shells' own recoil, including Pythia's quark masses. Since 2026-12-23 this neglects a small tilt of the pair: the proper
  time at the edge is right to 0.1% (median), and to a few percent at worst for soft partons (`recoil_schemes.md` section 8).

**Pythia's veto** covers every flavour, g -> q qbar, photons and showers of MPI partons. Pythia continues below a vetoed
emission, so its Sudakov factor is right for the region it keeps. ISR and MPI production are untouched. Vetoed photon
emissions (about 0.005 per event) are not refilled.

**Clocks.** An emitted parton is born at its formation point. The continuing parton keeps its birth point: the quark in
q -> q g, the more energetic gluon in g -> g g. Both quarks of g -> q qbar are new. This is a modelling choice, made
because emission does not reset the parent's clock in the shells either.

**c_1, separate from the release phase.** It is 0.6 since 2026-12-25, the step that forms the right number of gluons by tau_0 (`emission_position.md`), and was 1 before, also in all pp results
of this document. Raising c_1 hands Pythia's share to the shells: of all FSR
emissions, Pythia keeps 28% at c_1 = 1, 14% at 2.33, 11% at pi and 6% at 2 pi (p_T-hat 60-100 GeV, MPI off). Pythia should
keep the early, hard splittings it describes well. The shells' gluons appear at the same c_1 tau_f as Pythia's, so there is
no jump at the seam. c_1 = pi would be too late for N_0
(`emission_position.md`) and would leave Pythia 11%. For N_1, the centre of the window is the source from which c_1 counts. To estimate the uncertainty, vary c_1 for both together.

## 3. The vacuum spectrum N_0

dN_0 / (dx dk_perp^2) = alpha_s(k_perp^2) / (2 pi) P(x) / k_perp^2

- **Full leading-order kernels** with Pythia's shower, which reduce to the GLV vacuum term 2 C_R / x for soft gluons.
- **`N0_SOFT: True` uses that soft limit itself** (the baseline for shells only since 2026-12-24), so that N_0 and N_1 are the same approximation: N_1 moves gluons of N_0 with the weight 2 C_R / x, which with
  the full kernel is not what N_0 filled in. The prefactors are then identical, alpha_s C_R / (pi^2 x k_perp^2) per dx d^2k.
  - *Range in x:* that of N_1, up to 1/2 off a gluon and up to the kinematic edge off a quark. The quark is where the soft form is least valid: N_0 of a 100 GeV quark
    has 90 GeV instead of 59 GeV (`N0_KT_MIN` = 0.65 GeV, two loops), 41 GeV of it in gluons above E / 2. For a gluon it is 101 instead of 95 GeV.
  - *g -> q qbar is off,* whatever `N0_GTOQQ` says. Its P(x) goes to the constant T_R for x -> 0, a full power of x below 2 C_A / x, so at the order that the soft limit keeps it is
    zero. Medium-induced g -> q qbar exists only in calculations at full x.
  - *Only with `SHOWER: False`* (else an error): Pythia's shower has the full splitting functions.
  - *Check:* the brick arms `n0n1_fixed_soft` and `n0n1_fixed_soft_quark` (`brick_suite.md`). Effect in pp: `pp_comparison.md`.
- **g -> g g ends at x = 1/2, in N_0 and N_1 alike** (N_1 since 2026-12-22). The two gluons are identical, so the full range of x counts every
  branching twice. There are two equivalent ways out: a symmetry factor 1/2, or counting only x < 1/2. They differ only in which of the
  two gluons is called the emitter. The shower goes on tracking the emitter as the same particle, with the same clock, so the emitter has to be the
  harder gluon: we truncate at x = 1/2. With the factor 1/2, half of the branchings would hand the clock to the softer gluon.
  - *The equivalence needs a kernel that is symmetric in x and 1 - x.* The one of N_0 is, and both its halves are folded into x < 1/2. N_1 is not: it is the
    soft-gluon limit, 2 C_A / x in vacuum, which is already the folded kernel to leading order in x. So N_1 is truncated without
    a change of its normalization. A factor 1/2 on it would halve the soft radiation.
  - q -> q g keeps the full range: the quark is distinguishable, and is followed also when it is the softer one.
  - Before, N_1 went on to x = 1, where a gluon has no N_0. Its negative part there had nothing to act on and was clipped: 8% too much
    radiated energy in a 4 fm brick. Now it is 0, as for quarks (`tauf_shower_overview.md`, section 4.5).
- **g -> q qbar** is vacuum-only (no N_1). It refills what the veto removes. It ends the gluon: whatever was left in its
  shells is dropped and recorded in `rad_N_discarded`.
  - `N0_GTOQQ: False` leaves it out (2026-12-22), for comparisons with GLV: it ends the emitter, and no analytic result for the brick has it.
    The veto does not change, so with Pythia's shower its late g -> q qbar are removed and not refilled: a hole, by choice, in the medium and
    the pp reference alike. Early ones stay in Pythia.
- **Running coupling** like Pythia's: one loop, alpha_s(M_Z) = 0.1365, thresholds at m_c and m_b; with `global_constants.ALPHA_S` "two_loop", 0.118 at two loops in both. N_0 is then continuous
  with Pythia at the seam. N_1 keeps its fixed medium coupling; the mismatch is accepted.
- **Kinematic window:** the same one as for N_1, k_perp^2 < min(x, 1 - x)^2 E^2 - k_min^2, with k_min = `N0_KT_MIN`. In the medium the two share a lower limit, see below.
- **Filled once, at birth, into the same shells as N_1.** The k_perp integral, including every limit, is exact. The omega
  integral uses 8 points per shell and is good to about 0.1%.

## 4. Limits on N_0, and what a daughter inherits

**Every parton that the shells emit is a complete GLV emitter from its birth** (user, 2026-12-24): N_0 and N_1 as for a parton from the hard process with the same
momentum. It inherits nothing from the branching that made it. What limits N_0 is the kinematic edge, the seam, for partons from Pythia the scale handed over, and optionally
angular ordering. All are upper limits on k_perp, combined in `vacuum_kt2_max`.

The kinematic edge itself, k_perp < min(x, 1 - x) E, keeps emissions in the forward hemisphere, which depends on the frame. It
is taken where the parton has rapidity 0: k_perp < min(x, 1 - x) p_T and x > sqrt(2) k_min / p_T. With the lab energy, used until
2026-12-16, a 10 GeV p_T gluon radiated 35% more at y = 2.4 than at y = 0. Now N_0 is the same at every rapidity (to 0.5%), if the hard process moves along;
omega and k_perp are defined in its rest frame since 2026-12-23. Cutting at 90 degrees stays a choice. The fluid's rest frame is no option, as the pp reference has no fluid.
The numbers in section 6 are from before this change.

### Known limitation: the daughter's own formation time

GLV assumes an emitter that is created at one sharp point. The hard process is one (about 1 / (2 p_T)). A daughter is created over the formation time tau_1 of its
branching, so for its emissions with tau_2 << tau_1 the assumption is poor. We accept this as the limit of iterating a single-emitter calculation:

- **Consistency decides.** Until 2026-12-24 a virtuality ceiling, tau_2 >= tau_1 / kappa (`N0_KAPPA`), and for a few hours a smooth factor (tau_2 / (tau_1 + tau_2))^2 (0d7c10a) reduced
  the daughter's N_0, but not its N_1. N_1 moves gluons of N_0, so the two did not belong together. An extended creation point changes every term of N_1, the flow
  corrections, and how scatterings of the parent within tau_1 enter. Without all of that, none of it is used.
- **The placement does not depend on it.** Shells release every 2 pi tau_f since the birth, and gluons appear c_1 tau_f after their source (`emission_position.md`). Both follow from the phase of a single emitter
  that is created at a sharp point, up to the choice of c_1.

**What it costs:**

- *Wide-angle radiation depends on the infrared cutoff.* Two collinear gluons should radiate at wide angles like the one they came from. Here each fills its whole phase
  space, so every branching just above the cutoff adds hard wide-angle radiation. `N0_KT_MIN` is therefore a real uncertainty of the model, to be varied and quoted. Vacuum
  cascades of a 100 GeV gluon (700 per number, errors 0.009), fraction of the energy outside 0.4 rad:

  | `N0_KT_MIN` [GeV] | now | ceiling, kappa = 1 | smooth factor |
  |---|---|---|---|
  | 2.5 | 0.190 | 0.166 | 0.162 |
  | 1.5 | 0.230 | 0.196 | 0.171 |
  | 1.0 | 0.268 | 0.194 | 0.175 |
  | 0.65 | 0.322 | 0.210 | 0.201 |

- *Jets lose much more energy out of the cone in pp.* Parton-level jets, R = 0.4, Pythia's shower up to tau_0 = 0.37 fm, `N0_KT_MIN` = 0.65 GeV, two loops, MPI off, 2000 events, relative to plain
  Pythia, for p_T 40-60 / 60-100 / 100-160 GeV:

  | | Jet rate | Multiplicity | Mean mass |
  |---|---|---|---|
  | now | 0.60 / 0.53 / 0.60 (errors 0.03 - 0.05) | 1.06 / 1.21 / 1.39 (0.04 - 0.06) | 1.11 / 1.20 / 1.34 (0.05 - 0.07) |
  | ceiling, kappa = 1 | 0.83 / 0.85 / 0.94 (0.02 - 0.04) | 1.07 / 1.14 / 1.19 (0.04) | 1.12 / 1.11 / 1.18 (0.04 - 0.06) |
  | smooth factor | 0.85 / 0.84 / 0.94 (0.02 - 0.05) | 1.10 / 1.12 / 1.14 (0.03 - 0.04) | 1.18 / 1.13 / 1.16 (0.04 - 0.05) |

**What the consistent treatment would have to contain,** as far as it was worked out (soft gluon). With D = 1 / tau, the amplitude for the parent's branching at t_1 and the daughter's
emission at t_2 is

    int_0^inf dt_1 int_{t_1}^inf dt_2 exp(i D_1 t_1 + i D_2 t_2)  ~  1 / (D_2 (D_1 + D_2)),

and 1 / (D_1 D_2) for a sharp creation. The ratio is g = D_1 / (D_1 + D_2), and N_0 gets g^2. In GLV at first order in opacity, with the same time integral, u = 0, H = k / k^2, C = l / l^2,
l = k - q, and a scattering at z >> tau_1:

    N_1 ~ (C - H)^2  +  [g(l)^2 C^2 - g(k)^2 H^2]  -  2 g(l) C.(C - H) cos(l^2 z / (2 x E)),

which is GLV, 2 C.(C - H) (1 - cos), for g = 1. Radiation caused by the scattering itself (first term) is not reduced: the scattering is a sharp source after the daughter exists.
So a common factor on N_0 and N_1 would be wrong too. *Not derived:* T2 - T4, the flow term A1, and scatterings of the parent within tau_1.

**Emissions of one parton are independent.** For the continuing parton both orders of two emissions exist, and its clock takes care of them:
what forms faster has had its turn.

- *Two soft gluons off one emitter,* with D_i = k_perp,i^2 / (2 omega_i) = 1 / tau_i: the amplitude with 1 before 2 is 1 / (D_2 (D_1 + D_2)), with 2 before 1
  it is 1 / (D_1 (D_1 + D_2)). The first is suppressed for tau_2 << tau_1. But the sum is 1 / (D_1 D_2), two
  independent emissions: the faster one simply comes first. So the order of the emissions follows, and no emission is missing.
- *With a scattering,* a second source adds to the same current. In the soft limit every mode is still filled independently, on average with N_0 + N_1, and it does not
  matter from which of the two a gluon was drawn. The lifetime of an N_1 gluon counts from the scattering and the one of N_0 from the hard
  vertex, so their virtualities cannot be compared anyway.
- This holds for soft gluons, without colour correlations between them. Recoil is treated separately (section 5).

Until 2026-12-22, every release also lowered the parton's own ceiling, Q2_max = min(old, kappa (1 - x) Q2_split). This applied the same rule twice, and the two versions
agreed only roughly, because the shells order emissions by the centre of the shell and the energy at birth. It cut near-ties: 95% of
what it removed had tau_2 > tau_1 / 2, and in a medium half of it came *before* the emission that removed it. With a fixed emitter in vacuum, 8.1 of 9.5
gluons were left. Now all of them are, and a fixed emitter reproduces N_0 + N_1 (`brick_suite.md`).

### Handover from Pythia: the scale where the parton's shower *started*

Partons from Pythia get the constant limit k_perp <= `kt_max`: the pT of the branching that made the parton, or its
production scale if there was none. The continuing parton keeps its old value.

This is **not** `event[i].scale()`, which Pythia lowers at every accepted emission. Emissions vetoed above that point leave
no trace in it. An energetic gluon can have high pT and still form late, so it is often vetoed *before* a softer, earlier
one is accepted at lower pT. With `event[i].scale()`, 11-13% of all vetoed emissions would never be refilled (about 60% of
those above 2 GeV). With the starting scale it is none.

### Angular ordering (optional, off by default)

A soft gluon at a wider angle than a pair's opening sees only the pair's total charge, so it should be radiated once, with
the parent's colour factor. With the switch on, k_perp <= x (1 - x) E theta_max:

- **New daughter:** theta_max is the opening angle of its branching.
- **Continuing parton: keeps its old limit.** The shells are ordered in time, not angle, so a later, softer gluon can
  correctly come out wider than an earlier one. The continuing parton stands in for the parent and has to emit it. If it
  were also limited to the new angle, nobody could, and the radiation would be lost. (An angular-ordered shower can limit
  both, because it generates wide angles first.)
- **Partons from Pythia** use the angle of the branching that made them, or the angle to their colour partner if there was
  none (for a gluon, the wider of its two).
- *Why optional:* this is interference between several gluons, which first-order GLV does not contain.

### One lower limit of k_perp, and screening (2026-12-24)

N_1 moves gluons of N_0, so both have to end at the same k_perp. What it is depends on where the gluon is (user, 2026-12-24):

- **In the medium: max(mu(T), `N0_KT_MIN`)**, for N_0 and N_1. **Outside: `N0_KT_MIN`.**
- *Without vacuum radiation* (`VACUUM: False`) N_1 ends at mu alone, as before. There is no N_0 to agree with, and it is what GLV is compared with.
- *Before,* N_1 went down to mu everywhere. mu exceeds 0.65 GeV only above T ~ 0.28 GeV (ALPHA_MAX = 0.36), so in most of the medium N_1 added and removed gluons where N_0 has none.
  The opposite choice, N_0 down to mu in the cool medium, would let the medium create vacuum radiation that pp does not have.

**What the limit is physically.** The plasma has no propagating gluons below its plasmon frequency, mu / sqrt(3), but that limits omega, not k_perp, and N_0 starts far above it
(omega > sqrt(2) `N0_KT_MIN` = 0.92 GeV). What acts is the thermal mass of the gluon, which suppresses emission at k_perp < mu also for energetic gluons. The sharp limit stands for it.

**Screened N_0 is not lost, it waits** (`screen`). With a mass m in the medium and none outside, the amplitude has a part from the creation and one from the exit,

    1 / (k_perp^2 + m^2)  +  [1 / k_perp^2 - 1 / (k_perp^2 + m^2)] exp(i phi).

Far below m the first vanishes and the second is the full vacuum amplitude, with a phase that starts at the exit. So the gluon is emitted, with its clock restarted. The opposite limit, no
emission, holds if the medium fades slowly compared with tau_f; the screened gluons are the ones with long tau_f. The literature calls the two parts Ter-Mikayelian effect and transition
radiation (from memory, not read yet).

- *Rule:* the clock of a shell stops if mu is above its k_perp before its gluons have formed, c_1 tau_f after it started. It starts again, from zero, when mu(T) has fallen below that k_perp, or when
  the parton leaves the medium. What has formed before is left alone. So screening does not change the number of
  gluons in N_0, but **they miss the medium until the mask lifts** (user, 2026-12-24): a gluon that has not formed is not scattered, loses no energy and has no medium-induced radiation of its own. If the
  medium stays hot until the parton leaves it, as in a brick, they miss all of it, and only radiate in vacuum afterwards.
- *N_1 of the same shell* goes on being released while N_0 waits. When the clock starts again, the shell gets a new window, and both share it. The phase of N_1 still counts from
  the birth: it belongs to l = k - q, not to k.
- *Resolution:* the mask goes shell by shell, at the centre of the part above `N0_KT_MIN`. The limit of N_1 is exact. At T = 0.3 GeV, mu = 0.69 GeV lies in the lowest shell, below its centre, and nothing waits.
- **Known double count** (left as it is, user, 2026-12-24): N_1 at k_perp above the limit still contains gluons that were scattered up from l = k - q below it. They are not taken out of N_0,
  which still holds them, waiting. So a screened gluon can be emitted twice: by N_1 after the scattering, and by N_0 when the mask lifts. The overlap is not new: before the shared limit, N_0
  between `N0_KT_MIN` and mu had it too. Its size is not measured. Two ways out, neither tried:
  - Only l above the limit in N_1. This cuts the C^2 and C.H terms of T1; what it means for the flow term and T2 - T4 is not worked out.
  - The gluon mass in every propagator and phase of GLV. Not in some of them only.
- `rad_n0_screened` records the expected number of vacuum branchings that had to wait.

**Size.** Expected gluons of a 100 GeV gluon in a 4 fm brick, one generation, no recoil, `N0_KT_MIN` = 0.65 GeV, soft N_0 (6.45 gluons):

| T [GeV] | mu [GeV] | N_1 down to mu | now | negative part clipped | N_0 that waits |
|---|---|---|---|---|---|
| 0.45 | 0.94 | 20.19 | 20.19 | 0.000 | 2.66 |
| 0.3 | 0.69 | 15.04 | 15.04 | 0.000 | 0 |
| 0.2 | 0.49 | 11.95 | 10.68 | 0.068 -> 0.000 | 0 |

In the averaged 30-50% hydro event (240 gluons of 100 GeV from the centre, first parton only): N_1 falls from 3.62 to 2.90 gluons and from 15.8 to 14.6 GeV, and 2.66 of the 6.45 gluons of N_0 have to wait.
The energy of the parton at the end does not change within errors (32.2 +- 1.1 and 32.0 +- 1.2 GeV). Clipped negative probability falls from 0.03 to 0.00. No R_AA yet.

*What waiting means for the gluons,* same event, full cascades with elastic scattering, about 110 per case. First generation, k_perp at birth. int T^3 dt along the rest of the path counts the scattering centres:

| k_perp [GeV] | born at (median) [fm] | T at birth [GeV] | path in the medium [fm] | int T^3 dt [fm GeV^3] |
|---|---|---|---|---|
| 0.60 - 0.82, without screening | 1.35 | 0.286 | 3.99 +- 0.18 | 0.036 +- 0.002 |
| with | 2.09 | 0.241 | 3.65 +- 0.12 | 0.025 +- 0.001 |
| 0.82 - 1.2, without | 1.12 | 0.297 | 4.35 +- 0.12 | 0.044 +- 0.002 |
| with | 1.60 | 0.269 | 3.97 +- 0.12 | 0.034 +- 0.002 |
| 1.2 - 2.0, without | 0.90 | 0.257 | 4.50 +- 0.12 | 0.051 +- 0.002 |
| with | 0.93 | 0.242 | 4.37 +- 0.15 | 0.048 +- 0.002 |

- Because this medium cools, most masks lift inside it: about 5% of these gluons are born outside, with and without screening. They miss the hot, early part, and 25 - 30% of the scattering centres.
- The energy of the jet within 0.4 of the axis does not change within errors: 56.0 +- 2.0 GeV without, 56.4 +- 2.1 with. An effect below about 5% of the energy is not excluded, and R_AA may see it.

### N_1 has no upper limit from the parton's origin

The scale of Pythia and angular ordering limit N_0 only. Negative N_1 that is clipped only because they reduced N_0 is counted separately (`rad_neg_source`). For daughters
without angular ordering there is none.

## 5. Release

**The first window closes at 2 pi tau_f, like all others,** and releases N_0 + N_1 together. At leading log, the accumulated
N_1 in a shell follows F(a) = a (1 + cos a) - 2 sin a with a = L / tau_f. It is most negative at a = 2.33 and only rises from
there to 2 pi, so nothing negative is left behind. Until 2026-12-16, N_0 was released at pi tau_f, only so that gluons did not
appear later than necessary. The release no longer sets where they appear, and this phase (`N0_RELEASE_PHASE`) is gone.

**Gluons appear c_1 tau_f after their source** (`emission_position.md`). With a seam, this is the formation time of the seam, computed by `formation.py` from the actual momenta. Everything
from N_0 therefore appears after tau_0 (up to a small offset, section 8), and before the medium ends if it forms before. See `HANDOFF_tauf_hybrid.md` section 2
for later windows and for the history between emission and release.

*In practice the choice hardly matters for clipping.* (The numbers here are from before the N_1 normalization fix of
2026-12-16. With it, N_1 removes about 1% of N_0 in the same brick, so the conclusion stands.) The kernel in use has
almost no negative part: 0.3% of N_1 for a 100 GeV gluon in a 4 fm brick at T = 0.3 GeV (exact kernel), because its T3
and T4 terms cancel most of the negative region of T1. Adding N_0 reduces what is left from 0.014 to at most 0.003
gluons, for every phase from 1 to 2 pi.

*Measured again on 2026-12-21* with the present N_1 (`brick_suite.md`): in this brick the negative part is 2.9% of the N_1 gluons, not 0.3%, and
14% of their energy. With N_0 it was nearly all above E / 2, where a gluon has no N_0, and is gone since N_1 ends there too. The
comparison of the phases was not repeated.

- **Emissions released together are applied one by one, in order of emission time,** each with the recoil left by
  the last. An emission has to be affordable when it happens, and still now, after what was released before.
- **g -> q qbar is released after it happened.** The gluon's later emissions are dropped (`rad_n_after_split`), and the quarks
  start with the momentum the gluon had at the splitting. Otherwise the gluon and its quarks would both radiate.
- **Recoil** (2026-12-23, `recoil_schemes.md`). Every emission conserves the energy in the rest frame of what takes up the momentum: the hard process and the scattering
  centres together, in proportion to N_0 : N_1 in the shell. In vacuum it is the hard process alone. It does not matter from which spectrum the emission was
  drawn. Before, a vacuum emission left its parent p - k.
- **What recoil closes is removed,** for N_0 and, since 2026-12-23, N_1. The number of emissions is set by the region allowed at birth (N_1: in every step). If recoil
  has closed the part where an emission falls, the emission is dropped. *This differs from the first
  specification,* which sampled again inside the remaining window. That keeps the number fixed while the region shrinks,
  and gave 5-10% too many partons compared with an unbinned reference.
- **N_0 is emitted around the parent's direction at the emission,** whatever `FRAME` is. Its k_perp sets the virtuality of
  the branching, and an axis from before the last recoil would spoil that. With "birth", N_0 is summed with N_1 around the direction in
  which it formed (`turning_emitter.md`).
- **At medium exit** everything is released in order of emission time, and placed by the same rule, inside or outside the
  medium. Partons born outside the medium, or beyond `RAP_MAX_EVOLVE`, still shower in vacuum.
- **`RAD_GENS`** (2026-12-20) limits the generations that radiate at all, N_0 and N_1 alike: the partons handed over by Pythia
  are generation 0, an emission is one more than its emitter. In g -> q qbar the sampled quark is the emission and the other
  continues the gluon's generation, as the emitter does in g -> g g. Later generations still scatter (`COL_MODEL`). `null`, the
  default, sets no limit; the vacuum shower then ends at its own cutoff. Before, it thermalized medium-induced radiation of later
  rounds, and without `VACUUM` dropped or thermalized it (`SPAWN_THERMAL`, removed).

**pp reference.** With `VACUUM` on, `evolve_jet.py` sends a copy of the same handed-over partons through the same shells,
without N_1 and without elastic scattering. Errors of the shower model then largely cancel in medium / vacuum ratios.
Comparing with plain Pythia instead would put them all into R_AA. Note that the fragmentation-function path (`fragz0`)
still uses each parton's initial momentum, not this reference.

## 6. Validation

Switch off: `evolve_particle` and `scattering` give bit-identical results to the code before this change.

### Diagnostic: comparison with plain Pythia

This is not a pass/fail test. It helps to find holes, double counting and bugs, and shows the effect of model choices.

`tests/validate_fsr_veto_pp.py`, parton-level jets, anti-kT R = 0.4, ratio to unvetoed Pythia for jet p_T 40-60 / 60-100 /
100-160 GeV. MPI off, 6000 events per arm, statistical errors 0.015-0.035:

| Arm | Multiplicity | Mean mass |
|---|---|---|
| veto only, not refilled (MPI on) | 0.35 / 0.32 / 0.29 | 0.46 / 0.54 / 0.61 |
| **shells, default** | 1.18 / 1.19 / 1.26 | 1.19 / 1.15 / 1.16 |
| shells + angular ordering | 1.04 / 1.02 / 1.04 | 1.18 / 1.14 / 1.16 |
| kappa = 1/2 | 0.83 / 0.79 / 0.79 | 1.01 / 0.95 / 0.98 |
| kappa = 2 | 1.31 / 1.43 / 1.54 | 1.20 / 1.21 / 1.26 |
| tau_0 = 0.1 fm | 1.15 / 1.19 / 1.26 | 1.15 / 1.16 / 1.17 |
| tau_0 = 0.3 fm | 1.17 / 1.19 / 1.29 | 1.20 / 1.17 / 1.20 |
| tau_0 = 0.6 fm | 1.16 / 1.19 / 1.30 | 1.16 / 1.17 / 1.18 |

- **The seam works:** moving it from 0.1 to 0.6 fm changes the results by a few percent, about the statistical error.
- *With the recoil of 2026-12-23* the multiplicity is 1.21 / 1.22 / 1.32 and the mean mass 1.22 / 1.17 / 1.19 times Pythia's (5000 events, tau_0 = 0.37 fm, MPI off,
  errors 0.02 - 0.03; old recoil, same events: 1.25 / 1.25 / 1.30 and 1.25 / 1.22 / 1.19). The jet rate depends more on tau_0 than before, because the
  recoils on the two sides of the seam differ (`recoil_schemes.md` section 8).
- MPI on (4000 events) gives the same picture: multiplicity 1.17 / 1.18 / 1.24, or 0.98 / 1.03 / 1.02 with angular ordering.
- The kappa band is wide. These rows, and all numbers of this section, are from the virtuality ceiling. Section 4 has the first ones without it.
- *These numbers are from when a parton's own emissions still lowered its ceiling.* Without that (2026-12-22; 4000 events, tau_0 = 0.37 fm, MPI off, same hard
  processes) the shells release 4% more gluons, the multiplicity goes from 1.18 / 1.18 / 1.24 to 1.20 / 1.22 / 1.29, and the mean mass from 1.22 / 1.15 / 1.17 to
  1.25 / 1.21 / 1.19 times Pythia's (errors 0.03, partly shared). kappa now acts on daughters only; its band was not repeated.
- Below k_t of about 0.5 GeV the Lund plane is underfilled. Pythia cuts on its own evolution pT, and 21-25% of its vetoed
  emissions have a lab k_perp below 0.5 GeV. This is part of the seam's ambiguity.

**After the change of the emission point** (2026-12-16, 1400 events per arm, errors 0.03-0.06): shells give multiplicity
1.15 / 1.12 / 1.23 and mean mass 1.20 / 1.13 / 1.17, compatible with the table. tau_0 = 0.1 and 0.6 fm agree within errors.

**In the medium the change matters.** 12 dijets (p_T-hat 60-100 GeV) in the stored 30-50% event, old and new code with the same seeds:
N_0 gluons born inside the medium 59% -> 90%, N_1 gluons 70% -> 100%; 9 +- 2 more partons thermalize per event, and 10 +- 3 fewer
partons are left. The change of the leading jet's p_T ratio, -0.05 +- 0.06, is not resolved.

### Where the remaining excess comes from

Pythia's *vetoed proposals* sample its own intensity in exactly the region that N_0 fills, so the two can be compared parton
by parton, without a cascade (gluon emissions per event, p_T-hat 60-100 GeV, MPI off):

| Partons | N_0 | N_0, own half of the dipole | Pythia |
|---|---|---|---|
| from the hard process or ISR | 14.2 | 9.3 | 9.7 |
| from Pythia branchings | 12.3 | 9.9 | 13.9 |

The likely source is wide-angle radiation from hard-process partons. A single GLV emitter radiates over its full forward
hemisphere. Pythia shares the phase space of each colour dipole between its two ends, and an energetic parton with a softer
partner gets the smaller cone. In a test, limiting only the hard-process partons to their own half of the dipole, without
angular ordering, gave multiplicity 1.05 / 1.01 / 1.05 and mass 1.09 / 0.98 / 1.01 (3000 events, errors 0.02-0.03).

This supports the explanation but does not prove it. The test singled out hard-process partons, for which the theory gives
no reason, and the same limit on the other partons would put N_0 well below Pythia (9.9 against 13.9). It also used each
parton's colour partner at handover, not the one it had when its shower began.

Pythia's matrix-element corrections lower its gluon emission off quarks by about a quarter, but switching them off barely
changes the mass excess. Damping of beam recoil is not the cause either.

### Tests

`tests/test_vacuum_shells.py` (38 tests): kernels and coupling; the seam against the hook's functions; filled N_0 against
independent quadrature, with and without angular ordering; daughters as full emitters; limits after every release; the shared lower limit and screening; suppression by negative N_1;
stepping through a brick against a single flush; the shared recoil of N_0 and N_1; energy, flavour and colour conservation; limits handed over by Pythia; the generation limit `RAD_GENS`.

## 7. Open decisions

1. **Default for angular ordering,** to be decided on physics. That it brings the multiplicity close to Pythia's is not an
   argument by itself. For: soft-gluon coherence is a QCD result, and without it a soft wide-angle gluon is radiated by both
   daughters instead of once by their parent. Against: it is interference between several gluons, which first-order GLV does
   not contain, the medium partly destroys it, and wide-angle radiation after g -> q qbar is lost (section 8).
2. **Release time of Pythia's kept emissions** (c_1 tau_f after birth) is provisional.
3. **`N0_KT_MIN`:** what it means, now that wide-angle radiation depends on it (section 4), and the range over which to vary it.
4. **Soft formation time at the seam** (raised by the user 2026-12-25; to be studied with Pythia's shower, after the changes to the primary mode, shells only. Not implemented, not decided).
   Should veto, fill and positions use tau_soft = 2 x E / k_perp^2, like the windows and N_1, instead of tau_full = 2 E / Q^2 = 2 x (1 - x) E / k_perp^2? No effect on shells only, which has no seam.
   - *Allowed:* yes. The seam only divides the emissions in two sets, and Pythia's Sudakov factor is right for any region that it keeps, as long as veto and fill use the same rule. Pythia itself has no
     formation time: it orders in transverse momentum, and tau_full is ours, from the momenta after the branching.
   - *For:* one formation time for seam, positions, windows and LPM phase.
   - *Against:* tau_soft = tau_full / (1 - x), and where they differ, tau_full is the more accurate one. Hard splittings count as later than they are, so more of them move to the shells: refilled, but timed less
     accurately. Soft gluons: no difference. g -> g g: at most a factor 2. Gluon off a quark: no bound for x -> 1, a small part of phase space.
   - *Not solved by it:* the full splitting functions of N_0 next to the soft N_1.
   - *Recommended assumptions, if it is done* (Claude, not tested):
     - x is the energy fraction of the gluon in q -> q g, and of the softer gluon in g -> g g, as in the shells. In g -> q qbar, that of the softer quark: a convention, since this channel has no soft limit.
     - x is taken in the rest frame of the hard scattering (`source_frame`), as omega and k_perp of the shells. tau_full needs only four-momenta and is invariant under boosts along the beam, an energy
       fraction is not quite.
     - The rule stays in `formation.py`, for both sides: the formation point becomes x_birth^mu + 2 c_1 hbar c p_a^mu / ((1 - x) Q^2), with Q^2 from the actual four-momenta as now, masses included.
     - c_1 = 0.6 as everywhere. It follows from the spectrum in k_perp and does not depend on this choice.
   - *Work:* the fill has to be solved again. Its critical Q^2 depends only on the parent now (`_critical_deficit`), and would depend on x too. Then the tests of the seam (`TestSeam`: veto against fill, also with
     boosts), and that no N_0 forms before tau_0.
   - *How to judge it:* the pp comparison that c_1 = 0.6 at the seam needs anyway: tau_full and tau_soft, each at several tau_0. The better choice is the one whose results depend less on tau_0, not the one closer to
     Pythia. For scale, with c_1 = 1 and tau_full, tau_0 from 0.1 to 0.6 fm changed multiplicity and mass of jets by a few percent and the jet rate by about 11%.

**Decided: no dipole limit.** The soft radiation pattern of a colour dipole is a prediction of QCD, but cutting it sharply
into two halves, and choosing the partner, are modelling choices. It also goes beyond a single GLV emitter. The remaining
excess over Pythia is accepted as a difference between the models.

## 8. Known limitations

- The recoils treat quarks as massless. The seam uses Pythia's masses, to match the veto. Soft gluons off
  heavy quarks therefore always look early and stay with Pythia (for b quarks below about 20 GeV, all of them).
- Vacuum branchings conserve the energy in the rest frame of the hard process, but not the momentum: that would need a global correction of both jets, which is not
  local, or a recoiling partner, as in a dipole shower. The two jets of a dijet therefore do not balance exactly (`recoil_schemes.md` section 5). Until 2026-12-23
  they conserved the momentum, and a cascade of a 10 / 50 / 200 GeV gluon (tau_0 = 0.37 fm) gained 5.1 / 2.0 / 0.7% energy.
- Wide-angle radiation after g -> q qbar is lost with angular ordering on, because no parton stands in for the gluon.
- The seam moves the formation point at the pair's velocity p / E, the shells place the gluon at the same time on the parent's
  light-like path. It is ahead by 2 c_1 hbar c / (E + p), at most hbar c / E. About 1% of the shells' gluons therefore appear just
  before tau_0 (down to 0.32 fm for 0.37 fm). Which side makes an emission is not affected.
- The comparison with Pythia has not been made at hadron level. Parton level is more sensitive: hadronization hides most of
  a missing soft shower.
- An existing bug was fixed on the way: `EventRecord.spawn_radiation` reused colour tags already present in the event. This
  changes string hadronization of medium events slightly, also with `VACUUM` off.
