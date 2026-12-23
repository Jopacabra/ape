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
| `jet.pythia.FSR_TAUF_C1` | 1 | c_1 of the seam, used by the veto and the fill, and for where the shells' gluons appear |
| `jet.tauf.N0_KT_MIN` | 0.5 GeV | infrared cutoff, equal to Pythia's `TimeShower:pTmin`. With `ALPHA_S` "two_loop" 0.65 GeV, also the lowest allowed |
| `jet.tauf.N0_ANGULAR_ORDERING` | off | soft-gluon coherence for N_0 |
| `jet.tauf.N0_GTOQQ` | on | g -> q qbar in N_0 |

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

**c_1 = 1, separate from the release phase.** Raising c_1 hands Pythia's share to the shells: of all FSR
emissions, Pythia keeps 28% at c_1 = 1, 14% at 2.33, 11% at pi and 6% at 2 pi (p_T-hat 60-100 GeV, MPI off). Pythia should
keep the early, hard splittings it describes well. The shells' gluons appear at the same c_1 tau_f as Pythia's, so there is
no jump at the seam. c_1 = pi, the centre of the release window, would be a fair position for N_1, but it is too late for N_0
(1 - cos(z / tau_f) reaches 1 at pi/2) and would leave Pythia 11%. To estimate the uncertainty, vary c_1 for both together.

## 3. The vacuum spectrum N_0

dN_0 / (dx dk_perp^2) = alpha_s(k_perp^2) / (2 pi) P(x) / k_perp^2

- **Full leading-order kernels**, which reduce to the GLV vacuum term 2 C_R / x for soft gluons. With the soft form
  everywhere, hard emissions are far too frequent (multiplicity 1.5-1.8 times Pythia's in the prototype).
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
- **Kinematic window:** the same one as for N_1, with the infrared cutoff in place of the Debye mass:
  k_perp^2 < min(x, 1 - x)^2 E^2 - k_min^2.
- **Filled once, at birth, into the same shells as N_1.** The k_perp integral, including every limit, is exact. The omega
  integral uses 8 points per shell and is good to about 0.1%.

## 4. What a parton inherits from the parent branching

Every parton is made by a process that takes time itself. Its vacuum radiation that would form faster than that is reduced (`birth_factor`). For partons
from the hard process this never matters: that process takes about 1 / (2 p_T), and the kinematic edge below already excludes anything as fast. Partons
from Pythia get an upper limit on k_perp instead, and angular ordering is a further, optional one. The limits are combined with the kinematic
edge and the seam in `vacuum_kt2_max`.

The kinematic edge itself, k_perp < min(x, 1 - x) E, keeps emissions in the forward hemisphere, which depends on the frame. It
is taken where the parton has rapidity 0: k_perp < min(x, 1 - x) p_T and x > sqrt(2) k_min / p_T. With the lab energy, used until
2026-12-16, a 10 GeV p_T gluon radiated 35% more at y = 2.4 than at y = 0. Now N_0 is the same at every rapidity (to 0.5%), if the hard process moves along;
omega and k_perp are defined in its rest frame since 2026-12-23. Cutting at 90 degrees stays a choice. The fluid's rest frame is no option, as the pp reference has no fluid.
The numbers in section 6 are from before this change.

### Birth factor (always on, since 2026-12-24)

N_0 of a new daughter is multiplied by (tau_2 / (tau_1 + tau_2))^2, with tau_1 the formation time of the branching that made it and tau_2 the one of its own
emission. There is no parameter. With D = 1 / tau, the amplitude for the parent's branching at t_1 and the daughter's emission at t_2 is

    int_0^inf dt_1 int_{t_1}^inf dt_2 exp(i D_1 t_1 + i D_2 t_2)  ~  1 / (D_2 (D_1 + D_2)),

while an emitter made at one sharp time radiates as 1 / (D_1 D_2). The ratio of the two, squared, is the factor.

- *In the code* it is 1 / (1 + Q_2^2 / q2_source)^2, with Q_2^2 = k_perp^2 / (x (1 - x)) and `q2_source` = z Q_split^2: z is the daughter's energy fraction, Q_split^2 the
  invariant mass squared of the released pair (massless daughters). Virtualities are stored, not times, because they are frame-independent.
- **The continuing parton keeps the value it was born with.** `q2_source` is set once. For a parton from the hard process it is infinite, and the factor 1.
- Daughters from N_0 and N_1 get theirs in the same way.
- *Recoil:* the factor uses the energy at birth, like the splitting function. If recoil has changed the energy since, neither is evaluated again.

**What speaks for it, apart from the amplitude:**

- *The formation time of the seam.* The daughter is placed at tau_1, from the mass of the pair. If it then emits with tau_2 << tau_1, the same formula with the
  final momenta gives about 1 / (1 / tau_1 + 1 / tau_2) for the first branching: it formed much earlier than where the daughter was placed.
- *Infrared cutoff.* Two collinear gluons should radiate at wide angles like the one they came from. If each fills its whole phase space, every branching just above
  the cutoff adds hard wide-angle radiation. Vacuum cascades of a 100 GeV gluon (700 per number, errors 0.009), fraction of the energy outside 0.4 rad:

  | `N0_KT_MIN` [GeV] | no reduction | ceiling, kappa = 1 | birth factor |
  |---|---|---|---|
  | 2.5 | 0.190 | 0.166 | 0.162 |
  | 1.5 | 0.230 | 0.196 | 0.171 |
  | 1.0 | 0.268 | 0.194 | 0.175 |
  | 0.65 | 0.322 | 0.210 | 0.201 |

**To revisit** (user, 2026-12-24: adopted for now, the argument is not yet understood to satisfaction). The objections to settle:

- *All N_0 is by definition produced after the birth, and the shells look the same wherever the birth is placed.* So within independent emitters the full N_0 is consistent,
  and the factor does not follow from single-emitter GLV. It is a statement about how two emitters are connected. The delay does not contain it: the number in the
  shells does not depend on the birth point.
- The factor comes from one diagram, for soft gluons, without interference with other emitters. The parent is assumed to radiate with the total charge
  what the daughter does not, at angles wider than the splitting. That was argued (tau_2 < tau_1 needs such an angle for a soft gluon), not calculated.

**Before (2026-12-15 to 2026-12-24)** a sharp virtuality ceiling, Q_2^2 <= kappa z Q_split^2, stood for the same thing: tau_2 >= tau_1 / kappa, with kappa (`N0_KAPPA`) = 1 and an
uncertainty band of {1/2, 1, 2}. Integrated over ln(tau_2), the factor removes as much as a ceiling with kappa = 1 / e.

**Why a parton's own emissions do not reduce what it emits later.** For the continuing parton both orders of two emissions exist, and its clock takes care of them:
what forms faster has had its turn.

- *Two soft gluons off one emitter,* with D_i = k_perp,i^2 / (2 omega_i) = 1 / tau_i: the amplitude with 1 before 2 is 1 / (D_2 (D_1 + D_2)), with 2 before 1
  it is 1 / (D_1 (D_1 + D_2)). The first is suppressed for tau_2 << tau_1, which is the birth factor. But the sum is 1 / (D_1 D_2), two
  independent emissions: the faster one simply comes first. So the order of the emissions follows, and no emission is missing.
- *With a scattering,* a second source adds to the same current. In the soft limit every mode is still filled independently, on average with N_0 + N_1, and it does not
  matter from which of the two a gluon was drawn. The lifetime of an N_1 gluon counts from the scattering and the one of N_0 from the hard
  vertex, so their virtualities cannot be compared anyway.
- *A daughter is different:* its clock starts at its own branching, and no other order of emissions makes up for what it may not do.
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

### N_1 is not reduced yet (open, 2026-12-24)

N_1 of a daughter is still that of an emitter made at a sharp time. That is inconsistent with the reduced N_0, since N_1 also moves gluons of N_0 from l = k - q to k. What
negative N_1 is clipped only because N_0 was reduced is counted in `rad_neg_source`.

**The birth factor in GLV at first order in opacity.** Give the amplitude of the daughter's creation the time integral above, and keep GLV otherwise (soft gluon, u = 0, single and
double Born terms with their colour factors). With H = k / k^2, C = l / l^2, g(k) = D_1 / (D_1 + 1 / tau_f(k)), so that the birth factor is g^2, and a scattering at a distance z >> tau_1:

    N_1 ~ |(H - C) + g(l) C exp(-i l^2 z / (2 x E))|^2 - g(k)^2 H^2
        = (C - H)^2  +  [g(l)^2 C^2 - g(k)^2 H^2]  -  2 g(l) C.(C - H) cos(l^2 z / (2 x E))

- g = 1 gives back GLV, 2 C.(C - H) (1 - cos).
- *Second term:* gluons of N_0 moved from l to k. It has the birth factor of N_0, each at its own k_perp, and adds no gluons in total.
- *Third term:* interference of creation and scattering, one factor g.
- *First term (Gunion-Bertsch):* radiation caused by the scattering itself. **No factor.** The scattering happens after the daughter exists, and is a sharp source of its own.

So the factor must not multiply all of N_1. A daughter that has existed for much longer than tau_1 would otherwise never radiate the fast part of
N_1, however far it travels: it would remember its birth forever.

**Size:** 20 GeV gluon from a 100 GeV one with k_perp = 2 GeV (tau_1 = 1.6 fm), brick with T = 0.3 GeV, T1 at u = 0, ALPHA_MAX = 0.36, relative to N_1 as it is now, gluons (energy):

| Path after birth | g(k)^2 times all of N_1 | formula above |
|---|---|---|
| 4 fm | 0.06 (0.04) | 1.33 (1.52) |
| 8 fm | 0.09 (0.09) | 0.97 (1.03) |

The formula gives more at short paths because the daughter's fast field is not missing at its birth, so that the LPM suppression of these gluons goes away. It assumes z >> tau_1, so
the numbers at 4 fm are rough. It has no negative part here. *Not derived:* the factors of T2 - T4 and of the flow term A1 (`radiation.py`), and scatterings of the parent within tau_1.

## 5. Release

**The first window closes at 2 pi tau_f, like all others,** and releases N_0 + N_1 together. At leading log, the accumulated
N_1 in a shell follows F(a) = a (1 + cos a) - 2 sin a with a = L / tau_f. It is most negative at a = 2.33 and only rises from
there to 2 pi, so nothing negative is left behind. Until 2026-12-16, N_0 was released at pi tau_f, only so that gluons did not
appear later than necessary. The release no longer sets where they appear, and this phase (`N0_RELEASE_PHASE`) is gone.

**Gluons appear at c_1 tau_f,** the formation time of the seam, computed by `formation.py` from the actual momenta. Everything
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
  drawn. `q2_source` of the new partons uses the mass of the pair that is left. Before, a vacuum emission left its parent p - k.
- **What recoil closes is removed,** for N_0 and, since 2026-12-23, N_1. The number of emissions is set by the region allowed at birth (N_1: in every step). If recoil
  has closed the part where an emission falls, the emission is dropped. *This differs from the first
  specification,* which sampled again inside the remaining window. That keeps the number fixed while the region shrinks,
  and gave 5-10% too many partons compared with an unbinned reference.
- **N_0 is emitted around the parent's direction at the emission,** even with `FRAME: "birth"`. Its k_perp sets the virtuality of
  the branching, and an axis from before the last recoil would spoil that. With "birth", an N_1 gluon from the same shell gets another axis
  (`HANDOFF_tauf_hybrid.md`, section 2, "When the parent turns").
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
- The kappa band is wide. These rows, and all numbers of this section, are from the virtuality ceiling, before the birth factor (section 4).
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

`tests/test_vacuum_shells.py` (34 tests): kernels and coupling; the seam against the hook's functions; filled N_0 against
independent quadrature, with and without angular ordering; the birth factor against the formation times of the seam; what is inherited after every release; suppression by negative N_1;
stepping through a brick against a single flush; the shared recoil of N_0 and N_1; energy, flavour and colour conservation; limits handed over by Pythia; the generation limit `RAD_GENS`.

## 7. Open decisions

1. **Default for angular ordering,** to be decided on physics. That it brings the multiplicity close to Pythia's is not an
   argument by itself. For: soft-gluon coherence is a QCD result, and without it a soft wide-angle gluon is radiated by both
   daughters instead of once by their parent. Against: it is interference between several gluons, which first-order GLV does
   not contain, the medium partly destroys it, and wide-angle radiation after g -> q qbar is lost (section 8).
2. **Release time of Pythia's kept emissions** (tau_f after birth) is provisional.
3. **Birth factor** (section 4): revisit the argument for it, and decide how it enters N_1.

**Decided: no dipole limit.** The soft radiation pattern of a colour dipole is a prediction of QCD, but cutting it sharply
into two halves, and choosing the partner, are modelling choices. It also goes beyond a single GLV emitter. The remaining
excess over Pythia is accepted as a difference between the models.

## 8. Known limitations

- The birth factor and the recoils treat quarks as massless. The seam uses Pythia's masses, to match the veto. Soft gluons off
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
