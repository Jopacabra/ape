# Recoil schemes: who pays for an emission

Why an emission of on-shell partons cannot conserve energy and momentum by itself, which schemes exist, and what was decided for the vacuum radiation N_0
(2026-12-23). The shower itself is described in `tauf_hybrid_summary.md`, the present recoil of N_1 in `HANDOFF_tauf_hybrid.md` section 2.

**Status: decided, not implemented.** The code still conserves the three-momentum in N_0.

In short:

- Two on-shell partons with a finite k_perp have more energy, or less momentum, than one on-shell parent. The difference is hbar c / tau_f, and something
  outside the pair has to take it up: the static centres in N_1, the hard process in N_0.
- Until now N_0 kept the momentum and let the energy grow: 9% for a 125 GeV gluon if the shells make the whole shower.
- **Decision (user, 2026-12-23):** N_0 conserves the energy in the rest frame of the hard process, with the function that N_1 already uses,
  `medium_recoil`. The same in the medium and the pp reference, with and without Pythia's shower.
- **The aim behind it:** N_0 and N_1 on an equal footing. They interfere, so it should not matter from which of the two a gluon was drawn. The recoil is
  one of several places where it does matter today (section 7).
- **Accepted limitation:** the two jets of a dijet no longer balance exactly (section 5).

Notation: p, k are the three-momenta of the parent and the gluon, E = |p|, omega = |k| = x E, p' that of the parent afterwards. k_perp is relative to p. U
is the velocity of a frame. hbar = c = 1 in formulas, where 1 / tau_f stands for hbar c / tau_f.

## 1. The problem

**An on-shell massless parton cannot split.** Suppose energy and momentum are both conserved, p^mu = k^mu + p'^mu. Then

    0 = p^2 = (k + p')^2 = 2 (omega E' - k . p') = 2 omega E' (1 - cos theta),

so theta = 0. Any emission with k_perp > 0 needs p^2 = Q^2 > 0, or an exchange with something else.

**Counting.** The spectrum gives omega, k_perp and the azimuth, that is all of k. The recoiling parton has three components and one condition, E' = |p'|.
Four conservation laws are too many. Transverse momentum fixes two components, and the one that is left can satisfy either the energy or the longitudinal
momentum. *A recoil scheme is the choice of which.*

**The size of the mismatch.** With p' = p - k (momentum conserved), and k_perp small against omega and E - omega:

    omega - k_z      ~  k_perp^2 / (2 x E)
    E' - (E - k_z)   ~  k_perp^2 / (2 (1 - x) E)
    Delta = omega + E' - E  ~  k_perp^2 / (2 x (1 - x) E)  =  Q^2 / (2 E)  =  1 / tau_f

Delta is the same quantity in three roles: the energy that is missing, the virtuality of the pair, and the inverse formation time.

**In perturbation theory this is no accident.** Time-ordered perturbation theory conserves the three-momentum at every vertex, but not the energy of the
intermediate states. The energy denominator is 1 / Delta, and exp(i Delta t) is the phase. The LPM phase of GLV, (k - q)^2 z / (2 omega), is this one. The
state may live for about 1 / Delta. Only the complete process, with the source and the scattering centres, has to conserve energy.

**What GLV says about it.** The source enters as a current J(p) that hardly changes when p is shifted by the momenta of the radiation and the scatterings.
(Standard assumption of GLV, nucl-th/0006010; quoted from memory, not re-read for this note.) So the hard process can supply Delta at no cost, and
corrections of relative order Delta / E are dropped. **All schemes below agree within this accuracy. GLV does not choose between them.** The choice has to
come from what the source is.

## 2. Where the energy gain comes from

**It is a hard effect.** The spectrum goes like dk_perp^2 / k_perp^2 and Delta like k_perp^2. The mean gain is therefore an integral over dk_perp^2,
dominated by the upper limit. With the kinematic edge k_perp < min(x, 1 - x) E as the limit, one gluon emission contributes for a gluon emitter

    <Delta> / E  ~  alpha_s / (2 pi)  int_0^(1/2) dx  P(x)  x / (2 (1 - x))  ~  0.3 alpha_s,

about 5% for alpha_s = 0.16. It is a fixed fraction of E, up to the running of alpha_s. The most extreme emission, x = 1/2 and k_perp = E / 2, gains 62%.

**With the seam it is bounded.** An emission off a parton at mid-rapidity that forms after tau_0 gains at most about hbar c / tau_0 = 0.53 GeV for tau_0 =
0.37 fm (up to 0.7 GeV was seen; tau_0 is a cut on the longitudinal proper time, counted from the birth of the emitter). So the gain falls like 1 / E: 5.1
/ 2.0 / 0.7% at 10 / 50 / 200 GeV are 0.5 / 1.0 / 1.4 GeV.

| Parton | Gain, shells make everything | Gain, shells from 0.37 fm on |
|---|---|---|
| gluon, 50 GeV | 11.8 +- 0.6% | 2.3 +- 0.1% |
| gluon, 125 GeV | 9.2 +- 0.3% | 1.1 +- 0.04% |
| gluon, 400 GeV | 7.6 +- 0.6% | |
| quark, 125 GeV | 4.1 +- 0.3% | |

- Of the gain without the seam (125 GeV gluon), 79% comes from emissions with tau_f < 0.37 fm, 61% from tau_f < 0.1 fm.
- 43% of it comes from single emissions that gain more than 5% of E. There are 0.34 of them per cascade.

**It lands on the emitter.** omega is fixed when the gluon is drawn, so the emitter ends with E - omega + Delta. The hardest parton of the jet gets too
much energy, and the leading jet with it.

**It is the mass of the jet, booked in the wrong place.** A jet with the mass M needs E_jet^2 - P_jet^2 = M^2. The present scheme keeps P_jet and raises
E_jet to sqrt(P_jet^2 + M^2). In a hard process of given energy it is the other way round: the energy is there, and the momentum has to be smaller. The
amount of radiation is not the problem, only its kinematics.

## 3. Why not keep the partons off shell?

Partons in a shower *are* off shell. This does not remove the choice, for five reasons.

1. **It renames the problem.** Giving the parent a virtuality Q^2 changes E or |p|. Which one, is the recoil scheme:

       p_a = (sqrt(E^2 + Q^2), E)     momentum kept    the present scheme
       p_a = (E, sqrt(E^2 - Q^2))     energy kept      the new scheme

   Both are off-shell parents that split with exact conservation of four-momentum. The mismatch has moved to the vertex that *made* the parent on shell.
2. **Q^2 is known too late.** It is the invariant mass of what the parton will become. When the parton is made, by the hard process or by a branching, its
   later emissions have not been drawn. In the medium they also depend on scatterings that have not happened.
3. **A shower that picks Q^2 first is another algorithm.** Virtuality-ordered showers (old Pythia, JEWEL) draw Q^2 of a parton with a Sudakov factor and
   then build the kinematics of its production. Ours is a superposition of independent emissions off one emitter, ordered in formation time. That is what
   makes it readable as GLV.
4. **It would be counted twice.** The lifetime of the off-shell state, E / Q^2, is in the spectrum already, as the phase 1 - cos(z / tau_f). N_1 and the
   elastic cross sections are derived for on-shell partons before and after. An off-shell propagator on top has no place in them.
5. **The final partons have to be on shell,** for the hadronization and as physical states of a jet. Energy and momentum are counted there. An intermediate
   virtuality does not change the sum.

What we do keep of the off-shellness: tau_f, and the virtuality ceiling of the daughters (`tauf_vacuum_shower.md` section 4).

## 4. The schemes

### A. Three-momentum (present)

    p' = p - k,      E grows by Delta

Exact k_perp for both. The energy is supplied by nobody. It is conserved in no frame, since the partons only ever gain.

### B. Local energy conservation (chosen)

In a frame U, with all quantities taken there,

    |p'| = E - omega,      direction of p' = direction of p - k                    medium_recoil(p, k, U)

- The source takes up a momentum q with |q| = |p - k| - (E - omega) ~ Delta, opposite to p - k, and no energy in the frame U. It is the smallest transfer
  that keeps all partons on shell. As a four-vector, q . U = 0.
- **p . U is conserved,** and it is additive: if a whole cascade uses the same U, the sum over its partons is that of the first parton, to rounding
  (tested).
- The gluon keeps its k_perp. That of the emitter shrinks by the factor (E - omega) / |p - k| = 1 - Delta / ((1 - x) E + Delta), an effect of relative
  order k_perp^2 / E^2. Q^2 and tau_f change by the same relative order.
- omega = x E stays an energy fraction, as in the spectra.
- It needs omega < E in the frame U. This follows from the limits of N_0 if U is nearly at rest in the lab, but not in general (section 6).
- *Local:* only the emitter changes, from the emission on.

**B', a variant: q exactly along the parent.** Then p' = -k_perp + e sqrt((E - omega)^2 - k_perp^2), with e = p / E.

- k_perp is exact for both daughters, their momenta are symmetric in x <-> 1 - x, and the pair keeps the direction of the parent.
- It has a solution for every k_perp < (1 - x) E, which is the kinematic edge of N_0.
- Its jets agree with those of B within errors (table in section 5).
- It is not used, because N_1 has B and the two should not differ. It would also need a rule for the momenta that the parton had between the emission and
  the release. **For later review:** using B' for N_0 *and* N_1.

### C. Local light cone

Take x as the fraction of p+ = E + p_z along the parent, and give every daughter p- = k_perp^2 / p+. Then p+ and k_perp are conserved and p- grows by Q^2 /
p+.

- Energy and longitudinal momentum share the mismatch: E grows by Q^2 / (4 E), half of A. Measured: 4.0% instead of 9.2%. It does not solve the problem.
- p- has to be supplied by a partner moving the other way. With one, this is the scheme of a dipole shower.
- x changes its meaning, and N_1 would have another recoil than N_0.

### D. Global rebuild

Section 5.

### E. A recoiling partner

In a dipole shower the colour partner supplies Delta, and four-momentum is conserved at every step. Excluded for now: a partner is not part of a single GLV
emitter, and in the medium it may be far away and have scattered.

## 5. The global rebuild, and why it is not local

**What the exact answer looks like.** The hard process gives the energy sqrt(s) in its rest frame, shared at first by two massless partons with E = sqrt(s)
/ 2 each. If they become jets with masses M_1 and M_2, four-momentum conservation leaves no freedom:

    E_1  =  (s + M_1^2 - M_2^2) / (2 sqrt(s))   =   E + (M_1^2 - M_2^2) / (4 E)
    E_2  =  (s + M_2^2 - M_1^2) / (2 sqrt(s))   =   E - (M_1^2 - M_2^2) / (4 E)
    |P|  ~  E - (M_1^2 + M_2^2) / (4 E),        the same for both

A global rebuild lets both showers finish, computes M_1 and M_2, and then boosts every parton of jet 1 along its axis until the jet has (E_1, |P|), and
every parton of jet 2 likewise. Angular-ordered showers do this at the end (Herwig). Inside a jet the same step repeats: a daughter that has become massive
changes the momentum of its sibling.

**Why this is non-local.** E_1 contains M_2, and |P| contains both masses. So each parton's momentum depends on emissions elsewhere, and later. Take one
more emission in jet 1, with formation time tau_f. It raises M_1^2 by 2 E / tau_f, wherever in the jet it happens, and then:

| | Energy | Momentum |
|---|---|---|
| jet 1 | + 1 / (2 tau_f) | - 1 / (2 tau_f) |
| jet 2 | - 1 / (2 tau_f) | - 1 / (2 tau_f) |
| *for comparison, local energy conservation:* jet 1 | 0 | - 1 / tau_f |
| jet 2 | 0 | 0 |

- **In space:** jet 2 is on the other side of the event, moving away at the speed of light. No signal from the emission reaches it. All other partons of
  jet 1 change as well, not only the emitter.
- **In time:** the partons to be corrected have been emitted long ago. In vacuum this is harmless: nothing has happened to them, and only the final momenta
  count. In a medium they have scattered and radiated *with their old momenta*. Rates, kicks and formation times would have to be done again, which changes
  the emissions, the masses, and so the correction.
- **After the medium has acted, there is nothing to rebuild to.** The jets have exchanged energy and momentum with the fluid, so their total is no longer
  sqrt(s). M_1 contains medium-induced radiation, which the hard process did not pay for.
- **pp and medium would differ.** The pp reference could be rebuilt, the medium event could not, and the difference would enter R_AA.

**Nature is not non-local either.** The source, both jets and all emissions belong to one amplitude, whose total four-momentum is fixed from the start. The
correlation between the jets is made at the hard vertex; nothing travels. Only the *algorithm* finds out late what the masses are, because it generates the
event forward in time. That is reason 2 of section 3 again.

**What the local scheme gives up.** Total energy is exact. Each jet has E_i = E and |P_i| = sqrt(E^2 - M_i^2), so the dijet has the momentum imbalance

    |P_1| - |P_2|  ~  (M_2^2 - M_1^2) / (2 E)

which is zero on average. Each jet's energy and momentum is off by half of it.

Numbers: 720 pairs of independent 125 GeV gluon cascades, vacuum, partons, anti-kT R = 0.4. "Jet yield" is the sum over jets of (p_T / E)^5, the weight of
a spectrum ~ p_T^-6.

| | Present (A) | Local energy (B) | B, then rebuilt |
|---|---|---|---|
| **Shells make everything:** total energy | 1.099 | 1 | 1 |
| rms imbalance (\|P_1\| - \|P_2\|) / E (median size) | 0 | 0.10 (0.05) | 0 (*) |
| rms shift of a jet's energy by the rebuild | | | 0.05 E |
| jet yield | 0.443 +- 0.008 | 0.352 +- 0.008 | 0.318 +- 0.007 |
| mean A_J of the leading jets | 0.129 +- 0.004 | 0.166 +- 0.005 | 0.124 +- 0.004 |
| **Shells from 0.37 fm on:** total energy | 1.011 | 1 | 1 |
| rms imbalance | 0 | 0.009 | 0 (*) |
| jet yield | 0.863 +- 0.003 | 0.818 +- 0.003 | 0.817 +- 0.003 |
| mean A_J | 0.0146 +- 0.0005 | 0.0171 +- 0.0006 | 0.0137 +- 0.0005 |

- (*) Along the jets. The test did not turn the jets back to back again after the recoil, which leaves a total momentum of 0.03 E on average (0.001 E with
  the seam).
- With the seam, local and global agree for the yield. Without it, the local yield is 10% higher.
- The rebuild has an ambiguity of the same size: applied to the cascades of A it gives 0.287 +- 0.007, because their masses are larger.
- **A_J is the observable to be careful with** in the mode without Pythia's shower: the local scheme makes dijets a third more asymmetric than the rebuild.
  State it with any dijet result.

**A middle way, not planned.** Before tau_0 there is no medium. A rebuild with only the emissions that form before tau_0 would be causal, the same in pp
and medium, and would cover about 80% of the mismatch. But it links the two jets, and it needs a synchronized stop of both showers at tau_0.

**Other effects of B** (single cascades of 125 GeV partons):

| | Leading jet p_T / E, A -> B | Jet yield, A -> B |
|---|---|---|
| gluon | 0.809 -> 0.734 (+- 0.006) | 0.45 -> 0.35 (+- 0.01) |
| quark (with B') | 0.912 -> 0.865 (+- 0.008) | 0.72 -> 0.63 (+- 0.02) |
| gluon, only after 0.37 fm (with B') | 0.970 -> 0.958 (+- 0.002) | 0.864 -> 0.819 (+- 0.007) |

For the 125 GeV gluon without the seam, B' gives 0.730 and 0.353, like B. How much of the change cancels in R_AA has not been measured.

## 6. The frame

Energy conservation needs a frame, because the transfer is purely spatial only in one: q . U = 0. **Whoever takes up the recoil defines it.** The centres
are at rest in the fluid, the source in the rest frame of the hard process, U = P / E of the two outgoing partons.

**For the present cuts this is the lab.** The Pythia cuts (`BOOST_MAX` = 0.1, `RAP_MAX` = 0.1) are applied to the 2 -> 2 process. Without ISR (`SHOWER:
False`) it moves along the beam only, with a velocity below 0.1. The present scheme works in the lab too, so in this sense the frame does not change. Wider
cuts would need the real frame.

**With Pythia's shower it is not quite the lab.** 400 events, p_T-hat 100 - 150 GeV, ISR and MPI on:

| | Median | 90% below |
|---|---|---|
| hard 2 -> 2 pair, transverse velocity (recoil against ISR) | 0.11 | 0.30 |
| the same, longitudinal | 0.07 | 0.22 |
| MPI pairs, \|rapidity\| | 1.9 | 4.7 |

- For the hard pair the lab would be a fair approximation: the error is ~ U Delta, with Delta < 0.5 - 0.7 GeV after tau_0.
- For MPI it would not. In the lab, a forward parton would lose too little p_T, by 1 / cosh^2(y), and its shower would depend on rapidity.
- **So each parton should carry the U of its own scattering,** and hand it on to what it emits. ISR partons take the one of the scattering that they lead
  to. Beam remnants have none (lab).

**A frame that does not work:** the one in which the emitting parton has rapidity 0, where the edges of N_0 are defined. It changes from parton to parton,
so nothing is additive over the cascade. And for a soft parton near the beam, a gluon at a wide angle can have more energy there than its emitter, which
leaves no solution (about 0.1 - 0.2 emissions per cascade).

**A strongly boosted hard process** has a small version of this problem: the limits on k_perp are set in the lab. At y = 2, 0.17 emissions per cascade
could not be afforded in U and were dropped; the jet yield agreed with the one at y = 0 (0.355 +- 0.015). The implementation has to check E > omega in U at
every emission.

## 7. N_0 and N_1 on an equal footing

**Why.** N_0 + N_1 is one probability: the square of a sum of amplitudes. Where they interfere, a gluon has no origin. The code draws from the sum and
*then* labels the gluon at random, with the probabilities of the two spectra. Everything that depends on the label is an artefact, unless it stands for a
real difference in what took up the recoil.

**What scheme B does for the recoil.** One rule for all: the energy is conserved in the rest frame of whatever takes up the momentum. If the fluid is at
rest in the frame of the hard process, as in the brick, the label has no effect at all. Today it decides between E + Delta and E.

**What is left: flow.** N_1 conserves the energy in the frame of the fluid, N_0 in that of the hard process. For the same k, the emitter's energy differs
by

    - v / (1 - v) Delta     fluid moving with the parton
    + v / (1 + v) Delta     against it

For v = 0.5 along the parton this is -Delta, as large as the effect itself: in the frame of the fluid the parton is slower, tau_f shorter, and the transfer
larger, and the moving centres do work. Example: E = 50, omega = 10, k_perp = 2 GeV, tau_f = 0.78 fm: 0.25 GeV; +0.07 GeV if the fluid moves sideways. It
is a physical difference between two sources of recoil, but it is decided by the label. Ways to deal with it:

- *Keep the random label (now).* It shares the recoil between hard process and centres in proportion to N_0 : N_1, which is right on average, with the
  right limits: no medium gives the pp reference, N_1 >> N_0 gives GLV.
- *Share it in every emission:* p' as the average of the two results with the weights of the cell, put on shell. Same mean, no label. To be considered.
- *One frame for both* is excluded. The fluid for N_0 does not go over into the pp reference for a dilute medium. The hard process for N_1 contradicts the
  static centres and the elastic scattering.

**Where else the label matters today** (`ShellAccumulator._release_vacuum`, all for later review):

| Step | N_0 | N_1 | Comment |
|---|---|---|---|
| Recoil | three-momentum | energy, fluid frame | fixed by scheme B, up to flow |
| Emission that the emitter can no longer afford | dropped | drawn again in what is left of the shell (`_sample_medium` with the present E), dropped only if nothing is left | **Inconsistent.** For N_0, drawing again was found to give 5 - 10% too many partons |
| Axis | emitter's direction at the emission | the same with `FRAME` "current", the birth axis with "birth" | "current" is the consistent choice. The fallback in `config.py` is still "birth" |
| Emission time | c_1 tau_f of its own (omega, k_perp) | c_1 tau_f of the centre of the shell | differs within a shell |
| Lower limit of k_perp, energy left | `N0_KT_MIN`, limits at p_T | Debye mass, limits at p.u, at least sqrt(2) mu | two infrared cutoffs in one shell |
| Distribution within a shell | alpha_s(k_perp^2) P(x) / k_perp^2 | flat in k_perp^2 and ln(omega) | resolution of the grid |
| Virtuality ceiling | yes | no | deliberate (`tauf_vacuum_shower.md` section 4) |
| Splitting function | full | soft limit | the option "soft form everywhere" in `tauf_hybrid_summary.md` section 5 |
| g -> q qbar | yes | no | GLV has no N_1 for it |

## 8. Implementation notes

Not started. What it takes:

1. **Recoil.** `_release_vacuum`: `medium_recoil(q, k, U)` instead of q - k, also for the second quark of g -> q qbar. An emission with omega >= E in U is
   dropped (`rad_n_kin_lost`).
2. **The frame U on every parton,** a three-vector on `Particle`, passed on where partons are copied or emitted (`EventRecord.spawn_child_particles`,
   `spawn_radiation`, `spawn_splitting`).
3. **Its value for Pythia's partons** (`pythia.ape_partons`). Python has no access to Pythia's `partonSystems` ("Unregistered type"), but the mothers in
   the event record are enough: a prototype traced every final parton of 400 events with ISR and MPI (18247, without the beam remnants) to its scattering.
   The total momentum of the outgoing pair then gives U.
4. **Formation time and seam.** The pair now has the energy E and the momentum ~ E - Delta. The criterion in `formation.py` (`formation_point`,
   `proper_time`) uses the actual four-momenta and does not change, and neither does Pythia's veto. But two places in the shells assume p' = p - k and have
   to follow: `seam_kt2_max`, the inverse of the criterion, and `ShellAccumulator._emission_time`. `seam_kt2_max` uses that the pair moves along the
   parent. With B this holds only up to a small tilt (with B', exactly), so its accuracy has to be checked against the criterion. Without Pythia's shower
   there is no seam and only `_emission_time` matters.
5. **Tests.** p.U conserved over a cascade, in vacuum, and in a brick with `flow_sampled_exact`; N_0 and N_1 with the same recoil in a brick at rest; the
   seam's inverse against its criterion; `tests/test_vacuum_shells.py` checks p - k explicitly and has to change.
6. **Afterwards:** repeat the brick suite (its point 6, energy of the final partons, should become 0) and correct the documents that describe the present
   scheme.

**Not tested yet:** B in a medium, at hadron level, or in R_AA.

**The numbers in this note** come from the production shells with the recoil replaced in memory (code of 2de9843, alpha_s(M_Z) = 0.1365, kappa = 1, no
angular ordering, g -> q qbar on), in throwaway scripts that are not in git. Repeat them with the implementation.
