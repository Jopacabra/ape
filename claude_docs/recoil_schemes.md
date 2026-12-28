# Recoil schemes: who pays for an emission

Why an emission of on-shell partons cannot conserve energy and momentum by itself, which schemes exist, and what was decided for N_0 and N_1
(2026-12-23). The shower itself is described in `tauf_hybrid_summary.md`, the recoil of N_1 alone in `HANDOFF_tauf_hybrid.md` section 2.

**Status: implemented** (2026-12-23, branch `claude/recoil-schemes`). Section 7 has the rules for N_0 and N_1 together, section 8 the code, what was tested, and
what is left for later review.

In short:

- Two on-shell partons with a finite k_perp have more energy, or less momentum, than one on-shell parent. The difference is hbar c / tau_f, and something
  outside the pair has to take it up: the static centres in N_1, the hard process in N_0.
- Before, N_0 kept the momentum and let the energy grow: 9% for a 125 GeV gluon if the shells make the whole shower.
- **Decision (user, 2026-12-23):** N_0 conserves the energy in the rest frame of the hard process, with the function that N_1 already uses,
  `medium_recoil`. The same in the medium and the pp reference, with and without Pythia's shower.
- **The aim behind it:** N_0 and N_1 on an equal footing. They interfere, so it should not matter from which of the two a gluon was drawn.
- **So they share the recoil in every emission** (user, 2026-12-23): hard process and scattering centres take it up together, in proportion to their parts of the
  spectrum. Both drop what the emitter can no longer afford, and both place the gluon by the same rule (section 7).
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

**It is the mass of the jet, booked in the wrong place.** A jet with the mass M needs E_jet^2 - P_jet^2 = M^2. The old scheme keeps P_jet and raises
E_jet to sqrt(P_jet^2 + M^2). In a hard process of given energy it is the other way round: the energy is there, and the momentum has to be smaller. The
amount of radiation is not the problem, only its kinematics.

## 3. Why not keep the partons off shell?

Partons in a shower *are* off shell. This does not remove the choice, for five reasons.

1. **It renames the problem.** Giving the parent a virtuality Q^2 changes E or |p|. Which one, is the recoil scheme:

       p_a = (sqrt(E^2 + Q^2), E)     momentum kept    the old scheme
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

What we do keep of the off-shellness: tau_f. The virtuality ceiling of the daughters was removed on 2026-12-24 (`tauf_vacuum_shower.md` section 4).

## 4. The schemes

### A. Three-momentum (until 2026-12-23)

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
- It needs omega < E in the frame U. The limits of N_0 guarantee this if omega and k_perp are taken in U (section 6).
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

| | Before (A) | Local energy (B) | B, then rebuilt |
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
False`) it moves along the beam only, with a velocity below 0.1.

**With Pythia's shower it is not quite the lab.** 400 events, p_T-hat 100 - 150 GeV, ISR and MPI on:

| | Median | 90% below |
|---|---|---|
| hard 2 -> 2 pair, transverse velocity (recoil against ISR) | 0.11 | 0.30 |
| the same, longitudinal | 0.07 | 0.22 |
| MPI pairs, \|rapidity\| | 1.9 | 4.7 |

- For the hard pair the lab would be a fair approximation: the error is ~ U Delta, with Delta < 0.5 - 0.7 GeV after tau_0.
- For MPI it would not. In the lab, a forward parton would lose too little p_T, by 1 / cosh^2(y), and its shower would depend on rapidity.
- **So each parton carries the U of its own scattering** (`Particle.source_frame`) and hands it on to what it emits. ISR partons take the one of the
  scattering that they lead to. Beam remnants have none (lab).

**A frame that does not work:** the one in which the emitting parton has rapidity 0, where the edges of N_0 are defined. It changes from parton to parton,
so nothing is additive over the cascade. And for a soft parton near the beam, a gluon at a wide angle can have more energy there than its emitter, which
leaves no solution (about 0.1 - 0.2 emissions per cascade).

**The emission is defined in U too.** The spectrum gives a fraction x and a k_perp. They are taken in the frame U: k_perp relative to the emitter there, and
omega = x times the emitter's energy there. For U = 0 nothing changes. In the lab instead, two things go wrong for a moving hard process:

- *Affordability:* a gluon inside the limits can have more energy in U than its emitter. In the toy version, 0.17 emissions per cascade were lost this way at y = 2.
- *Boost invariance with a seam:* the pair after the recoil depends on U, and so does its formation point. N_0 of a 10 GeV gluon (tau_0 = 0.37 fm) at
  y = 2.4 would be 21% larger than at y = 0. With omega and k_perp in U it is the same to 0.5% (3 - 4% with the old recoil).

k_perp and x of N_1 are read in U as well, since both spectra share the shells. N_1 is computed with the lab momentum of the parton. The two agree for U along the
parton or U = 0, and differ by a relative order U at large angles otherwise. This matters for MPI partons only.

## 7. N_0 and N_1 on an equal footing

**Why.** N_0 + N_1 is one probability: the square of a sum of amplitudes. Where they interfere, a gluon has no origin. The code draws from the sum and
*then* labels the gluon at random, with the probabilities of the two spectra. Everything that depends on the label is an artefact, unless it stands for a
real difference in what took up the recoil.

### Who takes up the recoil: both, in every emission

One rule for all: the energy is conserved in the rest frame of whatever takes up the momentum. If the fluid is at rest in the frame of the hard process, as in
the brick, there is only one frame, and the label has no effect. With flow there are two. For the same k, the emitter's energy differs by

    - v / (1 - v) Delta     fluid moving with the parton
    + v / (1 + v) Delta     against it

For v = 0.5 along the parton this is -Delta, as large as the effect itself: in the frame of the fluid the parton is slower, tau_f shorter, and the transfer
larger, and the moving centres do work. A random label would decide it. **Instead, both take up the recoil together** (`recoil_frame`): the frame V has the direction of the
weighted mean of the four-velocities,

    V  ~  (1 - w) U + w u,       w = N_1 / (N_0 + N_1) in the shell and azimuth of the emission, N_1 >= 0,

and the emitter keeps E - omega there.

- **Limits:** w = 0, no medium, is the pp reference. w = 1, N_1 >> N_0, is GLV with static centres. If N_1 < 0, w = 0: the medium removes vacuum emissions, and
  those that are left are vacuum emissions.
- **It is a prescription.** First order in opacity does not say how the two share the recoil. The mean of four-velocities treats both sides alike and always gives
  a frame. It is not the mean of the two results: at v = 0.5 along the parton and w = 1/2, the partons lose 0.37 / tau_f on average, 0.50 with the random label.
- *One frame for both* is excluded. The fluid for N_0 does not go over into the pp reference for a dilute medium. The hard process for N_1 contradicts the
  static centres and the elastic scattering.
- g -> q qbar has no N_1, so w = 0.

### What the emitter can no longer afford is dropped, for both

**The expected numbers cover the whole phase space** (checked in the code). N_0 is filled once, at birth, over the region open at the energy at birth. N_1 is
added in every step, over the region open at the energy of the parton *in that step*. Recoil only lowers the energy, so in both cases this covers what is open at the
release.

**Then dropping is exact.** Let lambda be the expected number in the full region F and lambda_o the part of it in the region O that is still open. Draw n from a
Poisson distribution with mean lambda, place each emission in F by the spectrum, and keep those in O, each with the probability p = lambda_o / lambda:

    P(m kept)  =  sum_(n >= m)  e^(-lambda) lambda^n / n!  (n over m) p^m (1 - p)^(n - m)  =  e^(-lambda_o) lambda_o^m / m!

This is what computing lambda with the open region alone would give, with the same spectrum inside O. No probability is lost: "no emission" includes "one that could
not happen". It is the veto algorithm of every parton shower.

**Drawing again is not.** It keeps the number at lambda and squeezes it into O, which raises the spectrum there by lambda / lambda_o. A toy with recoil: exact 4.121
+- 0.008 gluons, dropping 4.122, drawing again 4.866. It would be right only with lambda_o as the mean, which is not known when the number is drawn.

**N_1 now remembers the energy it was filled at** (`filled_E`, the mean over the window) and draws from that region. Before, it drew from what was left of the shell. The
effect was small, since it stayed within the shell: 0.05 of 7.2 N_1 gluons per event in the 4 fm brick.

Two approximations are left (for later review):

- *The density is that of the filling.* Dropping corrects the region, but the spectrum inside keeps x = omega / E of the filling, not of the emission. **Negligible with `N0_SOFT`**
  (checked 2026-12-28), because at fixed omega the soft spectra hardly depend on E. In N_0, (2 C_R / x) dx = 2 C_R d omega / omega: E cancels. In N_1, x and E appear as x E = omega,
  and only the cutoff of the momentum transfer, Q^2 = `Q_FACTOR` (p.u) mu, still contains E. Largest change of the density at fixed omega and k_perp, when the energy of the emitter
  falls from 100 GeV:

  | Spectrum | to 50 GeV | to 30 GeV |
  |---|---|---|
  | N_0, soft | 0 | 0 |
  | N_1, T = 0.3 GeV, 4 fm, omega = 2, 5, 10 GeV, k_perp = 0.8 - 3 GeV, u_perp = 0 and 0.5 (`ALPHA_MAX` 0.40, two loops) | 2% | 3.5% |
  | N_0, full splitting function, omega = 10 GeV: quark | -9% | -20% |
  | the same: gluon | -4% | -1% |

  It matters with the full splitting functions (`N0_SOFT: False`), which Pythia's shower needs, mainly for quarks: too many hard gluons from partons that have lost much of their energy.
  Not measured in events. The correction would be to keep an emission with the ratio of the two densities, at the emission and at the filling. Where the ratio can exceed 1, as for
  hard splittings of a gluon, the shells have to be filled with an upper bound first.
- *Shells release at different times.* An emission is checked against the momenta held from its emission to its release. These can contain the recoil of one that
  forms later but was released earlier.

### Emission time

Since 2026-12-24: `emission_position.md`. Until then: c_1 tau_f after the window opened, with the tau_f of the emission's own omega and k_perp and the kinematics of the recoil (`formation.daughters`), for N_0 and N_1.
Before, N_1 used the tau_f of the centre of its shell. Without vacuum radiation, emissions released together are now applied in order of time as well.

### Where the label still matters

| Step | N_0 | N_1 | Comment |
|---|---|---|---|
| Axis | emitter's direction at the emission | that of every step that contributed (`FRAME` "birth", default since 2026-12-24) | `turning_emitter.md`. "current": the same as N_0 |
| Lower limit of k_perp, energy left | `N0_KT_MIN`, limits at p_T | max(Debye mass, `N0_KT_MIN`), limits at p.u, at least sqrt(2) times that | shared in the medium since 2026-12-24 (`tauf_vacuum_shower.md` section 4). The frames differ |
| Distribution within a shell | alpha_s(k_perp^2) P(x) / k_perp^2 | flat in k_perp^2 and ln(omega) | resolution of the grid |
| Splitting function | full | soft limit | the option "soft form everywhere" in `tauf_hybrid_summary.md` section 5 |
| g -> q qbar | yes | no | GLV has no N_1 for it |

The settled ones: recoil, emissions that cannot be afforded, emission time.

## 8. Implementation

| What | Where |
|---|---|
| frame U of every parton | `Particle.source_frame`; `pythia.source_frames` traces the partons to their scattering through the mothers in the event record |
| recoil | `plasma_interaction.medium_recoil`, `recoil_frame` |
| emission in the frame U | `ShellAccumulator._momentum` |
| dropping | `_filled_at`, `_medium_allowed`, `vacuum_allowed`, `_can_afford`; counted in `rad_n_kin_lost` |
| kinematics of the pair, seam | `formation.daughters`, `seam_kt2_max` |

**The seam.** The criterion (`formation_point`, `proper_time`) and Pythia's veto did not change. Pythia applies it to the four-momenta after its own branching, the
shells to those after their recoil. The pair now has the momentum p - d p_hat with a deficit d ~ 1 / tau_f. For a given parton the criterion is then a condition on d
alone, so there is one critical d per parton. It is found by bisection, and gives the limit on k_perp for every x in closed form, with Pythia's quark masses.

- `medium_recoil` tilts the pair a little against the emitter, which this neglects. Proper time at the edge, averaged over the azimuth, against tau_0: off by less
  than 0.1% (median) for partons near mid-rapidity in U. Up to 5% was seen for soft ones, and typically 0.2 - 0.6% for MPI partons up to 1.5 units away.
- With B' the tilt would vanish.

**Tests** (`tests/test_vacuum_shells.py`, `test_tauf_radiation.py`): energy in U conserved over a vacuum cascade; N_0 and N_1 with the same recoil, and with the shared
frame with flow; its limits; an emission from a moving hard scattering is the boosted one of a scattering at rest; dropping gives the number of the open region; the
seam against its criterion, with masses and moving frames; N_0 independent of rapidity.

**For later review:**

- B' (recoil exactly along the emitter) for N_0 and N_1 together (section 4).
- The two approximations of dropping (section 7). The two infrared cutoffs were settled on 2026-12-24.

**What it changes** (single cascades in vacuum, partons, anti-kT R = 0.4, production code before and after, 700 - 2100 cascades per entry):

| | Energy of the partons / E | Partons | Leading jet p_T / E | Jet yield, sum of (p_T / E)^5 |
|---|---|---|---|---|
| gluon, 50 GeV | 1.118 -> 1 | 10.8 -> 9.9 | 0.753 -> 0.679 (+- 0.006) | 0.364 -> 0.283 (+- 0.008) |
| gluon, 125 GeV | 1.097 -> 1 | 18.6 -> 17.6 | 0.801 -> 0.732 (+- 0.004) | 0.447 -> 0.353 (+- 0.007) |
| gluon, 400 GeV | 1.077 -> 1 | 35.9 -> 34.2 | 0.842 -> 0.781 (+- 0.007) | 0.532 -> 0.436 (+- 0.012) |
| quark, 125 GeV | 1.049 -> 1 | 11.6 -> 11.1 | 0.898 -> 0.865 (+- 0.004) | 0.688 -> 0.625 (+- 0.007) |
| gluon, 125 GeV, only after 0.37 fm | 1.011 -> 1 | 11.3 -> 11.4 | 0.970 -> 0.960 (+- 0.001) | 0.866 -> 0.823 (+- 0.003) |

- This confirms the numbers in sections 2 and 5, which come from the code of 2de9843 with the recoil replaced in memory (alpha_s(M_Z) = 0.1365, kappa = 1, no angular
  ordering, g -> q qbar on), in throwaway scripts that are not in git. rms imbalance of a dijet: 0.11 E, and 0.010 E with the seam.
- In the brick, the energy of all final partons is now that of the first one: 1.0000 instead of 1.07 (one generation) and 1.11 (all). See `brick_suite.md`.

**With Pythia's shower: how much depends on the place of the seam** (`tests/validate_fsr_veto_pp.py`, 5000 events per arm, same hard events; ratio of tau_0 = 0.6 fm to
0.1 fm for parton-level jets of 40 - 60 / 60 - 100 / 100 - 160 GeV; `results/pp_seam_comparison_recoil/`):

| MPI off | Before | Now |
|---|---|---|
| number of jets | 1.06 / 1.07 / 1.03 (+- 0.03 - 0.05) | 1.13 / 1.09 / 1.11 (+- 0.03 - 0.05) |
| multiplicity | 0.98 / 1.00 / 1.03 (+- 0.03) | 1.01 / 1.04 / 1.01 (+- 0.03) |
| mean mass | 0.94 / 1.02 / 1.00 (+- 0.02) | 0.99 / 1.02 / 0.97 (+- 0.03) |

- **The jet rate now depends more on tau_0,** about 11% instead of 5%. Between 0.37 and 0.6 fm it is 4 - 6%, as before (1 - 6%). With MPI: 1.10 / 1.12 / 1.06 now, 0.96 / 1.14 /
  1.04 before (+- 0.03 - 0.05); the multiplicity at 100 - 160 GeV is 1.11 +- 0.03 there (1.04 +- 0.02 before), the other bins agree with 1 within 4%.
- **It is the recoil, not a hole in the seam.** In single cascades (gluons of 60 and 125 GeV, quarks of 60 GeV) the new recoil raises the same ratio of the jet yield by 7, 8 and
  4%. With the *old* seam function and the new recoil it is the same (1.777 / 1.769, 1.448 / 1.450, 1.298 / 1.302, +- 0.01 - 0.02), and the N_0 of the first parton
  agrees to 0.2%.
- **The reason:** the two sides of the seam have different recoils. In Pythia, a dipole partner takes it up. In the shells, the hard process does, and the jet loses about
  1 / tau_f of momentum per emission. The earlier the shells take over, the more: up to ~ hbar c / tau_0, which is 2 GeV at 0.1 fm and 0.5 GeV at 0.37 fm. With the
  old recoil the error had the other sign (energy gained) and showed less in jet p_T.
- Binning the jets in sqrt(p_T^2 + m^2) removes only a small part (1.12 / 1.08 / 1.09): emissions outside the cone matter too.
- It is there in pp and in the medium alike, and does not exist without Pythia's shower.

**Not tested yet:** a hydro medium, hadron level, R_AA.
