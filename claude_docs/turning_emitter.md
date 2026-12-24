# Radiation of a parton that turns

Elastic kicks and recoils turn a parton while it radiates. This document records how N_1 and N_0 follow it (`FRAME` "birth", "strategy 2", user, 2026-12-24), what
was rejected, which assumption about N_0 is not derived, and a calculation that could check it. Code: `plasma_interaction.LabShellAccumulator`.

## 1. The rule

**Radiation follows the emitter until it forms, and is fixed in the lab from then on.**

- **N_1** is evaluated in every step around the parton's direction in that step, with the step's flow, density, Debye mass and energy. It is then turned into cells that are
  fixed in the lab, around the direction at birth, *with its sign*. Destructive interference removes gluons in the direction where it occurs.
- **N_0** is the radiation of the hard scattering. It is held relative to the parton, also through turns by the recoil of earlier emissions. When a shell (k_perp, omega) has
  formed, c_1 tau_f after its clock started, it enters the same cells around the direction at that time. Its number is conserved exactly.
- **Windows.** Every cell has its own clock, the phase int k_perp(t)^2 / (2 omega) dt with k_perp relative to the turning parton, and is released whenever that
  crosses a multiple of 2 pi. The whole window contributes to the number and the momentum of each emission. c_1 only sets where the gluon appears.
- **Momentum of an N_1 gluon:** drawn within the cell from the signed sum of the window's steps at that very momentum, so the cells do not smear it.
- **Position of a gluon** (`emission_position.md`): where its own phase since its source reaches that of formation. Without turning, c_1 tau_f after the source, which lies between the opening of the window and the
  centre of its scattering centres. An N_0 gluon keeps the direction of the time when it formed.
- **Recoils applied late.** A step did not know of a recoil that is applied at a later release. An N_1 gluon that appears after such a recoil is turned with the parton.

For a parton that does not turn, all of this is identical to shells that move with the parton (tested to rounding: cells, windows, released, clipped and exit numbers).

`FRAME` "current" keeps everything relative to the parton and emits around its direction at the emission. It is kept for comparison. Until 2026-12-24 "birth" was the
name of something else: shells that move with the parton, but read as if they were around the birth axis. Old configs with "birth" now get the new meaning.

### Effect

- *Steady turn* of 0.4 rad in 4 fm (N_1 alone, no recoil, T = 0.3 GeV, flow 0.5 across, one parton with 400 times the rate). Mean k_y / omega of the gluons, +- 0.007:

  | E [GeV] | turn [rad] | "birth" | "current" |
  |---|---|---|---|
  | 100 | 0 | 0.146 | 0.153 |
  | 100 | towards the flow | 0.352 | 0.240 |
  | 100 | away from it | -0.072 | 0.051 |
  | 20 | 0 | 0.156 | 0.151 |
  | 20 | towards | 0.349 | 0.245 |
  | 20 | away | -0.053 | 0.050 |

  "current" puts the whole window around the direction at the emission, early in the window, while N_1 mostly comes from later in it. So it follows the turn only half as much.
- *Cascades* of a gluon in the 30-50% event (120 per energy, 10 and 40 GeV): number of partons, leading parton, energy within 0.4 rad, and number and energy of the first parton's N_1 agree
  with "current" within errors (2 - 25%). 25 - 40% more time per cascade.
- *First parton only* (175 per energy, 5, 20, 100 GeV): expected numbers agree. Draws rejected by kinematics: 0.65 +- 0.08 against 0.51 +- 0.06 at 5 GeV, 1.64 +- 0.13 against 1.42 +- 0.12
  at 20 GeV, equal at 100 GeV. No N_1 gluon was placed later than its release, and 1% of the N_1 draws found no allowed point.
- *Brick:* `brick_suite.md`.

### How far partons turn

First-generation gluons, 30-50% event, weighted with N_1, median / 90%. omega theta / k_perp is the size of the shift relative to the gluon's k_perp:

| E [GeV] | since birth | omega theta / k_perp |
|---|---|---|
| 5 | 13 / 32 deg | 0.39 / 1.0 |
| 10 | 11 / 31 | 0.40 / 1.1 |
| 20 | 12 / 30 | 0.49 / 1.3 |
| 50 | 9 / 26 | 0.34 / 1.1 |

### Rejected: emission in the step that it comes from ("step")

Drawing one step in proportion to what it added, and taking time and axis from it, gives exactly the distribution of a local rate. The window then sets nothing but the sign
of the sum. Drawing the location weighted with the scattering centres is the same distribution. The user rejected it: that the full window contributes to each
emission is the physics to keep.

### Fallback: strategy 1

As above, but N_0 is in the fixed cells around the birth axis from the start. It never follows the parton.

## 2. Why N_0 turns

Classical current, abelian emitter, one sudden turn after which the emitter goes straight. With kappa, kappa' the gluon's transverse momentum relative to the old and new direction,
a = kappa / kappa^2, b = kappa' / kappa'^2, Phi = kappa^2 t / (2 omega) the phase at the turn, and w = 1 - cos Phi:

    |a (1 - e^(i Phi)) + b e^(i Phi)|^2  =  (1 - w) b^2  +  w a^2  +  w (a - b)^2

(checked against the time integral of the amplitude, 7e-9.) What has not formed at the turn (w -> 0) is around the new direction, what has formed (w -> 1 on average) is around the
old one. Strategy 2 has the first two terms, with a step at c_1 tau_f in place of w. The third is the radiation caused by the kick itself.

Gluons within a third of the turning angle around either axis, over N_0 in the same cone. The phase is that of a gluon at the turning angle:

| phase at the turn | around the old axis | around the new axis |
|---|---|---|
| 0.01 - 0.3 | 0.02 | 1.00 |
| 1 | 0.03 | 0.98 |
| 10 | 0.15 | 1.04 |
| 100 | 1.30 | 1.05 |

**No double count with N_1, as far as we can see.** At fixed order N_0 is on the axis of the hard process, and the turn is in the diagrams of N_1 in which the emitter scatters:
they add radiation around the new axis and take N_0 away around the old one. Our N_1 has neither. It is the soft limit, in which the kick of the emitter shifts k_perp by x q -> 0,
and these terms cancel. So the turning of N_0 stands in for them, with the kicks that the emitter actually gets.

**What is missing:** the kick radiation w (a - b)^2. It is of order x^2 relative to N_1 for a hard emitter, but less suppressed when the emitter is itself soft.

## 3. Idea: check it with a narrow source (not started)

Section 2 is abelian and classical. In QCD the gluon also carries colour, and the emitter's colour turns with the exchange. Whether N_0 follows the emitter can be read off GLV itself:
**expand N = 1 in opacity at finite x, without flow, and without the broad-source approximation.**

*Why both.* At x -> 0 the emitter does not turn relative to the gluon. And a broad source averages over the direction of the hard parton, so terms around the old and new axis are
integrated against a flat distribution: the original axis is invisible, and moving N_0 between the two costs nothing. With a source that is narrow in p_perp, each axis shows.

*Steps:*
1. Static medium, one Gyulassy-Wang centre at distance z, hard source J(p) of width much smaller than x q. All single-Born and double-Born diagrams, emitter legs included, at finite x.
   Relevant transverse vectors: k (initial axis), k + x q (emitter scattered before the emission), k - (1 - x) q (gluon scattered), k - q (both).
2. *Limit 1:* broad source. It has to give the published N = 1 result at finite x. Papers to compare with: arXiv:1103.1074, 1109.5619, 1903.06170, 1804.07593.
   **We have not read them for this**; the vectors above are from memory and have to be rederived.
3. *Limit 2:* x -> 0 has to give the T1 of `radiation.py` at u = 0.
4. Collect the terms by axis. Compare those without scattering of the gluon with strategy 2 at first order in the opacity:

       int d^2q (rate of the emitter for q)  (1 - w) [ N_0(k + x q) - N_0(k) ] ,

   with their colour factors. For the abelian ones C_R is expected, for those with a scattered gluon C_A. The mixed terms are where the answer is not obvious.
5. Look at the size, as a function of x and phase, of: the difference between 1 - w and the step at c_1; the term w (a - b)^2; interference between emitter and gluon scattering.

*What it decides.* If the terms of point 4 have the colour factor of the emitter's elastic rate, strategy 2 is N_0 plus the emitter legs of N = 1, and only the step at c_1 is a model. If not, N_0
follows the emitter with another weight, or should stay on the hard axis with explicit emitter terms in N_1. *What it cannot decide:* several turns (higher orders).

**Strategy 3, a numerical check of the same:** keep N_0 on the hard axis and add the emitter-leg terms of point 4 to N_1. To first order in the opacity this has to agree with strategy 2.
It is not a candidate for production: its cancellations around the original axis need large numbers of both signs.

## 4. Notes on the window

**Varying density.** N = 1 is linear in the density, so scattering centres weigh with rho(z) and the sum over a window stays valid. Its sign is not guaranteed: at leading log a window
adds int rho (1 - cos a - a sin a) da over a = k_perp^2 z / (2 omega). It is positive for constant rho and for rho ~ 1/z, exactly zero for rho ~ 1/z^2 (the integrand is the derivative of
-(1 - cos a) / a), and can be negative for a steeper fall. Bjorken expansion, 1/z, is on the safe side. Negative windows first reduce N_0 in the cell and are then clipped and counted.

**Double count of the first scattering.** T1 with H = k / k^2 and C = (k - q) / (k - q)^2 contains two things, C^2 - H^2 and (H - C)^2.
- C^2 - H^2 moves gluons that the vacuum has already radiated. The first elastic kick of an N_0 gluon is the same process. This is a real double count, but only of one scattering. It is the
  known overlap (HANDOFF section 3), it is *not* fixed here, and it does not depend on `FRAME`.
- (H - C)^2 is new radiation. Nothing is counted twice. Placing it at the mean of the scattering centres lets single gluons scatter elastically for somewhat too long or too short (before 2026-12-24, at c_1 tau_f after the opening, nearly all for too long).
