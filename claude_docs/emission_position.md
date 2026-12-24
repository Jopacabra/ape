# Where gluons appear: c_1 = 0.6 and the source of N_1

A shower needs a point where each gluon starts to exist: from there on it is scattered and radiates. This document records the rule (user, 2026-12-24), where it comes from
and how secure it is. Code: `ShellAccumulator._source`, `_formation_time`, `_emission_time`, and `LabShellAccumulator._draw_vacuum`, `_phase_time`. Every number below that is not
marked otherwise comes from `tests/validate_emission_position.py` (~20 s).

## 1. The rule

    t  =  source + c_1 tau_f,        source = opened + s (centre - opened),        c_1 = 0.6,        tau_f = 2 omega / k_perp^2

- **opened:** when the window of the gluon's cell opened. For the first window, the creation of the parton.
- **centre:** mean time of the scatterings in that window, up to its release. Steps weigh with rho(T) (p.u / E) dt, the flux of scattering centres that the parton meets. A full window at constant
  density gives pi tau_f after the opening. Windows cut off by the exit, or entered late by the medium, need no special case.
- **s = N_1 / (N_0 + N_1)** in the cell, the same share as for the recoil (`recoil_schemes.md` section 7). s = 0 is pure vacuum radiation, s = 1 pure N_1, as in all windows after the first.
- **tau_f** is that of the gluon's own omega and k_perp. It is the time of the LPM phase, of the windows, of the freezing of N_0 and of the position: one formation time everywhere.
- With `FRAME` "birth", an N_0 gluon keeps the direction that the parton had c_1 tau_f after its clock started, also if s moves its position to later.

The number and the momentum of the gluons do not change: they come from the whole window.

**With Pythia's shower** (`SHOWER: True`), the same `jet.tauf.C1` sets the veto, the fill, and the positions of Pythia's kept emissions and of the shells' gluons (user, 2026-12-25). Until then the seam had its own
`FSR_TAUF_C1` = 1. Veto and fill have to agree, but nothing fixes the value at 1, and the seam asks what section 2 answers: how many gluons have formed by tau_0. With 0.6, Pythia keeps emissions up to
tau_f = tau_0 / 0.6. tau_f is that of the full splitting functions there, 2 E x (1 - x) / k_perp^2 (`formation.py`), for veto, fill and positions. The windows and N_1 keep the soft one: an inconsistency of combining Pythia's
shower with soft GLV. **The seam has not been validated with c_1 = 0.6:** the pp results in `tauf_vacuum_shower.md` and HANDOFF have c_1 = 1. Left for later, since shells only is the primary mode,
together with the question whether the seam should use the soft tau_f too (`tauf_vacuum_shower.md` section 7, point 4).

**Before** (2026-12-16 to 2026-12-24): c_1 = 1 after the opening for N_0 and N_1, with the tau_f of the seam also without a seam. At x = 1/2 its factor 1 - x put gluons twice as early as the clock of the windows
says.

## 2. N_0: where 0.6 comes from

**The weight.** The amplitude for a gluon to have been emitted by the time z after the creation of the parton is ~ e^(i Phi) - 1 with Phi = z / tau_f. In T1, a vacuum gluon is scattered at z with the
weight 1 - cos Phi of its phase. This is derived. It rises from 0 to its mean of 1, and goes on oscillating.

**The step.** A shower needs gluons that exist or do not. A step at c_1 replaces 1 - cos Phi. We ask that it forms the same *number* of gluons at every z. For a spectrum
dN / dln k_perp^2 ~ (k_perp^2)^nu this has one solution, for -2 < nu < 1:

    c_1(nu) = [Gamma(1 + nu) cos(pi nu / 2)]^(1 / nu),        c_1(0) = e^(-gamma_E) = 0.561

| nu | -1 | -0.75 | -0.5 | -0.4 | -0.2 | -0.1 | 0 | 0.25 | 0.5 |
|---|---|---|---|---|---|---|---|---|---|
| c_1 | 0.637 | 0.646 | 0.637 | 0.628 | 0.601 | 0.583 | 0.561 | 0.492 | 0.393 |

- N_0 has nu = 0 with a fixed coupling, and -0.1 to -0.4 with ours. The tail of N_1, 1 / k_perp^4 per d^2k_perp, has nu = -1.
- With the running coupling and the limits of N_0 themselves (0.65 or 1.5 GeV to omega, 3 to 40 GeV): 0.59 to 0.63 away from the edges, 0.69 at k_perp = omega / 2. In a corner, 0.83 (omega = 3 GeV, k_perp = 1.95 GeV,
  beyond omega / 2, from an exploratory calculation).
- The path on which the gluons can be scattered is the integral of their number over z, so it is right as well.

**No dependence on k_perp and omega.** At u = 0 and first order they enter the weight only through Phi. c_1 can depend on the shape of the spectrum alone, and hardly does. Finite x and masses would change tau_f, not c_1.

**Other values:**
- *1* is the phase of one radian, a convention. It forms ln(1 / 0.56) = 0.6 units of ln k_perp^2 too few.
- *pi / 2* is where 1 - cos first reaches its mean at one fixed k_perp. No step is right at a fixed k_perp, because the oscillation goes on.
- *pi* is the maximum of the interference, not the formation. By then GLV has allowed as much scattering as for a gluon that exists since birth: the integral of 1 - cos up to pi is pi.
- *Drawing the phase from e^(-Phi)* gives the same number for nu = 0, since its mean logarithm is -gamma_E. With the running coupling it is mostly 5 - 10% too high. It reads formation as a decay, which GLV does not say.

## 3. N_1: why it counts from its scattering centres

Second order in opacity says when a gluon made at a first centre z_1 is scattered at z_2. We take Gyulassy, Levai, Vitev, nucl-th/0006010, the general formula for dN^(n) (label `ndifdis` in its source, compared
2026-12-24), for n = 2, and average over the phase at the first centre, as a full window does. With C_2 = l / l^2, l = k - q_2, C_12 the same for k - q_1 - q_2, H = k / k^2 and Phi = l^2 (z_2 - z_1) / (2 omega), it is
exactly

    (1 - cos Phi) * 2 [C_12^2 - C_12.C_2]   +   cos Phi * 2 [C_12^2 - C_12.H]

- The first bracket is the N_1 gluon with momentum l, made by q_1 and then scattered by q_2. The second is a single emission with the total kick q_1 + q_2.
- **So a medium-induced gluon forms with the same weight as a vacuum gluon, but counted from z_1, not from the opening of the window.** The same c_1 applies.

Where the centres of a window are, for new radiation (H - C)^2 (1 - cos psi): on average at psi = pi exactly, in every full window at constant density, psi being the phase of l. With the full kernel, in the phase of k (100 GeV gluon,
T = 0.3 GeV, 4 fm, fixed coupling g = 2, no flow):

| Window | Share of N_1 | Centre of the window | Mean of N_1 (signed) | Mean of new radiation | New radiation before phase 1 |
|---|---|---|---|---|---|
| 1 | 0.28 | 3.14 | 4.64 | 3.73 | 5% |
| 2 | 0.14 | 3.14 | 3.37 | 3.22 | 15% |
| later | 0.13 | 3.14 | 3.24 | 3.17 | 16% |
| cut off by the exit | 0.46 | 2.08 | 2.82 | 2.18 | 21% |

With the old position, 85 - 95% of the new radiation of the full windows appeared before the scattering that made it. Path left to N_1 gluons in this brick, on average: 2.46 fm for c_1 = 1 after the opening, 1.52 fm
with the rule, 1.07 fm if every gluon started at its own scattering.

**Why the centre, and no sampling.** Drawing the position from what every step added, together with the momentum from the same steps, is the distribution of a local rate, up to the clipped negative parts. That was rejected
(`turning_emitter.md`, "step"): the window would set nothing but the sign. The signed contributions are not a probability either. The centre keeps the window. The spread that it drops is 1.14 tau_f for 1 - cos.

## 4. How secure is it?

| Part | Status |
|---|---|
| The weight 1 - cos of N_0, counted from birth | **derived**: first order in opacity, static centres, soft gluons, no flow |
| The weight 1 - cos of N_1, counted from its scattering centre | **derived**: second order, the same limits, averaged over the first phase. Checked algebraically to 1e-13 |
| Mean centre at pi for new radiation | **derived** for full windows and constant density, in the phase of l |
| c_1(nu) | **derived, given two choices**: that a step replaces the weight, and that it matches the number |
| A step | **choice**, forced by any shower of particles |
| Matching the number | **choice**. Weights that grow with k_perp shift nu up and c_1 down: 0.49 for nu = 0.25, 0.39 for 0.5 |
| One constant, 0.6 | **approximation** within 0.56 - 0.65; the edges of phase space reach 0.7 - 0.8 |
| Sharing the source with s | **prescription**, as for the recoil. It follows from the wish that N_0 and N_1 are on an equal footing. First order does not fix it |
| Centre instead of a distribution | **choice** to keep the window |
| tau_f = 2 omega / k_perp^2 | consistent with the soft limit of the spectra. Not valid for x near 1 (a quark can emit up to there) |

So 0.6 is a **matching coefficient, not a prediction**. GLV fixes it once the prescription is chosen, and neither data nor Pythia enter. To estimate the uncertainty, vary `C1` between 0.4 and 1.

**Known weaknesses:**
- *Window 1 and the exit.* The signed mean of N_1 is later than the centre (4.6 against 3.1, and 2.8 against 2.1), so N_1 gluons still start too early there. Over all windows, their path in the medium is
  1.4 times as long as if every gluon started at its own scattering; before the rule it was 2.3 times.
- *Flow and a density that varies* are only in the weights of the centre, not in the weight 1 - cos.
- *A daughter's own radiation* starts its clock at the same point. That it should is not derived: it needs the emission of two gluons.
- *A turned parton:* a cell can hold N_0 and N_1 whose clocks started at different times. Then N_0 takes its own clock, N_1 the opening of the cell's window, and the two positions differ a little.

## 5. Effect

- **Brick** (100 GeV gluon, 4 fm, T = 0.3 GeV, 210 events, old and new code): number and energy of the radiation do not change (`brick_suite.md`). Gluons moved to another k_perp shell by elastic scattering, per event:
  N_1 alone 3.63 -> 2.52; N_0 + N_1: vacuum gluons 2.37 -> 2.13, medium-induced ones 3.27 -> 2.84. The errors are about 0.1 - 0.2.
- **Cascades** of a gluon in the 30-50% event (45 s each, ~115 at 10 GeV, ~36 at 40 GeV): old and new code agree within errors.

  | E [GeV] | code | partons | leading parton / E | energy within 0.4 rad / E |
  |---|---|---|---|---|
  | 10 | old | 4.02 +- 0.11 | 0.393 +- 0.019 | 0.269 +- 0.028 |
  | 10 | new | 4.03 +- 0.11 | 0.396 +- 0.018 | 0.263 +- 0.029 |
  | 40 | old | 12.3 +- 0.6 | 0.270 +- 0.026 | 0.366 +- 0.041 |
  | 40 | new | 12.1 +- 0.6 | 0.278 +- 0.026 | 0.372 +- 0.042 |

  No gluon was placed later than its release inside the medium, and there were no errors in the log.
- **The double count of the first elastic kick** (HANDOFF section 3) comes from N_0 gluons. c_1 = 0.6 makes it larger, the share s smaller. It was not measured again. It is no argument for a later c_1.
- **R_AA is not measured, and `ALPHA_MAX` is not refitted.**
