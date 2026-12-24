# Brick suite: how far the shower is from GLV

`tests/brick_suite.py` runs the production pipeline in a brick, switches on one effect at a time, and compares the gluons emitted by the first
parton with the analytic spectra (`tests/brick_reference.py`): N_1 (GLV, first order in opacity), N_0 (leading-order vacuum radiation), and
independent Gyulassy-Wang scatterings. Only complete calculations serve as a reference. From the second effect on, a departure is
expected; the question is whether its origin is understood.

State 2026-12-23, with the recoil that conserves energy for N_0 and N_1 (`recoil_schemes.md`) and the running coupling (`running_coupling.md`) in the shower and in the
references. 100 GeV gluon, T = 0.3 GeV, L = 4 fm, ALPHA_MAX = 0.27 unless noted; results in `results/brick_suite_recoil/`. Later sections have the results with
the old recoil and with the fixed coupling g = 2. Statistical errors are about 1% on numbers and 1 - 2% on energies.
The emitted gluon is the softer one in N_0 and N_1 (x < 1/2 for a gluon emitter), and g -> q qbar is off (`N0_GTOQQ: False`) in all arms.
The virtuality ceiling of daughters, removed on 2026-12-24 (`tauf_vacuum_shower.md` section 4), did not affect the first parton, which is what is compared here.

## Results

| Arm | Gluons / analytic | Energy / analytic | Origin of the departure |
|---|---|---|---|
| N_1, fixed emitter | 0.96 | 1.07 | negative N_1 is clipped (+2% number, +10% energy); shell grid (-6%, -3%) |
| the same with 12 x 8 points per shell | 0.98 | 1.08 | clipping; the grid is resolved |
| N_1 with recoil | 0.95 | 1.00 | energy conservation, clipping and grid |
| N_1 + elastic | 0.95 | 0.99 | none beyond the above |
| elastic only | - | - | none: <p_perp^2> 7.61 +- 0.12 (exact), 7.57 +- 0.12 (first order), analytic 7.57 GeV^2 |
| N_0 + N_1, fixed emitter | 0.97 (quark: 0.97) | 0.99 (0.97) | shell grid |
| N_0 + N_1 with recoil | 0.75 (quark: 0.86) | 0.46 (0.63) | energy conservation: N_0 alone would radiate 1.4 E |

- **Energy is conserved** in every arm with recoil: the final partons have 1.0000 of the initial energy, also with all generations. The energy that N_0 used to add is
  gone, so the parton can afford less: 0.75 of the gluons instead of 0.78, 0.46 of the energy instead of 0.50.
- **Budget.** Emitted + rejected by kinematics is 9.58 +- 0.07 of 9.52 in vacuum, and 16.64 +- 0.09 of 17.17 in the medium, where the shell grid takes about 0.5. Dropping
  loses no probability.
- **Tolerance** (5% on totals, 10% per populated shell): elastic only passes, and so does N_1 with a fixed emitter and 12 x 8 points per shell. With the 3 x 2 points
  of production the totals agree within 5% in number, and two shells at k_perp = omega miss, as before.
- **The shell grid matters more than with the fixed coupling:** -6% of the gluons instead of -3%, because the radiation is softer and more of it is near the edges in
  k_perp. It is an error of soft gluons, 3% in energy.
- **What the running changes in the analytic N_1:** 7.65 gluons with 37.8 GeV, against 4.18 with 33.4 GeV at g = 2. Nearly twice as many gluons for a similar energy:
  the emission vertex alpha_s(k_perp^2) is large at small k_perp.
- **No negative probability is left with N_0**, for quarks and gluons, and the number of generations and elastic scattering do not change what the first parton
  radiates, as before.

## N_0 in the soft limit (`N0_SOFT`, 2026-12-24)

Fixed emitter, same settings, `results/brick_suite_soft/` (not in git). N_0 and N_1 are then the same approximation.

| Arm | Gluons / analytic | Energy / analytic | In vacuum: gluons (analytic) |
|---|---|---|---|
| N_0 + N_1, both soft | 0.977 +- 0.005 | 0.989 +- 0.008 | 10.09 +- 0.07 (10.12) |
| the same, quark | 0.967 +- 0.008 | 0.974 +- 0.012 | 5.44 +- 0.05 (5.43) |

With the shared lower limit of k_perp (2026-12-24, 1000 events, `results/brick_suite_shared_limit/`): 0.974 +- 0.007 and 0.949 +- 0.011 of the gluons. The expected numbers do not change at this
temperature, so the difference is statistical.

The totals pass. The same two shells at k_perp = omega miss as with the full kernel, by the same amount: the shell grid. No negative probability is left.

## Points for the physics

1. **Medium-induced radiation on top of vacuum radiation.** Medium minus vacuum of the first parton, N_1 being 7.65 gluons and 37.8 GeV:
   | | Gluons | Energy [GeV] |
   |---|---|---|
   | fixed emitter | 7.13 +- 0.12 | 36.4 +- 2.0 |
   | with recoil | 5.59 +- 0.08 | 12.9 +- 0.5 |
   | with the old recoil of N_0 | 5.85 +- 0.08 | 14.0 +- 0.6 |
   Vacuum and medium-induced gluons compete for the energy of the parton, and what it cannot afford is rejected. In a 1 fm brick: 0.65 +- 0.06 of 0.82 gluons.
2. **Clipping without N_0** adds 13% of the energy at 1 fm and 10% at 4 fm (quark: 19%), somewhat more than with the fixed coupling (9%, 7%, 14%).
3. **Overlap of N_1 with elastic scattering** (HANDOFF section 3): elastic scattering moves 2.78 vacuum gluons per event to another k_perp shell, 36% of the number of
   N_1, and 0.68 in a 1 fm brick, 83%.
4. **Recoils released late** put 0.33 of 12.8 gluons per event in another k_perp shell relative to the emitter (0.27 before). With N_1 alone it is 0.13 of 7.2 (0.28
   before): emissions released together are now applied in order of their own emission time.
5. **FRAME "birth"** (`turning_emitter.md`, default since 2026-12-24; arm `n1_elastic` against `n1_elastic_current`, 600 events): number 7.25 +- 0.11 and 7.15 +- 0.10, energy 36.6 +- 0.8 and
   36.9 +- 0.8 GeV, clipped 0.12 and 0.14, gluons moved by elastic scattering 3.75 and 3.78 per event, energy conserved in both. All other arms are from before, with "current". Without elastic
   scattering and recoil the two are the same. The arm `n1_elastic_birth` was the older "birth", with another meaning, and is removed.
6. **Position of the gluons** (`emission_position.md`, 2026-12-24; 210 events each, old and new code). Number and energy do not change. N_1 gluons start later and are scattered less. All other results on this page have the old position.
   | Arm | Gluons | Energy [GeV] | Moved by elastic scattering: vacuum, medium-induced | Moved by recoils released later |
   |---|---|---|---|---|
   | `n1_elastic`, old | 7.14 +- 0.18 | 35.0 +- 1.3 | -, 3.63 | 0.12 |
   | new | 7.12 +- 0.18 | 35.0 +- 1.3 | -, 2.52 | 0.05 |
   | `n0n1_elastic`, old | 13.17 +- 0.21 | 82.4 +- 0.9 | 2.37, 3.27 | 0.47 |
   | new | 12.95 +- 0.19 | 83.3 +- 1.0 | 2.13, 2.84 | 0.44 |
7. **Energy of the final partons:** conserved (settled 2026-12-23). Before, N_0 conserved three-momentum, and it grew by 7% with one generation and by 11% with all.

## Not covered yet

Flow, hard process and handover from Pythia, production settings (arms 4 to 7). In particular, the shared recoil of N_0 and N_1 differs from the recoil of either only with
flow, so no arm tests it (unit tests do). Only E = 100 GeV and T = 0.3 GeV: the energy dependence, which the running changes most, is only in the analytic result
(`running_coupling.md` section 5). The first parton is compared, not the radiation of its daughters: there is no analytic result for it.

## Before: N_0 with conserved three-momentum, running coupling (2026-12-23)

`results/brick_suite_running/`. N_1 alone and all arms with a fixed emitter are the same as above within errors.

| Arm | Gluons / analytic | Energy / analytic | Final partons / E |
|---|---|---|---|
| N_0 + N_1 with recoil | 0.78 (quark: 0.87) | 0.50 (0.65) | 1.07 (1.03) |
| the same, all generations | 0.78 | 0.50 | 1.11 |

Budget in the medium: 16.76 +- 0.09 of 17.17. Overlap with elastic scattering: 2.90 vacuum gluons per event (38%), 0.72 in a 1 fm brick (88%).

## Before: fixed coupling g = 2 (state 2026-12-22)

| Arm | Gluons / analytic | Energy / analytic | Origin of the departure |
|---|---|---|---|
| N_1, fixed emitter | 0.99 | 1.05 | negative N_1 is clipped (+2% number, +7% energy); shell grid (-3%, -2%) |
| N_1 with recoil | 0.97 | 0.97 | energy conservation |
| N_1 + elastic | 0.95 | 0.94 | none beyond the above |
| elastic only | - | - | none: <p_perp^2> 11.62 +- 0.17, analytic 11.63 GeV^2 |
| N_0 + N_1, fixed emitter | 0.98 (quark: 0.98) | 0.98 (0.98) | none beyond the shell grid (-1%) |
| N_0 + N_1 with recoil | 0.76 (quark: 0.86) | 0.49 (0.65) | energy conservation: N_0 alone would radiate 1.4 E |

- **Tolerance** (5% on totals, 10% per populated shell): elastic only passes. N_1 with a fixed emitter passes on the totals and misses two shells at
  k_perp = omega (0.06 gluons together; for a quark one shell), where the 3 x 2 points per shell do not resolve the edge. With 12 x 8 points they
  are filled and the arm passes. N_0 + N_1 with a fixed emitter is judged in the same way: the totals pass, and the same two shells miss (for a quark
  one, also at k_perp = omega).
- **Budget.** Emitted + rejected by kinematics gives the analytic number: 9.58 +- 0.07 of 9.52 in vacuum. In the medium it is
  13.40 +- 0.08 of 13.70, and the shell grid accounts for 0.12 of the difference; the rest is 2 sigma.
- **No negative probability is left with N_0**, for quarks and gluons.
- **Number of generations and elastic scattering** do not change what the first parton radiates.

**Points for the physics**

1. **Medium-induced radiation on top of vacuum radiation.** Medium minus vacuum of the first parton is N_1 (4.18 gluons, 33.4 GeV) with a
   fixed emitter, within 2 sigma and up to the shell grid (0.12 gluons). With recoil it is less:
   | | Gluons | Energy [GeV] |
   |---|---|---|
   | fixed emitter | 3.88 +- 0.11 | 30.1 +- 2.0 |
   | with recoil | 2.98 +- 0.08 | 10.9 +- 0.6 |
   - *Recoil:* vacuum and medium-induced gluons compete for the energy of the parton, and what it cannot afford is rejected. First-order GLV has no
     such competition.
   - *Settled 2026-12-22:* emissions also lowered the parton's own ceiling, which cut off vacuum radiation, and more of it in the medium. With a fixed emitter
     only 3.42 gluons were left.
   - *It does not go away in a thin brick:* 0.78 +- 0.10 of the gluons and 0.38 +- 0.13 of the energy at 1 fm, 0.69 +- 0.02 and 0.32 +- 0.02 at 4 fm (with
     elastic scattering). The vacuum radiation is there at any thickness.
2. **x > 1/2 for gluons (settled 2026-12-22).** N_1 went on to x = 1 before, N_0 did not. That part had 2% of the gluons and 17% of the energy of N_1, and nearly all
   negative probability that was left with N_0. Both now end at x = 1/2 (`tauf_vacuum_shower.md` section 3).
3. **Clipping without N_0** does not go away in a thin brick: it adds 9% of the energy at 1 fm and 7% at 4 fm (quark: 14%).
4. **Overlap of N_1 with elastic scattering** (HANDOFF section 3): elastic scattering moves 3.20 vacuum gluons per event to another k_perp shell, 76% of
   the number of N_1, and 0.83 in a 1 fm brick (137% of N_1 there). This counts all moves at full density and all omega, up and down, so it is an
   upper limit for the double count and not comparable with the 19% there. It becomes *more* important in thin bricks, since N_1 grows
   faster with L than the scattering.
5. **Recoils released late.** An emission turns its emitter, but gluons emitted later may already have been released around the old direction. Afterwards 0.14 of 4.0
   gluons per event are in another k_perp shell relative to the emitter. None in vacuum, where everything is released in order.
6. **FRAME "birth"** (the older one, until 2026-12-24) puts 10% fewer N_1 gluons into the lowest k_perp shell than "current", relative to the emitter. No effect on number and energy.
7. **Energy of the final partons:** N_0 conserves three-momentum, so it grows by 7% with one generation and by 11% with all.
