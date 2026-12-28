# Brick suite: how far the shower is from GLV

`tests/brick_suite.py` runs the production pipeline in a brick, switches on one effect at a time, and compares the gluons emitted by the first
parton with the analytic spectra (`tests/brick_reference.py`): N_1 (GLV, first order in opacity), N_0 (leading-order vacuum radiation), and
independent Gyulassy-Wang scatterings. Only complete calculations serve as a reference. From the second effect on, a departure is
expected; the question is whether its origin is understood.

The main table is from 2026-12-23: one loop, `ALPHA_MAX` = 0.27, full splitting functions without g -> q qbar, `FRAME` "current", c_1 = 1 (`results/brick_suite_recoil/`, not in git). Later changes were tested
one by one, below: they do not change the number and energy of what the first parton emits, except for the soft form of N_0, whose reference changes with it. 100 GeV gluon, T = 0.3 GeV, L = 4 fm unless noted.
Statistical errors are about 1% on numbers and 1 - 2% on energies.
The emitted gluon is the softer one in N_0 and N_1 (x < 1/2 for a gluon emitter), and g -> q qbar is off (`N0_GTOQQ: False`) in all arms.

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

- **Energy is conserved** in every arm with recoil: the final partons have 1.0000 of the initial energy, also with all generations.
- **Budget.** Emitted + rejected by kinematics is 9.58 +- 0.07 of 9.52 in vacuum, and 16.64 +- 0.09 of 17.17 in the medium, where the shell grid takes about 0.5. Dropping
  loses no probability.
- **Tolerance** (5% on totals, 10% per populated shell): elastic only passes, and so does N_1 with a fixed emitter and 12 x 8 points per shell. With the 3 x 2 points
  of production the totals agree within 5% in number, and two shells at k_perp = omega miss, as before.
- **The shell grid loses 6% of the gluons** with a running coupling (3% with a fixed one, whose radiation is harder and less near the edges in
  k_perp). It is an error of soft gluons, 3% in energy.
- **What the running changes in the analytic N_1:** 7.65 gluons with 37.8 GeV, against 4.18 with 33.4 GeV at g = 2. Nearly twice as many gluons for a similar energy:
  the emission vertex alpha_s(k_perp^2) is large at small k_perp.
- **No negative probability is left with N_0**, for quarks and gluons, and the number of generations and elastic scattering do not change what the first parton
  radiates, as before.

## The baseline: N_0 in the soft limit (`N0_SOFT`, 2026-12-24)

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
   Vacuum and medium-induced gluons compete for the energy of the parton, and what it cannot afford is rejected. In a 1 fm brick: 0.65 +- 0.06 of 0.82 gluons.
2. **Clipping without N_0** adds 13% of the energy at 1 fm and 10% at 4 fm (quark: 19%), somewhat more than with the fixed coupling (9%, 7%, 14%).
3. **Overlap of N_1 with elastic scattering** (HANDOFF section 3): elastic scattering moves 2.78 vacuum gluons per event to another k_perp shell, 36% of the number of
   N_1, and 0.68 in a 1 fm brick, 83%.
4. **Recoils released late** put 0.33 of 12.8 gluons per event in another k_perp shell relative to the emitter. With N_1 alone it is 0.13 of 7.2.
5. **FRAME "birth"** (`turning_emitter.md`, default since 2026-12-24; arm `n1_elastic` against `n1_elastic_current`, 600 events): number 7.25 +- 0.11 and 7.15 +- 0.10, energy 36.6 +- 0.8 and
   36.9 +- 0.8 GeV, clipped 0.12 and 0.14, gluons moved by elastic scattering 3.75 and 3.78 per event, energy conserved in both. Without elastic
   scattering and recoil the two are the same.
6. **Position of the gluons** (`emission_position.md`, 2026-12-24; 210 events each, old and new code). Number and energy do not change. N_1 gluons start later and are scattered less.
   | Arm | Gluons | Energy [GeV] | Moved by elastic scattering: vacuum, medium-induced | Moved by recoils released later |
   |---|---|---|---|---|
   | `n1_elastic`, old | 7.14 +- 0.18 | 35.0 +- 1.3 | -, 3.63 | 0.12 |
   | new | 7.12 +- 0.18 | 35.0 +- 1.3 | -, 2.52 | 0.05 |
   | `n0n1_elastic`, old | 13.17 +- 0.21 | 82.4 +- 0.9 | 2.37, 3.27 | 0.47 |
   | new | 12.95 +- 0.19 | 83.3 +- 1.0 | 2.13, 2.84 | 0.44 |

## Not covered yet

Flow, hard process and handover from Pythia, production settings (arms 4 to 7). In particular, the shared recoil of N_0 and N_1 differs from the recoil of either only with
flow, so no arm tests it (unit tests do). Only E = 100 GeV and T = 0.3 GeV: the energy dependence, which the running changes most, is only in the analytic result
(`running_coupling.md` section 5). The first parton is compared, not the radiation of its daughters: there is no analytic result for it.
