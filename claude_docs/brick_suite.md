# Brick suite: how far the shower is from GLV

`tests/brick_suite.py` runs the production pipeline in a brick, switches on one effect at a time, and compares the gluons emitted by the first
parton with the analytic spectra (`tests/brick_reference.py`): N_1 (GLV, first order in opacity), N_0 (leading-order vacuum radiation), and
independent Gyulassy-Wang scatterings. Only complete calculations serve as a reference. From the second effect on, a departure is
expected; the question is whether its origin is understood.

State 2026-12-22. 100 GeV gluon, T = 0.3 GeV, L = 4 fm, g = 2 unless noted. Statistical errors are about 1% on numbers and 1 - 2% on energies.
The emitted gluon is the softer one in N_0 and N_1 (x < 1/2 for a gluon emitter), and g -> q qbar is off (`N0_GTOQQ: False`) in all arms.

## Results

| Arm | Gluons / analytic | Energy / analytic | Origin of the departure |
|---|---|---|---|
| N_1, fixed emitter | 0.99 | 1.05 | negative N_1 is clipped (+2% number, +7% energy); shell grid (-3%, -2%) |
| N_1 with recoil | 0.97 | 0.97 | energy conservation |
| N_1 + elastic | 0.95 | 0.94 | none beyond the above |
| elastic only | - | - | none: <p_perp^2> 11.62 +- 0.17, analytic 11.63 GeV^2 |
| N_0 + N_1, fixed emitter | 0.84 (quark: 0.87) | 0.79 (0.82) | the virtuality ceiling |
| N_0 + N_1 with recoil | 0.73 (quark: 0.83) | 0.47 (0.60) | energy conservation: N_0 alone would radiate 1.4 E |

- **Tolerance** (5% on totals, 10% per populated shell): elastic only passes. N_1 with a fixed emitter passes on the totals and misses two shells at
  k_perp = omega (0.06 gluons together; for a quark one shell), where the 3 x 2 points per shell do not resolve the edge. With 12 x 8 points they
  are filled and the arm passes.
- **Budget.** Emitted + cut off by the ceiling + rejected by kinematics gives the analytic number: 9.58 +- 0.07 of 9.52 in vacuum. In the medium it is
  13.46 +- 0.08 of 13.70, and the shell grid accounts for 0.12 of the difference; the rest is 1.5 sigma.
- **No negative probability is left with N_0**, for quarks and gluons.
- **Number of generations and elastic scattering** do not change what the first parton radiates.

## Points for the physics

1. **Medium-induced radiation on top of vacuum radiation.** Medium minus vacuum of the first parton is less than N_1 (4.18 gluons, 33.4 GeV):
   | | Gluons | Energy [GeV] |
   |---|---|---|
   | fixed emitter | 3.42 +- 0.09 | 23.1 +- 1.5 |
   | with recoil | 2.74 +- 0.07 | 10.2 +- 0.6 |
   - *Recoil:* vacuum and medium-induced gluons compete for the energy of the parton, and what it cannot afford is rejected. First-order GLV has no
     such competition.
   - *Ceiling:* also with a fixed emitter a part is missing. Medium-induced emissions lower the ceiling of the parton (`q2_max`), which then
     cuts off more vacuum radiation: 1.97 gluons instead of 1.49 in vacuum. This is most of the difference. It follows from the choice that every
     release sets the limits (`tauf_vacuum_shower.md` section 4). **Open: whether an N_1 gluon should limit later N_0.**
   - *It does not go away in a thin brick:* 0.67 +- 0.09 of the gluons and 0.24 +- 0.13 of the energy at 1 fm, 0.61 +- 0.02 and 0.30 +- 0.02 at 4 fm (with
     elastic scattering). The vacuum radiation is there at any thickness.
2. **x > 1/2 for gluons (settled 2026-12-22).** N_1 went on to x = 1 before, N_0 did not. That part had 2% of the gluons and 17% of the energy of N_1, and nearly all
   negative probability that was left with N_0. Both now end at x = 1/2 (`tauf_vacuum_shower.md` section 3).
3. **Clipping without N_0** does not go away in a thin brick: it adds 9% of the energy at 1 fm and 7% at 4 fm (quark: 14%).
4. **Overlap of N_1 with elastic scattering** (HANDOFF section 3): elastic scattering moves 2.87 vacuum gluons per event to another k_perp shell, 69% of
   the number of N_1, and 0.80 in a 1 fm brick (131% of N_1 there). This counts all moves at full density and all omega, up and down, so it is an
   upper limit for the double count and not comparable with the 19% there. It becomes *more* important in thin bricks, since N_1 grows
   faster with L than the scattering.
5. **Recoils released late.** An emission turns its emitter, but gluons emitted later may already have been released around the old direction. Afterwards 0.14 of 4.0
   gluons per event are in another k_perp shell relative to the emitter. None in vacuum, where everything is released in order.
6. **FRAME "birth"** puts 10% fewer N_1 gluons into the lowest k_perp shell than "current", relative to the emitter. No effect on number and energy.
7. **Energy of the final partons:** N_0 conserves three-momentum, so it grows by 7% with one generation and by 10% with all.

## Not covered yet

Flow, hard process and handover from Pythia, production settings (arms 4 to 7). Only E = 100 GeV and T = 0.3 GeV. The first parton is compared, not the
radiation of its daughters: there is no analytic result for it.
