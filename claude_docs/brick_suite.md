# Brick suite: how far the shower is from GLV

`tests/brick_suite.py` runs the production pipeline in a brick, switches on one effect at a time, and compares the gluons emitted by the first
parton with the analytic spectra (`tests/brick_reference.py`): N_1 (GLV, first order in opacity), N_0 (leading-order vacuum radiation), and
independent Gyulassy-Wang scatterings. Only complete calculations serve as a reference. From the second effect on, a departure is
expected; the question is whether its origin is understood.

State 2026-12-22. 100 GeV gluon, T = 0.3 GeV, L = 4 fm, g = 2 unless noted. Statistical errors are about 1% on numbers and 2% on energies.

## Results

| Arm | Gluons / analytic | Energy / analytic | Origin of the departure |
|---|---|---|---|
| N_1, fixed emitter | 0.99 | 1.11 | negative N_1 is clipped (+3% number, +14% energy); shell grid (-4%, -3%) |
| N_1 with recoil | 0.97 | 0.97 | energy conservation, for x > 1/2; it hides the clipping |
| N_1 + elastic | 0.96 | 0.97 | none beyond the above |
| elastic only | - | - | none: <p_perp^2> 11.62 +- 0.17, analytic 11.63 GeV^2 |
| N_0 + N_1, fixed emitter | 0.70 | 0.65 | the ceiling, and g -> q qbar ending the emitter |
| N_0 + N_1 with recoil | 0.62 | 0.41 | energy conservation: N_0 alone would radiate 1.4 E |

- **Tolerance** (5% on totals, 10% per populated shell): elastic only passes. N_1 with a fixed emitter passes on the total and misses two shells at
  k_perp = omega (0.05 gluons together), where the 3 x 2 points per shell do not resolve the edge. With 12 x 8 points they are
  filled and the arm passes.
- **Budget.** In events without g -> q qbar, emitted + cut off by the ceiling + rejected by kinematics gives the analytic number within 2.5
  sigma for a fixed emitter and for quarks. For gluons with recoil it is 0.35 - 0.5 higher. It includes rejected g -> q qbar, 0.3 - 0.4 per event
  (N_0 has 0.61), so nothing else seems to be missing.
- **Number of generations and elastic scattering** do not change what the first parton radiates.

## Points for the physics

1. **Medium-induced radiation on top of vacuum radiation.** Medium minus vacuum of the first parton is 2.53 +- 0.11 gluons with 14.6 +- 1.0 GeV, where
   N_1 has 4.29 with 40.2 GeV. With a fixed emitter it is 3.63 +- 0.14 with 34.9 +- 2.0 GeV. So the loss comes mostly
   from recoil: vacuum radiation takes about half of the parton's energy, and the medium-induced gluons compete with it for the rest (N_1 uses the parton's
   current energy, and what it cannot afford is rejected). GLV at first order has no such competition. Thinner brick (1 fm): 0.82 +- 0.14 of the number,
   0.62 +- 0.17 of the energy, against 0.59 +- 0.03 and 0.36 +- 0.02 at 4 fm.
2. **g -> g g above x = 1/2.** N_0 counts the softer gluon and ends at E / 2, N_1 goes on to E. That part of N_1 is 0.10 of 4.29 gluons, but 6.8 of 40.1 GeV
   (17%). In the shower with N_0 it is 0.05 gluons with 2.9 GeV, 8 - 10% of the medium-induced energy. **Open: whether N_1 has to end at E / 2 too.** It also
   holds nearly all negative probability that is left with N_0.
3. **Clipping without N_0** does not go away in a thin brick: it adds 17% of the energy at 1 fm and 14% at 4 fm. With N_0 it is negligible.
4. **Overlap of N_1 with elastic scattering** (HANDOFF section 3): elastic scattering moves 2.36 vacuum gluons per event to another k_perp shell, 55% of
   the number of N_1, and 0.68 in a 1 fm brick (110% of N_1 there). This counts all moves at full density and all omega, up and down, so it is an
   upper limit for the double count and not comparable with the 19% there. It becomes *more* important in thin bricks, since N_1 grows
   faster with L than the scattering.
5. **Recoils released late.** An emission turns its emitter, but gluons emitted later may already have been released around the old direction. Afterwards 0.2 of 4.1
   gluons per event are in another k_perp shell relative to the emitter. None in vacuum, where everything is released in order.
6. **FRAME "birth"** puts 10% fewer N_1 gluons into the lowest k_perp shell than "current", relative to the emitter. No effect on number and energy.
7. **Energy of the final partons:** N_0 conserves three-momentum, so it grows by 7% with one generation and by 11% with all.

## Not covered yet

Flow, hard process and handover from Pythia, production settings (arms 4 to 7). Only E = 100 GeV and T = 0.3 GeV. The first parton is compared, not the
radiation of its daughters: there is no analytic result for it.
