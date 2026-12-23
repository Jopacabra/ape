# pp at 5.02 TeV against data

Made 2026-12-23 on `claude/recoil-schemes`, with the energy-conserving recoil. Script: `tests/validate_pp_data.py`. Output: `results/pp_data_comparison/`.
It is a diagnostic, and nothing was tuned. The choice of shells only with 0.118 (user, 2026-12-23) was made on principle, not because of this comparison.

## Setup
- 5,000 hard events per arm (20,000 for plain Pythia), pT-hat 20 - 600 GeV, 20 hadronizations per event (one for plain Pythia), hadron level.
- Data: jets of ATLAS, CMS and ALICE (charged), charged hadrons of CMS, D(z) of ATLAS. The last two are from HEPData, in `tests/pp_data/`.
- One normalization K = model / data per arm, from the ATLAS jets of 79 - 400 GeV. Jet and hadron spectra are divided by it. D(z) has no free factor.
- "0.1365" is today's one-loop coupling. "0.118" is alpha_s(M_Z) = 0.118 at two loops, in the shells and in Pythia's final-state shower alike.
  In these runs it existed only inside the script. Since then it is the option `global_constants.ALPHA_S: "two_loop"`, which gives identical events (28 per arm
  compared). The shells-only arms and "no ISR, MPI" have neither ISR nor MPI.

**The 0.118 arms also have a higher infrared cutoff:** 0.65 GeV instead of 0.5, in N_0 and in Pythia's shower. This was forced, not chosen. At two loops
alpha_s is 4.9 at 0.5 GeV. Pythia reports a too low pTmin for 0.60 GeV and accepts 0.65. ape's hook rejects every event with that flag, so
`pythia.scattering` would loop forever. The arms "cutoff 0.65 GeV" show what the cutoff does alone.

## Results
Model / data, mean of the bins with equal weights. Statistical errors of the simulation only.

| arm | K | hadrons / jets, 24 - 165 GeV | D(z < 0.03) | D(z > 0.2) |
|---|---|---|---|---|
| Pythia | 1.39 | 0.78 +- 0.04 | 1.12 +- 0.01 | 0.97 +- 0.03 |
| Pythia, no ISR, MPI | 0.99 | 0.90 +- 0.04 | 1.03 +- 0.01 | 0.95 +- 0.02 |
| Pythia, hadronized by ape | 1.34 | 0.77 +- 0.04 | 1.12 +- 0.02 | 0.93 +- 0.03 |
| Pythia + shells, 0.1365 | 1.19 | 0.55 +- 0.04 | 1.63 +- 0.03 | 0.67 +- 0.03 |
| Pythia + shells, 0.1365, no ISR, MPI | 0.87 | 0.53 +- 0.03 | 1.49 +- 0.02 | 0.73 +- 0.02 |
| Pythia + shells, 0.1365, cutoff 0.65 GeV | 1.21 | 0.60 +- 0.03 | 1.47 +- 0.02 | 0.77 +- 0.03 |
| Pythia + shells, 0.118 | 1.32 | 0.79 +- 0.04 | 1.31 +- 0.02 | 0.88 +- 0.03 |
| shells only, 0.1365 | 0.74 | 0.57 +- 0.03 | 1.46 +- 0.03 | 0.80 +- 0.03 |
| shells only, 0.1365, cutoff 0.65 GeV | 0.77 | 0.78 +- 0.04 | 1.33 +- 0.02 | 0.88 +- 0.03 |
| shells only, 0.118 | 0.85 | 0.81 +- 0.04 | 1.18 +- 0.02 | 0.95 +- 0.03 |

1. **Jet spectra do not separate the arms** above about 80 GeV: all have the shape of the ATLAS data within its 10%. The fall above 500 GeV comes from the
   limit pT-hat < 600 GeV.
2. **Without ISR and MPI, jets below about 80 GeV are missing**, most at large R: 0.65 - 0.8 of the ALICE R = 0.6 data at 30 - 60 GeV, after K.
   Plain Pythia without ISR and MPI misses the same, so this is not the shells. The lowest ALICE bin (20 - 30 GeV) is low in every arm, because of pT-hat > 20 GeV.
3. **Today's coupling makes the shells fragment too softly**, with and without Pythia's shower: 45 - 65% too many soft hadrons in jets, 20 - 35% too few hard
   ones, and high-pT hadrons at 0.7 of plain Pythia's yield relative to jets.
4. **0.118 removes most of this.** Hadrons / jets is then the same as in plain Pythia. Shells only is closest to D(z): 18% too many soft hadrons.
5. **Coupling and cutoff share the effect.** For D(z), the cutoff alone gives about half of the change. For hadrons / jets it gives nearly all of it in shells only
   (0.57 to 0.78 of 0.81), but little in Pythia + shells (0.55 to 0.60 of 0.79). This difference is not explained.
6. **ape's hadronization is not the cause.** Pythia's own shower hadronized by ape gives the same as plain Pythia.

## Limits
- Hadrons / jets is 0.78 in plain Pythia too, so 1 is not the target to read off here. Not explained.
- Pythia's hadronization was tuned with its own shower, coupling and cutoff. Part of the misfit in D(z) can come from there; how much was not tested.
- Single bins of the hadron spectrum have errors of 10 - 20%. Differences between arms below about 0.06 in hadrons / jets mean nothing.
- About 3% of the events with ISR and MPI fail the hadronization and are dropped; none do without them.
- The controls and the summary table were added after a first look at the results. A first version weighted the bins with their errors, which favours bins that
  fluctuate down. It gave numbers lower by up to 0.05 and the same conclusions.
