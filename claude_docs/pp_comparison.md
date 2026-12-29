# pp at 5.02 TeV against data

Made 2026-12-23 on `claude/recoil-schemes`, with the energy-conserving recoil. Script: `tests/validate_pp_data.py`. Output: `results/pp_data_comparison/`.
It is a diagnostic, and nothing was tuned. The choice of shells only with 0.118 (user, 2026-12-23) was made on principle, not because of this comparison.

**The next section is close to the baseline: its arm "soft, 0.65 GeV" has the present vacuum shower** (`N0_SOFT`, two loops, daughters as full emitters; vacuum radiation does not depend on the positions of the
gluons). "Full kernel" arms have the splitting functions that are used with Pythia's shower. Everything after that section was made with the virtuality ceiling, which was removed on 2026-12-24, and is kept for the
arms with Pythia's shower. All results contain hard scatterings with heavy quarks, which are rejected since 2026-12-28, and Pythia's showers had five flavours, now three (`tauf_vacuum_shower.md` section 3). That also applies to the
showers of the plain Pythia arms, whose hard processes and MPI still have heavy quarks. Nothing was repeated since.

## Daughters as full emitters, and the infrared cutoff (2026-12-24)
Shells only, alpha_s(M_Z) = 0.118, code of f079006, 5,000 events per arm, the same hard scatterings and analysis as below. `N0_KT_MIN` = 0.65 GeV is the lowest value possible with
two loops, 1.0 and 1.5 are the arms `glv_118_kt1.0` and `glv_118_kt1.5`. Output: `results/pp_data_full_emitters/` (not in git), with the older arms copied in for comparison.
Model / data; the last columns are double ratios of jet spectra (CMS 250 - 500 GeV, ALICE charged jets 60 - 140 GeV), which do not depend on K.

| arm | K | hadrons / jets | D(z < 0.03) | D(0.05 - 0.16) | D(z > 0.2) | jets R = 1.0 / 0.2 | charged jets R = 0.6 / 0.2 |
|---|---|---|---|---|---|---|---|
| cutoff 0.65 GeV | 0.48 | 1.17 +- 0.07 | 1.92 +- 0.04 | 0.78 +- 0.01 | 1.11 +- 0.04 | 1.75 +- 0.14 | 1.15 +- 0.06 |
| cutoff 1.0 GeV | 0.66 | 1.51 +- 0.07 | 1.35 +- 0.03 | 0.84 +- 0.01 | 1.29 +- 0.03 | 1.29 +- 0.07 | 0.92 +- 0.04 |
| cutoff 1.5 GeV | 0.74 | 1.56 +- 0.07 | 1.15 +- 0.02 | 0.86 +- 0.01 | 1.36 +- 0.03 | 1.09 +- 0.06 | 0.91 +- 0.04 |
| with the ceiling, 0.65 GeV | 0.85 | 0.81 +- 0.04 | 1.18 +- 0.02 | 1.04 +- 0.01 | 0.95 +- 0.03 | 0.80 +- 0.03 | 0.86 +- 0.04 |
| Pythia, no ISR, MPI | 0.99 | 0.90 +- 0.04 | 1.03 +- 0.01 | 1.07 +- 0.01 | 0.95 +- 0.02 | 0.80 +- 0.02 | 0.88 +- 0.03 |
| Pythia | 1.39 | 0.78 +- 0.04 | 1.12 +- 0.01 | 1.07 +- 0.01 | 0.97 +- 0.03 | 1.00 +- 0.03 | 0.92 +- 0.04 |

1. **The cutoff is a large uncertainty.** Between 0.65 and 1.5 GeV the rate of R = 0.4 jets (K) changes by a factor 1.5 and D(z < 0.03) from 1.92 to 1.15. The shape of the R = 0.4 jet
   spectrum hardly changes.
2. **Too much energy at large angles.** The R = 1.0 to R = 0.2 ratio is 1.75 of the data at 0.65 GeV. The arm to compare with is Pythia without ISR and MPI, 0.80. It comes down with the cutoff, but
   stays above that at 1.5 GeV.
3. **No cutoff describes the fragmentation.** Every one has too few hadrons at z of 0.05 - 0.16 and too many at z > 0.2, the latter growing with the cutoff. Our reading, not tested: jets that
   radiate lose energy out of the cone, so those that pass a p_T cut are mostly the ones that did not.
4. High-pT hadrons are now 1.2 - 1.6 of the data relative to jets, because the jets lose energy and leading hadrons much less.
5. *Not separated:* a higher cutoff also hardens the fragmentation by itself. There is no run with the ceiling at 1.0 or 1.5 GeV.

**One generation against the cascade.** With `RAD_GENS: 1` (arms `glv_118_gen1`, `glv_118_gen1_kt1.5`) only the partons of the hard process radiate. N_0 is the same, there are no
daughters that radiate:

| arm | K | hadrons / jets | D(z < 0.03) | D(0.05 - 0.16) | D(z > 0.2) | jets R = 1.0 / 0.2 | charged jets R = 0.6 / 0.2 |
|---|---|---|---|---|---|---|---|
| one generation, 0.65 GeV | 0.88 | 0.83 +- 0.04 | 1.05 +- 0.02 | 1.07 +- 0.01 | 0.97 +- 0.03 | 0.78 +- 0.03 | 0.87 +- 0.04 |
| one generation, 1.5 GeV | 0.91 | 1.34 +- 0.06 | 0.92 +- 0.01 | 1.00 +- 0.01 | 1.19 +- 0.03 | 0.80 +- 0.03 | 0.86 +- 0.03 |

- The excess at large angles and the dependence of the jet rate on the cutoff come from the iteration: with one generation, K and the ratios of jet radii do not change between 0.65 and
  1.5 GeV within errors. Fragmentation still depends on the cutoff.
- One generation at 0.65 GeV is close to the data and to Pythia without ISR and MPI. **That is no reason to prefer it:** the emitted gluons do not radiate, so it is not a complete shower, and at
  1.5 GeV the agreement of the fragmentation is gone.

**N_0 in the soft limit** (`N0_SOFT`, arms `glv_118_soft`, `glv_118_soft_kt1.5`; `glv_118_no_gqq` only leaves out g -> q qbar), full cascade:

| arm | K | hadrons / jets | D(z < 0.03) | D(0.05 - 0.16) | D(z > 0.2) | jets R = 1.0 / 0.2 | charged jets R = 0.6 / 0.2 |
|---|---|---|---|---|---|---|---|
| full kernel, 0.65 GeV | 0.48 | 1.17 +- 0.07 | 1.92 +- 0.04 | 0.78 +- 0.01 | 1.11 +- 0.04 | 1.75 +- 0.14 | 1.15 +- 0.06 |
| the same without g -> q qbar | 0.55 | 0.91 +- 0.06 | 2.11 +- 0.04 | 0.81 +- 0.01 | 0.98 +- 0.04 | 1.69 +- 0.11 | 1.20 +- 0.06 |
| soft, 0.65 GeV | 0.43 | 0.65 +- 0.05 | 2.53 +- 0.05 | 0.81 +- 0.01 | 0.74 +- 0.03 | 2.99 +- 0.29 | 1.37 +- 0.07 |
| full kernel, 1.5 GeV | 0.74 | 1.56 +- 0.07 | 1.15 +- 0.02 | 0.86 +- 0.01 | 1.36 +- 0.03 | 1.09 +- 0.06 | 0.91 +- 0.04 |
| soft, 1.5 GeV | 0.71 | 1.23 +- 0.06 | 1.35 +- 0.02 | 0.92 +- 0.01 | 1.12 +- 0.03 | 1.13 +- 0.06 | 0.92 +- 0.04 |

- The soft form fragments more softly at both cutoffs. Part of it is the missing g -> q qbar, the larger part the kernel.
- The origin is probably the quarks, whose N_0 radiates 1.5 times the energy (90 instead of 59 GeV at 100 GeV). A cascade of a 100 GeV gluon hardly changes: 0.314 instead of 0.322 of its energy
  is outside 0.4 rad (errors 0.009). Not tested with quark jets alone.
- At 1.5 GeV the jet rate and the ratios of radii do not change within errors. The soft form makes the dependence on the cutoff stronger, not weaker.

**How to read all this** (user, 2026-12-24): the aim of the baseline is not to fit pp data, but to show what a minimal, understandable GLV cascade predicts. That two collinear gluons
should radiate at wide angles like one is coherence between emitters, which GLV does not contain. It can be layered on top later, once the baseline stands.

What follows for the medium: R_AA is relative to this pp reference, so it depends on the cutoff too. By how much is not known.

## Setup (with the ceiling, 2026-12-23)
- 5,000 hard events per arm (20,000 for plain Pythia), pT-hat 20 - 600 GeV, 20 hadronizations per event (one for plain Pythia), hadron level.
- Data: jets of ATLAS, CMS and ALICE (charged), charged hadrons of CMS, D(z) of ATLAS. The last two are from HEPData, in `tests/pp_data/`.
- One normalization K = model / data per arm, from the ATLAS jets of 79 - 400 GeV. Jet and hadron spectra are divided by it. D(z) has no free factor.
- **All K in this document are too large, by a common factor:** 1.21 for plain Pythia and 1.28 for the arms of ape, which leave out events with heavy quarks. They used Pythia's `sigmaGen`, which is wrong with the bias
  of pTHat (`production_analysis_notes.md`, "Cross section per run"; found 2026-12-29). Nothing else changes: the spectra are divided by K. Plain Pythia against the other arms changes by 6%. The script now uses the right cross section; the arms have not been run again.
- "0.1365" is the one-loop coupling of Pythia's shower. "0.118" is alpha_s(M_Z) = 0.118 at two loops, in the shells and in Pythia's final-state shower alike.
  In these runs it existed only inside the script. Since then it is the option `global_constants.ALPHA_S: "two_loop"`, which gives identical events (28 per arm
  compared). The shells-only arms and "no ISR, MPI" have neither ISR nor MPI.

**The 0.118 arms also have a higher infrared cutoff:** 0.65 GeV instead of 0.5, in N_0 and in Pythia's shower. This was forced, not chosen. At two loops
alpha_s is 4.9 at 0.5 GeV. Pythia reports a too low pTmin for 0.60 GeV and accepts 0.65. ape's hook rejects every event with that flag, so
`pythia.scattering` would loop forever (`config.py` now refuses such a cutoff). The arms "cutoff 0.65 GeV" show what the cutoff does alone.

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
3. **The one-loop coupling makes the shells fragment too softly**, with and without Pythia's shower: 45 - 65% too many soft hadrons in jets, 20 - 35% too few hard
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
