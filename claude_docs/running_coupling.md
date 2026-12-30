# Running coupling

Implemented in every process, `coupling.py`. The medium's free parameter is `global_constants.ALPHA_MAX`. There is no option for a fixed coupling; the tests that need one replace the functions
of `coupling.py` (`tests/fixed_coupling.py`).

**`global_constants.ALPHA_S` chooses the running:** "two_loop", alpha_s(M_Z) = 0.118, the default and the baseline (user, 2026-12-23), or "one_loop", 0.1365. A config with `N0_KT_MIN: 0.5` and no
`ALPHA_S` is refused: add "one_loop" to repeat old results, as the brick suite does. **Sections 5 and 6 are at one loop.**

## 1. Motivation

Fits of a fixed coupling g to R_AA (until 2026-12-23) wanted a larger g for low energies than for high ones: CMS hadrons at 19 - 48 GeV 2.13 +- 0.09 and at 48 - 165 GeV 1.93 +- 0.18, ATLAS jets of
79 - 199 GeV 1.84 +- 0.06. In every hadron fit, the model's R_AA rises more slowly with p_T than the data's. A running coupling goes in the right direction: alpha_s is larger at the smaller scales of
lower-energy partons. It did not clearly change the disagreement (section 7).

## 2. Is it allowed?

Yes. GLV at first order in opacity and the elastic kernel are leading-order results, in which the scale of alpha_s is not fixed. Any
scale is consistent at that order; the differences are next-to-leading order. A running coupling is a choice of scale that resums
part of the higher orders (the logs of beta_0), not a derivation. With partons from 20 to 400 GeV these logs are large, so for a fit
over that range it is closer to a necessity for accuracy than an optional refinement. It brings prescriptions the model has not had
(sections 3 and 4), which are fixed on physics grounds before any fit, not tuned to data. It is standard in GLV-based models
(e.g. CUJET, DREENA; Peigne-Peshier, Zakharov for the choice of scales).

## 3. The scale of each vertex

One alpha_s(Q^2) everywhere, with thresholds at m_c and m_b: one loop from Pythia's alpha_s(M_Z) = 0.1365, as N_0 had already, or two loops from 0.118
(`ALPHA_S`). The choice applies to every vertex below, and to Pythia's final-state shower if it is on. ISR and MPI keep Pythia's own.

| Vertex | Coupling | Frozen |
|---|---|---|
| Emission, N_0 | alpha_s(k_perp^2) | no gluons below `N0_KT_MIN` = 0.5 GeV (two loops: 0.65) |
| Emission, N_1 | alpha_s of the k_perp that the gluon has at its emission: k, or k - q if it is scattered afterwards | below `N0_KT_MIN`, alpha_s = 1.6 (two loops: 1.25) |
| Exchanged gluon, both vertices, N_1 and elastic | alpha_ex^2(q^2), alpha_ex = min(alpha_s(q^2), ALPHA_MAX), q^2 = -t | at ALPHA_MAX |
| Debye mass | min(alpha_s((2 pi T)^2), ALPHA_MAX) | at ALPHA_MAX |

**N_1 has three powers of alpha_s, and k_perp is the scale of only part of one.** With H = k / k^2 (emission with k) and C = (k - q) / (k - q)^2 (emission with
k - q, then scattered), the leading term of the spectrum is

    alpha_ex^2(q^2) / (q^2 + mu^2)^2 * 2 [alpha_s((k - q)^2) C^2 - sqrt(alpha_s(k^2) alpha_s((k - q)^2)) C.H] (1 - cos((k - q)^2 z / (2 x E))).

- **The scale of C^2 is forced.** It is a gluon of N_0 at k - q, moved to k by an elastic scattering. Only with N_0's coupling at k - q and the elastic cross section
  at q does the scattering conserve the number of vacuum gluons: int d^2k [alpha_s((k - q)^2) C^2 - alpha_s(k^2) H^2] = 0. `TestNormalization` compares N_1 with
  N_0 times the elastic cross section, including these scales.
- **The interference is a choice:** an amplitude sqrt(alpha_s) for each emission.
- T2 - T4 contain only H: alpha_s(k^2).
- **The flow terms** of T1 and T2 contain d sigma / dq^2 for a general potential v(q) (arXiv:2406.14628), so the derivative also acts on alpha_ex^2. They are
  split between C^2 and C.H like the leading term; at a fixed coupling the two parts add up to the paper's formula (`test_split_by_vertex`).
- **T3 and T4 are a prescription.** They are derived from the poles of the Gyulassy-Wang potential. alpha_ex^2(q^2) multiplies the integrand and is not
  differentiated. They are sub-eikonal: without both, a first estimate moves ALPHA_MAX from 0.28 to 0.34 at the same loss of a 50 GeV gluon (T = 0.3 GeV).
- **k^2, not k^2 / (x (1 - x)):** the scale of N_0 and of Pythia's shower, and argued for by Zakharov (arXiv:1803.09087).
- **Elastic scattering:** the derivative of alpha_ex^2 adds -d ln(alpha_ex^2) / d ln(q^2) > 0 to the bracket of the skew a(q). The relation D_rest = M2 / 2 holds for
  any cross section of -t (HANDOFF section 3).
- **Debye mass:** 2 pi T is the scale of the thermal partons. If mu followed ALPHA_MAX without a limit, the loss would peak near ALPHA_MAX = 0.5 and then fall
  (estimate). For ALPHA_MAX < 0.32 the limit matters only above T = 0.5 GeV.
- **Not changed:** N_0, the seam (`formation.py`: formation times, no alpha_s), the pp reference, the cutoff Q^2 = Q_FACTOR (p.u) mu.
- All scales are invariants or transverse to the parton, so N_1 stays independent of rapidity.

## 4. Why ALPHA_MAX is the free parameter

- The normalization is not free: alpha_s(M_Z) fixes it, for N_0, in Pythia, and at large q^2 here. 0.1365 is the value of Pythia's tune to LEP, the world average is
  0.118; it is not a prediction from first principles, but it is not ours to fit either. A factor K on it would contradict it at large q^2.
- **0.118 at two loops is the principled choice** (user, 2026-12-23), independent of how the two compare with data: it is the measured alpha_s, while 0.1365 is an effective
  value that belongs to Pythia's shower and its tune. The form is Pythia's expansion in 1 / ln(Q^2 / Lambda^2), so that the two showers match if both are used.
- **Two loops need a higher infrared cutoff,** `N0_KT_MIN` >= 0.65 GeV, which `config.py` enforces. The pole is at 0.38 GeV instead of 0.33, and alpha_s = 4.9 at 0.5 GeV.
  Pythia's shower refuses 0.60 GeV and accepts 0.65. The cutoff is a second effect of this choice, not a detail: jets in pp depend strongly on it (`pp_comparison.md`).
- alpha_s at one loop diverges at 0.33 GeV and the exchanged gluon has q ~ mu ~ 0.5 - 1 GeV, so something has to replace it there: a factor K would need a freezing
  value besides. ALPHA_MAX is that value, and one parameter is enough. CUJET2.0 (arXiv:1402.2956) does the same and finds 0.23 - 0.30.
- **What it means.** ALPHA_MAX = 0.27 is reached at q = 4.7 GeV (0.23: 7.9, 0.30: 3.6, 0.35: 2.5, 0.40: 1.9 GeV). At two loops it is reached at 2.6 GeV (0.23: 4.0, 0.30: 2.1, 0.35: 1.6, 0.40: 1.3 GeV):
  a fitted value cannot be carried over from one loop. Most scatterings of a parton with 20 - 50 GeV see
  a constant coupling. ALPHA_MAX is therefore the effective strength of a soft scattering, and absorbs what the model lacks (recoiling centres, magnetic
  exchange, higher orders in opacity, interference between emitters). It is no measurement of the infrared limit of QCD.
- It has no equivalent in g: `config.py` refuses a config with `G`.

## 5. What it changes (one loop)

First order in opacity, gluon in a brick of 4 fm, no flow (`plasma_interaction.aniso_rad_dist`), against a fixed g = 2.118:

| | T = 0.2 GeV | T = 0.3 GeV |
|---|---|---|
| ALPHA_MAX with the same loss at 50 GeV | 0.256 | 0.277 |
| loss(20 GeV) / loss(200 GeV), relative to the fixed coupling | 1.81 | 1.84 |
| Power of the loss in ALPHA_MAX, at 0.16 / 0.22 / 0.28 / 0.34 (50 GeV) | 1.5 / 1.5 / 1.4 / 1.1 | 1.45 / 1.4 / 1.3 / 0.85 |

- **The energy dependence is mostly from the emission vertex**, which has no free parameter: a factor 1.67 - 1.74 alone, the exchange 1.20 - 1.28 alone (estimate).
- **More and softer gluons.** alpha_s(k_perp^2) is 0.62 - 0.32 at 1 - 3 GeV. See `brick_suite.md`.
- **ALPHA_MAX is less constrained than alpha_s was:** the loss went like alpha_s^2.5 (g^5), so the same data give about twice the relative error.
- **Elastic scattering is weaker** at the same energy loss: <p_perp^2> is 50 - 65% of that with g = 2 - 2.1, because the emission vertex pulls ALPHA_MAX down.

## 6. Uncertainties to quote, not to tune

**Why there are any.** N_1 and the elastic scattering are leading-order results. At that order nothing fixes the scales at which alpha_s is evaluated: k_perp^2 at the emission and q^2 at the exchange
are choices, and so is how the coupling is frozen where perturbation theory fails.

First estimates **at one loop** of the shift of ALPHA_MAX from 0.278, at the same loss of a 50 GeV gluon (T = 0.3 GeV), from a separate first-order calculation:

| Variation | ALPHA_MAX |
|---|---|
| scale of the exchange q^2 / 2 or 2 q^2 | 0.275 or 0.285 |
| a smooth instead of a sharp freezing | 0.299 |
| the emission vertex frozen at 0.7 or 1.0 GeV instead of 0.5 | 0.295 or 0.318 |

- **The freezing of the emission vertex is the largest,** and it changes the energy dependence of the loss too, so a new fit of ALPHA_MAX does not absorb it completely.
- The exchange matters little because most exchanges are soft enough to sit at ALPHA_MAX.
- `Q_FACTOR` is slightly less important than at a fixed coupling, because alpha_ex^2 falls towards the cutoff.

**To do:**
1. Repeat the estimates with two loops and 0.65 GeV. This needs no events.
2. A setting for the freezing scale of the emission. It is `N0_KT_MIN` now, which also ends N_0, so the two effects cannot be varied separately.
3. Refit ALPHA_MAX for the main variations. What then still changes in R_AA(p_T), and between hadrons and jets, is the uncertainty to quote.

## 7. Fits of `ALPHA_MAX`

**Default: 0.40,** from the preliminary fit with the present radiation (2026-12-25, code of 3ec2afb, shells only, two loops, `N0_SOFT`, `FRAME` "birth", `C1` 0.6, 10080 events;
`coupling_fit/output_shells_birth_c1_3ec2afb/` in the user's checkout, not in git). The hard scatterings still contained heavy quarks.

| Data (30-50% PbPb) | ALPHA_MAX | minus hadrons |
|---|---|---|
| CMS hadrons, 19 - 165 GeV | **0.403 +- 0.087** (data 0.078, simulation 0.039), chi^2/ndf = 2.7/11 | |
| 48 - 165 GeV alone | 0.27 +- 0.16 | |
| ATLAS jets R = 0.4, 79 - 199 GeV | 0.316 +- 0.030 | -0.087 +- 0.092 |
| CMS jets R = 0.4 / 0.6 / 1.0, 250 - 400 GeV | 0.266 +- 0.057 / 0.213 +- 0.048 (*) / 0.184 +- 0.052 (*) | -0.14 / -0.19 / -0.22 (+- 0.10) |
| ALICE charged jets R = 0.4 / 0.6, 30 - 120 GeV | 0.377 +- 0.089 / 0.462 +- 0.165 | -0.03 +- 0.12 / 0.06 +- 0.19 |

(*) Outside of the simulated couplings. The hadrons' value moves between 0.40 and 0.42 with the assumed correlation of the systematic errors. ATLAS jets and hadrons agree within 1 sigma, mostly because
the hadrons' error is large. As in all fits before, the ATLAS and CMS jets prefer smaller values than the hadrons.

- **Preliminary:** the simulation's share of the error is above the target (0.015), and `N0_KT_MIN` is not settled, on which R_AA may depend. The value belongs to this model only: not to Pythia's shower, nor to one loop.
- **What it means:** ALPHA_MAX = 0.40 is reached at q = 1.3 GeV.
- **Without transverse flow** (`jet.FLOW` "none", `subeikonal_terms_and_frames.md` section 5) the value is another one, probably lower, because partons radiate more. Not fitted yet. The configuration is
  `coupling_fit/ape_config_no_flow.yml`, the command is in `coupling_fit/README.md`.

*Earlier fits,* each with another version of the shower, so not comparable in detail:

| Fit | Hadrons | ATLAS jets |
|---|---|---|
| 22a6410 (12-24): as now, but other positions of the gluons and `FRAME` "current"; 14950 events | 0.468 +- 0.051 (above the simulated 0.28 - 0.46) | 0.310 +- 0.031 |
| c33e076 (12-23): with the virtuality ceiling and full kernels; 12770 events | 0.358 +- 0.084 | 0.253 +- 0.026 |
| the same, 1200 events: two loops / one loop | 0.348 +- 0.061 / 0.272 +- 0.039 | 0.233 +- 0.029 / 0.185 +- 0.021 |
| 96870f0 (12-23): one loop, with Pythia's shower; 4424 events | 0.266 +- 0.055 | 0.157 +- 0.015 |
