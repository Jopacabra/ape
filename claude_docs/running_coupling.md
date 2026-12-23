# Running coupling

Status (2026-12-23): implemented in all processes, `coupling.py`, on `claude/running-coupling`. The medium's free parameter is
`global_constants.ALPHA_MAX`, which replaced the fixed coupling `G`. There is no option for a fixed coupling. The tests that need one replace the functions
of `coupling.py` (`tests/fixed_coupling.py`).

**`global_constants.ALPHA_S` chooses the running** (2026-12-23, on `claude/recoil-schemes`): "two_loop", alpha_s(M_Z) = 0.118, the default, or "one_loop", 0.1365.
The user chose "two_loop", with shells only (`SHOWER: False`) for the next production; see section 4. A config from before, with `N0_KT_MIN: 0.5` and no `ALPHA_S`, is refused:
add "one_loop" to repeat old results, as the brick suite does. The fits and numbers below are at one loop unless stated.

## 1. Motivation: the fits of a fixed coupling

Fit of 2026-12-23 (code of 36dfc9f, `FRAME` "current", no soft-parton limit, 9324 events, the same events for hadrons and jets;
`coupling_fit/output_jets_36dfc9f/`, see `tauf_hybrid_summary.md`, section 5, "Jets against hadrons"):

- CMS charged hadrons, 30-50%, 19 - 165 GeV: g = 2.118 +- 0.094 (alpha_s = 0.36).
  - 19 - 48 GeV alone: 2.126 +- 0.093. 48 - 165 GeV alone: 1.930 +- 0.181.
  - Low minus high: +0.20 +- 0.13 with the correlated data errors (from +0.17 +- 0.11 to +0.30 +- 0.10 for correlation lengths of
    the systematic errors from 0 to infinity). A hint, not established.
- Jets, R = 0.4: ATLAS (79 - 199 GeV) 1.844 +- 0.059, CMS (250 - 400 GeV) 1.754 +- 0.119, ALICE charged jets (30 - 120 GeV)
  1.992 +- 0.143. ATLAS minus hadrons: -0.27 +- 0.11 (~2.5 sigma). The jet data agree with each other (ATLAS - CMS 0.09 +- 0.13);
  ALICE lies between jets and hadrons, within ~1 sigma of both, because of its 17 - 23% systematic errors.
- In every hadron fit so far, the model's R_AA rises more slowly with p_T than the data's.

Reading: the data do not disagree with each other; one fixed g cannot describe low and high energies at once. Above ~50 GeV, high-p_T
hadrons and jets of all three experiments prefer g ~ 1.8 - 1.95; the low-p_T hadrons, which carry most of the weight of the hadron fit
(smallest errors), prefer ~2.1. At fixed g the model suppresses low-energy partons too little relative to high-energy ones. Since
-ln R_AA ~ g^5 here, a 10% difference in g means roughly 60% more -ln R_AA needed at the low end relative to the high end.

A running coupling does this in the right direction: alpha_s is larger at the smaller scales of lower-energy partons. How much is in section 5. Other
candidates, not exclusive: the missing medium response (CMS g falls with R: 1.75, 1.62, 1.55 at R = 0.4, 0.6, 1.0; restoring it would
raise the jets' g towards the hadrons), and collisional energy loss from recoiling (dynamical, HTL) centres.

## 2. Is it allowed?

Yes. GLV at first order in opacity and the elastic kernel are leading-order results, in which the scale of alpha_s is not fixed. Any
scale is consistent at that order; the differences are next-to-leading order. A running coupling is a choice of scale that resums
part of the higher orders (the logs of beta_0), not a derivation. With partons from 20 to 400 GeV these logs are large, so for a fit
over that range it is closer to a necessity for accuracy than an optional refinement. It brings prescriptions the model has not had
(sections 3 and 4), which are fixed on physics grounds before any fit, not tuned to the gap. It is standard in GLV-based models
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
  value that belongs to Pythia's shower and its tune. Without that shower there is no reason to keep it. The form is Pythia's expansion in 1 / ln(Q^2 / Lambda^2), so that
  the two showers still match if both are used.
- **Two loops need a higher infrared cutoff,** `N0_KT_MIN` >= 0.65 GeV, which `config.py` enforces. The pole is at 0.38 GeV instead of 0.33, and alpha_s = 4.9 at 0.5 GeV.
  Pythia's shower refuses 0.60 GeV and accepts 0.65, and ape's hook would then reject every event. The cutoff is a second effect of this choice, not a detail:
  in pp it makes about half of the change in D(z) (`pp_comparison.md`).
- alpha_s at one loop diverges at 0.33 GeV and the exchanged gluon has q ~ mu ~ 0.5 - 1 GeV, so something has to replace it there: a factor K would need a freezing
  value besides. ALPHA_MAX is that value, and one parameter is enough. CUJET2.0 (arXiv:1402.2956) does the same and finds 0.23 - 0.30.
- **What it means.** ALPHA_MAX = 0.27 is reached at q = 4.7 GeV (0.23: 7.9, 0.30: 3.6, 0.35: 2.5, 0.40: 1.9 GeV). At two loops it is reached at 2.6 GeV (0.23: 4.0, 0.30: 2.1, 0.35: 1.6, 0.40: 1.3 GeV):
  a fitted value cannot be carried over from one loop. Most scatterings of a parton with 20 - 50 GeV see
  a constant coupling. ALPHA_MAX is therefore the effective strength of a soft scattering, and absorbs what the model lacks (recoiling centres, magnetic
  exchange, higher orders in opacity, interference between emitters). It is no measurement of the infrared limit of QCD.
- It has no equivalent in g: `config.py` refuses a config with `G`.

## 5. What it changes

First order in opacity, gluon in a brick of 4 fm, no flow (`plasma_interaction.aniso_rad_dist`), against a fixed g = 2.118:

| | T = 0.2 GeV | T = 0.3 GeV |
|---|---|---|
| ALPHA_MAX with the same loss at 50 GeV | 0.256 | 0.277 |
| loss(20 GeV) / loss(200 GeV), relative to the fixed coupling | 1.81 | 1.84 |
| Power of the loss in ALPHA_MAX, at 0.16 / 0.22 / 0.28 / 0.34 (50 GeV) | 1.5 / 1.5 / 1.4 / 1.1 | 1.45 / 1.4 / 1.3 / 0.85 |

- **The energy dependence is mostly from the emission vertex**, which has no free parameter: a factor 1.67 - 1.74 alone, the exchange 1.20 - 1.28 alone (estimate).
- **More and softer gluons.** alpha_s(k_perp^2) is 0.62 - 0.32 at 1 - 3 GeV, not 0.25 - 0.4 as this note said before. See `brick_suite.md`.
- **ALPHA_MAX is less constrained than alpha_s was:** the loss went like alpha_s^2.5 (g^5), so the same data give about twice the relative error.
- **Elastic scattering is weaker** at the same energy loss: <p_perp^2> is 50 - 65% of that with g = 2 - 2.1, because the emission vertex pulls ALPHA_MAX down.
- **Time:** a medium event of the coupling fit takes 6.0 s instead of 4.4 s (20 hard events, 30-50% hydro). About half of it is 16% more partons to evolve, most of
  the rest the numerical integrals of `radiation.py`.

## 6. Uncertainties to quote, not to tune

First estimates of the shift of ALPHA_MAX from 0.278, at the same loss of a 50 GeV gluon (T = 0.3 GeV), from a separate first-order calculation:

- scale of the exchange q^2 / 2 and 2 q^2: 0.275 and 0.285;
- a smooth instead of a sharp freezing: 0.299;
- the emission vertex frozen at 0.7 and 1.0 GeV instead of 0.5: 0.295 and 0.318. **This is the largest one**, and it changes the energy dependence too;
- `Q_FACTOR`: slightly less important than at a fixed coupling, because alpha_ex^2 falls towards the cutoff.

## 7. Open

- **Default `ALPHA_MAX` = 0.36, from the fit for shells only with two loops** (2026-12-23, code of c33e076, `coupling_fit/output_shells_118/`, not in git). Preliminary:
  stopped by the user at 12770 events, before the target errors, until the open questions of the shower (`N0_KAPPA`, N_1 beyond the virtuality ceiling, `N0_KT_MIN`) are settled. The first two were on 2026-12-24: there is no ceiling any more, so the value has to be fitted again.
  - **CMS hadrons 19 - 165 GeV: 0.358 +- 0.084** (data 0.077, simulation 0.034), chi^2/ndf = 3.7/11. This is the value used. It lies just above the simulated couplings
    (0.16 - 0.34), so it is an extrapolation, and moves between 0.34 and 0.43 with the assumed correlation of the systematic errors.
  - Hadrons 48 - 165 GeV alone: 0.226 +- 0.100. The model's R_AA still rises more slowly with p_T than the data's.
  - Jets: ATLAS R = 0.4 0.253 +- 0.026; CMS R = 0.4, 0.6, 1.0 0.241 +- 0.057, 0.199 +- 0.052, 0.163 +- 0.055; ALICE charged-particle jets R = 0.4, 0.6 0.329 +- 0.095,
    0.432 +- 0.202 (outside).
  - ATLAS minus hadrons: -0.105 +- 0.088, 1.2 sigma. The error of the hadrons dominates it, so this is no proof of agreement.
  - Jet R_AA, model / data, at the hadrons' value (mean of the bins, simulation errors at this value): ATLAS 0.88 +- 0.01; CMS 0.91, 0.87, 0.85 (+- 0.015); ALICE 0.94, 1.13
    (+- 0.01).
  - The value belongs to this model only: not to Pythia's shower (`SHOWER: True`), nor to one loop. The brick suite keeps one loop and 0.27.
  - Sections 5 and 6 were not repeated with two loops.
- **One against two loops, shells only** (2026-12-23, the same 1200 hard events of both runs, `coupling_fit/compare.py`; `output_shells_one_loop/`, not in git).
  The one-loop run has its own cutoff `N0_KT_MIN` = 0.5 GeV, so this compares coupling and cutoff together.
  - ALPHA_MAX, two loops / one loop: hadrons 0.348 +- 0.061 (above the simulated couplings) / 0.272 +- 0.039; ATLAS jets R = 0.4 0.233 +- 0.029 / 0.185 +- 0.021.
  - ATLAS minus hadrons: -0.116 +- 0.068 / -0.086 +- 0.044, 1.7 and 2.0 sigma. ATLAS R_AA at the hadrons' value, model / data: 0.84 +- 0.03 / 0.81 +- 0.02 (simulation errors).
  - Both describe the hadrons. The coupling moves ALPHA_MAX, but does not clearly change the disagreement of hadrons and jets.
- **The running coupling does not clearly reduce the disagreement of hadrons and jets.** Fit of 2026-12-23 (`coupling_fit/output_alpha_max_96870f0/`, not in git), stopped by
  the user at 4424 events, far from the target errors: the question was answered, a precise value is not needed yet.
  - ALPHA_MAX: CMS hadrons 19 - 165 GeV 0.266 +- 0.055 (simulation 0.044), 48 - 165 GeV 0.154 +- 0.089; ATLAS jets R = 0.4 0.157 +- 0.015; CMS jets R = 0.4, 0.6, 1.0 0.152,
    0.110, 0.101 (+- 0.03); ALICE charged-particle jets R = 0.4, 0.6 0.215 +- 0.049, 0.253 +- 0.081.
  - Jet R_AA, model / data, at the coupling of the hadrons, fixed g (`output_jets_36dfc9f`) -> running, with the range from the error of the hadrons' coupling:
    ATLAS 0.76 [0.70, 0.82] -> 0.79 [0.73, 0.87]; CMS R = 0.4 0.78 -> 0.85, 0.6 0.73 -> 0.78, 1.0 0.74 -> 0.77; ALICE R = 0.4 0.83 -> 0.87, 0.6 0.98 -> 1.02. All move the right
    way, by less than the errors.
  - ATLAS minus hadrons: 1.9 sigma, 2.5 before. Most of that change is the larger simulation error of this shorter fit, not better agreement.
  - The hadron value still moved from 0.14 to 0.27 during the run. The surface describes the simulated ATLAS points poorly (chi2/ndf = 41.5/26).
- Next candidates for the disagreement: medium response, recoiling centres, and the interference that N_1 neglects (`coherence_and_angular_ordering.md`).
- A u = 0 option for hydro events (isotropic radiation) does not exist; the brick has `mode.BRICK.U`.
