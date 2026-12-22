# Running coupling: motivation and design notes

Status (2026-12-23): planned, nothing implemented. The model uses one fixed in-medium coupling g (`global_constants.G`), fitted by
`coupling_fit/`. This note records why a running coupling is wanted, what in the formalism allows it, and what has to be decided
before it is built. The numbers of section 1 are fits; those of section 4 are rough estimates, not computed.

## 1. Motivation: the coupling fit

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

A running coupling does this in the right direction: alpha_s is larger at the smaller scales of lower-energy partons. Rough size, with
alpha_s at Q^2 ~ 3 E mu: it falls by about a third between E = 20 and 200 GeV, g by ~15%, which is the size of the gap. Other
candidates, not exclusive: the missing medium response (CMS g falls with R: 1.75, 1.62, 1.55 at R = 0.4, 0.6, 1.0; restoring it would
raise the jets' g towards the hadrons), and collisional energy loss from recoiling (dynamical, HTL) centres. An HTL potential with
static centres changes the energy dependence only through the log of the q-integral, estimated at ~0.03 in g: too small.

## 2. Is it allowed?

Yes. GLV at first order in opacity and the elastic kernel are leading-order results, in which the scale of alpha_s is not fixed. Any
scale is consistent at that order; the differences are next-to-leading order. A running coupling is a choice of scale that resums
part of the higher orders (the logs of beta_0), not a derivation. With partons from 20 to 400 GeV these logs are large, so for a fit
over that range it is closer to a necessity for accuracy than an optional refinement. It brings prescriptions the model has not had
(section 3); they are to be fixed on physics grounds before any fit, not tuned to the gap. It is standard in GLV-based models
(e.g. CUJET, DREENA; Peigne-Peshier, Zakharov for the choice of scales).

## 3. Where g enters now, and what each would become

The fitted g stands for all of these at once, a scale average that differs between a 20 GeV parton and a 300 GeV jet:

1. Emission vertex of N_1: C_R g^2 (`plasma_interaction.py`, the normalization of the spectrum). Candidate: alpha_s(k_perp^2).
2. The two vertices of the scattering: through the rate, rho g^4 = 8 pi mu^2 / lambda. Candidate: alpha_s(q^2) at both, inside the
   q-integral. The rate then no longer factors into L / lambda times a fixed shape of the potential.
3. Debye mass: mu = g T sqrt(1 + N_f / 6). Candidate: a thermal coupling at ~2 pi T (e.g. from lattice), not the vacuum alpha_s(q^2):
   below ~2 pi T the running is thermal, and the screened propagator already holds the medium's polarization.
4. The cutoff Q^2 = Q_FACTOR E mu, through mu. With alpha_s(q^2), transfers near Q get the smaller coupling, so results should depend
   less on Q_FACTOR.

The vacuum radiation already runs: `vacuum_shower.py` gives N_0 alpha_s(k_perp^2), one-loop from Pythia's alpha_s(M_Z) = 0.1365 with
thresholds at m_c and m_b. N_1 in the same shells uses fixed g^2 at its vertex. In the soft limit N_1 is N_0 times a medium factor, so
alpha_s(k_perp^2) at the N_1 vertex removes an inconsistency between the two rather than adding an ingredient. For the gluons that
matter (k_perp ~ 1 - 3 GeV) alpha_s(k_perp^2) ~ 0.25 - 0.4, close to the fitted 0.36.

## 4. What has to be decided

- **Scale at each vertex** (section 3), and whether a factor on it (e.g. Q^2 -> c Q^2) is varied as an uncertainty, as `N0_KAPPA` is.
- **The infrared.** q ~ mu ~ 0.5 - 1 GeV and k_perp down to `MU_FLOOR` = 0.15 GeV are close to Lambda_QCD: a freezing prescription is
  needed (a maximum alpha_max, or an effective coupling). Low-p_T results are sensitive to it, which is where the fit pulls. The fitted
  parameter moves from g to alpha_max or a scale factor: still one number, but the p_T dependence becomes a prediction that the data test.
- **What the fit fits.** With N_0 tied to Pythia's alpha_s(M_Z), the medium parameter would enter the scattering and mu only, or the
  freezing value. To be decided with the coupling fit's design.

## 5. Constraints of this model

- **Radiation and elastic scattering run together.** They share the medium (rho g^4 = 8 pi mu^2 / lambda) and the momentum-transfer
  cutoff (`momentum_transfer_cutoff`); CLAUDE.md forbids changing one alone. Running only one would also make the first-kick overlap of
  N_1 and the elastic scatterings inconsistent (`HANDOFF_tauf_hybrid.md`, section 3).
- **The elastic sampler and its moments are written for fixed g.** `plasma_interaction.py` samples |q| from the Gyulassy-Wang form by an
  analytic inverse, and the drift moments (ln(1 + xi) - ...) are closed forms of that kernel. With alpha_s(q^2)^2 they become a numerical
  inverse (or rejection) and numerical moments. Technical work, not a formal barrier.
- **Brick suite.** The analytic N_0 and N_1 references assume a fixed coupling in N_1: they must take the same running, or the comparison
  mixes ingredients (`brick_suite.md`).
- **Frame independence.** The scales must be built from invariants or from the fluid rest frame (p.u, as the kinematic cuts are),
  not from lab energies, or N_1 picks up a dependence on rapidity (see the kinematic cuts at p.u, HANDOFF section 2).
- **The seam** (`formation.py`) uses formation times, not alpha_s: unaffected, but N_0 and the Pythia veto must keep the identical
  criterion.

## 6. Suggested order

1. A brick test before any shower change: N_1 and the energy loss of a quark and a gluon at E = 20, 50 and 200 GeV with fixed g and with
   each running option. The figure of merit is the change in the ratio of loss at 20 GeV to loss at 200 GeV (the fit asks for roughly 60%
   more -ln R_AA at the low end, section 1).
2. Emission vertex of N_1 with the alpha_s(k_perp^2) of N_0 (removes the existing inconsistency).
3. Scattering vertices with alpha_s(q^2) and a thermal mu, in the radiation and the elastic scattering together, with the brick suite's
   references updated.
4. Coupling fit again, hadrons and jets on the same events (`coupling_fit/`, jets as of dff5493), and compare the p_T dependence.
