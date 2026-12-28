# Signed jet EEC: update and background subtraction

A record of the 2026-12 update of `analysis/signed_eec_stage1.py` / `_stage2.py` and of the closure of its embedded
(hard + soft) version. It follows the update of the signed per-particle Δj (`signed_delta_j.md`); general conventions
for analyses with the soft background are in `production_analysis_notes.md`.

**Status (2026-12-19).** The background subtraction of the jet analyses (cone minus mean soft for Δj, cone minus
background pairs for the EEC) is a placeholder for a more detailed look, not a settled method. Open choices, such as the
jet input threshold of Δj and the EEC normalization, are deferred to it.

## The observable

For each jet (anti-kT, WTA pT axis), the energy-energy correlator of the pairs of its particles above `cons_minpt`, with
weight (pT_i pT_j / pT_jet²)^n, binned in a signed pair distance: |ΔR| (`pair_metric = "dR"`) or Δφ (`"proj"`) of the
subleading particle from the leading one, positive if the subleading one is on the side towards the nearest in-plane
direction of ψ2. The side is that of the jet axis: -sign(sin 2(φ_jet - ψ2)) · Δφ, the convention of
`observables.signed_deflection_phi`. Stage 2 shows the signed EEC in medium and pp, their ratio or difference, and the
folded asymmetry A± in bins of |ξ|. Jets within φ_fence/2 of the in-plane or out-of-plane axis are dropped.

## What changed in the update

- **New event format.** Every hadronization is read (only the first GenEvent was read before). Each jet row carries
  `hard_label` and `hadronization`, and the bootstrap resamples hard events, with the same draw for m, v and all R. It
  was over jets, independently for m and v.
- **Event plane.** The plane was fixed at φ = 0. Stage 1 takes ψ2 from `psi2_source` (default `"soft"`, as Δj) and
  stores `phi_rel`; stage 2 uses it for the sign and the fence.
- **No wrap bug.** Unlike Δj, the old EEC took Δφ between the two particles with a proper wrap, so nothing changed
  there. In truth mode the new pair routine reproduces the old `pair_hist` exactly (both metrics, both directions).
- **Jet definition.** Jets are clustered from all particles (`pTmin_jet_finder = 0`, it was 1 GeV); the 1 GeV cut
  (`pTmin_particles` in stage 1, `cons_minpt` in stage 2) applies only to the stored and paired particles. See "Jet pT
  after CS" below. Truth mode uses the same definition.
- **Shared embedding.** `jet_background.Embedding` (soft samples of a medium, CS, ψ2, the oversample a hadronization
  is paired with) is used by both the Δj and the EEC stage 1.
- **Modes.** `mode = "truth"`, or `"embedded"`: each hadronization with one soft oversample (`--pairing one`), jets on
  the CS event. Stage 2's `particles`: `"constituents"` (truth default), `"cone"` (all particles within R of the axis),
  `"cone_minus_bkg"` (embedded default), `"cone_hard"` (embedded: the hard particles of the same cone, model truth, for
  closure only). `unweighted = True` for closure tests.
- **R_L range per R.** Each R has `n_half` bins per side out to 2R, the largest distance of two particles in its cone
  (`rl_max = None`); a number sets the same cutoff for all R (it was 0.4 for all R, which dropped 4% of the EEC weight at
  R = 0.4 and 21-31% at R = 0.75 and 1, truth constituents). The integrated A± depends on the range.
- **Loose rapidity cut.** The background cones take ~10 times the space of the cones (561 MB for 9252 events with
  `loose_jet_maxrap = 0.5`): set it in embedded mode.

## Background subtraction: cone minus background pairs

The pair analogue of cone minus mean soft. With S the cone (hard H + soft B₀ of the embedded oversample), B and B'
the same cone in two other oversamples, Π(X) the pairs within X and Π(X, Y) the pairs of one particle of each:

    Π(S) = Π(H) + Π(H, B₀) + Π(B₀)
    Π(H) = Π(S) - <Π(S, B)> + <Π(B, B')> - <Π(B)>          exact on average if B₀ is a typical oversample

Π(B) keeps the correlations within an oversample (resonance decays, the common flow), which Π(B, B') lacks: both terms
are needed. Stage 1 stores `n_bkg_cones = 10` background cones per jet, the oversamples after the embedded one. Stage 2
averages Π(S, B_k) and Π(B_k) over k, and Π(B_k, B_k+1) over the cyclic neighbours. The finite number of cones adds
~1/10 of the background's own fluctuation to the variance. The 300 oversamples of the resampled medium are
uncorrelated (cone counts and pT, lags 1-150: |corr| < 0.025).

## Closure (2026-12-19)

9252 hard events of `ape/results` (one hadronization each; PTHATMIN 1-2, BIAS_POWER 4, 30-50% PbPb, averaged medium),
embedded in 300 resampled oversamples of medium abe1fcabdf12. Jets 20-160 GeV, |y| < 0.3, φ fence 0.4, particles above
1 GeV, unweighted, `pair_metric = "dR"`, log bins 0.01-1 per side.

**Subtraction alone**, cone_minus_bkg against cone_hard (the same jets and normalization, paired bootstrap):

| R | A±(sub) - A±(hard), pp | medium | shape ratio, R_L < 0.2 | R_L 0.2-0.36 / 0.36-0.6 / 0.6-1 |
|---|---|---|---|---|
| 0.4  | -0.003 ± 0.002 | -0.001 ± 0.003 | 1.00 ± 0.01 (≤1.07 at R_L < 0.03) | 1.00 / 1.05 / 1.2-1.3 (± 0.1, few pairs) |
| 0.75 | +0.002 ± 0.005 | -0.001 ± 0.006 | 1.00 ± 0.01 | 0.98 / 0.97-1.00 / 1.00-1.03 (± 0.02-0.04) |
| 1.0  | +0.002 ± 0.006 | -0.003 ± 0.008 | 1.00 ± 0.01 | 0.93 / 0.88 / 0.86 (± 0.01 / 0.02 / 0.04) |

m and v share the soft partner of each hard event, so their deviations are correlated. The unsubtracted cone has
A± ~ +0.03 at R = 0.75 and 1 (pp), from the flow of the background.

**Why large R_L at R = 1 is low.** The four terms of the residual, for R = 1 pp jets (relative to Π(H)): the soft-soft
terms cancel, and the residual is in the hard-soft term, Π(H, B₀) < <Π(H, B)>. Each jet's pairs are divided by its CS
jet pT², and the CS jet pT holds residual soft pT of B₀ (CS cannot leave negative pT, so it keeps the upward
fluctuations). A jet with more soft in its cone thus gets a smaller weight, which suppresses exactly its hard-soft
pairs: the subtraction is exact for pair sums, not for pair sums each divided by a quantity correlated with them. With
a fixed pT_jet for all jets (a scratch test), the residual at R_L 0.2-0.36 / 0.36-0.6 / 0.6-1 drops from -0.047 /
-0.125 / -0.139 to -0.009 ± 0.006 / -0.025 ± 0.012 / -0.068 ± 0.023. What is left is probably the selection of jets
on the embedded event. Kept as is for now: the per-jet 1/pT_jet² is the convention. The normalization is open (`open_points.md`).

Untried alternatives that would make the subtraction exact apart from selection: the ratio of sums Σ_jets Σ_pairs
pT_i pT_j / Σ_jets pT_jet² (a flat pT-scale factor remains, the same in all R_L bins), or a fixed pT per jet pT bin.

**Against the truth cone** (truth jets, a different selection), cone_minus_bkg / truth cone: R = 0.4 1.00-1.07; R =
0.75 0.90-0.95; R = 1 0.75-0.85, flat in R_L. That is the jet pT scale and selection: with all particles clustered, CS
jets at R = 1 are above their matched truth jets (median 1.03, mean 1.10), at R = 0.4 they agree (0.985). A± closes
against the truth cone within the errors (0.005-0.012).

The medium-pp difference of A± in truth is +0.005-0.011 (± 0.005-0.009, cone), smaller than Δj's.

## Jet pT after CS

With the 1 GeV threshold of the jet-finder input applied after CS, CS jets came out below their matched truth jets
(median 0.91-0.94; 600-file test, R = 0.4 and 1, also with the truth jets at 1 GeV). CS conserves the pT flow of the
whole event: it takes pT from the hard particles near the ghosts and leaves soft survivors that make up for it, most of
them below 1 GeV. Without the threshold (both sides): median 0.985 (R = 0.4) and 1.03 (R = 1). Δj's stage 1 still
clusters with the threshold; see `signed_delta_j.md`.

## How the closure was run

There are no committed scripts. Run stage 1 in both modes with `soft_file` set to a soft file with many oversamples
(`loose_jet_maxrap = 0.5`; truth ~0.5 min, embedded ~5 min on 7 workers for 9252 events per case). Execute stage 2's code
up to "derived quantities" for each (mode, particles), with `unweighted = True` and a seeded `rng`, so that
cone_minus_bkg and cone_hard get the same replicates. For the terms, call `Pairs.add` on H, B₀ = S ∖ H (match on pT
and φ within each jet) and the background cones separately. Stage 2 takes ~1.5 min per embedded run on the full
sample (R = 1 dominates); for quick checks restrict the hard labels.

## Open points

The list of all open points is `open_points.md`; this section has the details.

- **Weighted results.** The weighted embedded A± and ratio bands are noise (N_eff ~ 100): e.g. A± = +0.28 ± 0.06 for
  R = 1 medium jets against -0.01 in truth, and ratio bands of ±600 where a replicate of the subtracted pp spectrum is
  near 0. The std of the bootstrap is not robust for subtracted spectra: a percentile band would be.
- The selection bias (soft upward fluctuations help a jet pass) and the remaining -7 ± 2% at R = 1, R_L > 0.6.
- Untested: gammajet, `deflection_dir = "eta"` and `pair_metric = "proj"` in a closure, soft files from s/,
  event-by-event media, `eec_power` ≠ 1, `normalization = "area"`.
