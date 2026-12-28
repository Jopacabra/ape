# Signed per-particle deflection Δj: update and background subtraction

A record of the 2026-12 update of `analysis/signed_delta_j_per_particle_stage1.py` / `_stage2.py`, and of the background
subtraction strategies tried for its embedded (hard + soft) version. General conventions for analyses with the soft
background are in `production_analysis_notes.md`.

## The observable

For each jet (anti-kT, WTA pT axis), the signed azimuthal offset of each particle from the jet axis,

    Δj = -sign(sin 2(φ_jet - ψ2)) · wrap(φ_particle - φ_jet)      (observables.signed_deflection_phi)

positive on the side of the axis towards the nearest in-plane direction (ψ2 or ψ2 + π). Stage 2 shows the normalized
distribution (1/N) dN/dΔj in medium and pp, their ratio or difference, and the asymmetry A± = (N+ - N-) / (N+ + N-) in
bins of |Δj|. A deflection of the jet's particles towards the event plane, like the elliptic bias of the bulk, gives
A± > 0. Jets within φ_fence/2 of the in-plane or out-of-plane axis are dropped, because there the sign is undefined.
The "eta" direction (sign(y_jet) · (y_particle - y_jet)) is kept, but untested.

## What changed in the update

- **Wrapped deflection (bug).** The old definition was sign · (mod(φ_jet, π/2) - mod(φ_particle, π/2)). A particle on
  the other side of an axis from its jet axis came out off by up to π/2 (jet at 0.30, particle at -0.05: -1.22, not
  +0.35). Those particles fell outside the bins, on one side only. With a φ fence of 0.4 this happens for any R >= 0.2.
  The new definition is continuous across the axes and agrees with the old one wherever nothing wraps.
- **Event plane.** The plane was fixed at φ = 0, which holds only for an averaged medium aligned to the x axis. Stage 1
  now takes ψ2 from `psi2_source`, and stores φ - ψ2 (`phi_rel`) for the fence. The options are:
  - `"soft"` (default): the pT-weighted ψ2 of the soft samples it reads;
  - `"medium"`: the `medium_psi_2` attribute;
  - `"zero"`, or a number.

  The attribute is only as good as the stored medium's oversamples: with one, it is -0.23 for the averaged 30-50% PbPb
  medium, whose plane is 0.005 (2000 oversamples).
- **Particle on the axis (bug).** The WTA axis is the direction of one constituent, so every jet has one particle with
  Δj = 0 exactly. Stage 2's (lo, hi] binning put it in the bin just below 0, i.e. one fake entry per jet on the
  negative side of the central bins. It is now left out of the distribution and counted (5-7% of constituents above
  1 GeV). A± always left it out.
- **Bins out to ±R.** Δj is binned in [-R, R] for each R, with `n_bins_per_side` bins per side (it was ±0.4 for all
  R). Particles beyond R exist because the axis is WTA, not the jet centre: a softer subjet merged into the jet keeps
  its particles around its own axis. They are 0.03-0.3% of constituents, dropped and reported.
- **New event format.** Every hadronization of a file is read; the first GenEvent only was read before. Each jet row
  carries `hard_label` and `hadronization`, and the bootstrap in stage 2 resamples hard events, with the same draw for
  m, v and all R. It was over jets, independently for m and v.
- **Modes.** `mode = "truth"`: hard events alone, as before. `mode = "embedded"`: each hadronization with one soft
  oversample of its medium (the oversample `combine_events.py --pairing one` would pick, or a `soft_file` for every
  event). The pp references are embedded the same way, so m/v compares like with like. Stage 2's `particles` setting
  picks what is counted:
  - `"constituents"` (truth default): the anti-kT constituents;
  - `"cone"`: all particles within R of the axis;
  - `"cone_minus_mean"` (embedded default): the cone minus the mean soft content of the same cone.

  The truth constituents and the truth cone differ by 10-15% in the outer bins (other jets take particles at the cone
  edge). Compare truth and embedded with the same definition: `particles = "cone"` in truth mode.

## Background subtraction strategies tried

All tests: pp (`v/`) and medium (`m/`) events of `ape/results`. That is 9252 hard events of PTHATMIN 1-2,
BIAS_POWER 4, 30-50% PbPb, averaged medium. They were embedded in 300 oversamples of the same hydro event, resampled
(`tools/resample_soft.py`, medium abe1fcabdf12). Jets 20-160 GeV, |y| < 0.3, φ fence 0.4, particles above 1 GeV,
**unweighted**: with N_eff ~ 100 the weighted results are noise, and a background artifact does not depend on the
event weight.

The soft event: dN/dη ~ 640 (all hadrons), pT density ρ ~ 73 GeV per unit area, pT-weighted v_2 ~ 0.12, flat up to
|η| ~ 1.75. Above 1 GeV: ~22 particles per unit area, i.e. ~70 in an R = 1 cone and ~11 in R = 0.4, against ~15-20
particles of the jet. There is no fjcontrib Python binding in the env (the C++ library is compiled, without headers),
so constituent subtraction is implemented in `jet_background.py`.

### 1. Event-wide constituent subtraction (CS), flat ρ

On soft oversamples alone (no jet): it leaves 11.6% of the pT in |y| < 1.2, and a pT-weighted cos 2φ of the residual of
4.9 GeV per unit area. A flat ρ leaves more background on the in-plane side of every cone, which mimics the signal.
Rejected without a jet test. (The jet run with a flat ρ failed on a bug, since fixed, and was not repeated.)

### 2. CS with ρ modulated by the background's v_2, v_4

On soft alone: 9.5% of the pT left, cos 2φ residual 0.68 GeV per unit area (7 times smaller). Scan of `max_distance`
(alpha = 0), residual per unit area in |y| < 1.2:

| max_distance | pT left [GeV] | particles > 1 GeV | their ⟨cos 2φ⟩ | ms / event |
|---|---|---|---|---|
| 0.25 | 7.1 | 1.9 | 0.13 | 18 |
| 0.4  | 4.5 | 1.2 | 0.17 | 42 |
| 0.6  | 3.2 | 0.9 | 0.20 | 95 |
| 1.0  | 2.1 | 0.6 | 0.24 | 257 |

(Before subtraction: 22.3 particles above 1 GeV, ⟨cos 2φ⟩ = 0.16.) alpha = 1 leaves more particles (1.9 at 0.4). The
residual is the upward fluctuations, and it is as flow-modulated as the background. `max_distance = 0.4` was kept.

Counting the **CS constituents** of jets, pp (no real signal) gives a fake A± of -0.008 / +0.010 / +0.021 (± 0.005)
for R = 0.4 / 0.75 / 1. The shape relative to the truth cone is off by 10-35% (tails up at R = 1, down at R = 0.4 or
at 2 GeV). For medium jets: +0.019 / +0.032 / +0.040, against truth +0.010 / +0.023 / +0.024.

Tagging the particles by origin (pp, R = 1, 2796 jets) shows why:

| | particles > 1 GeV | A± |
|---|---|---|
| truth constituents | 50754 | +0.004 |
| hard particles that survive CS | 31537: the core enhanced, the tails at ~45% | -0.017 |
| soft particles that survive inside the jets | 22830 | +0.088 |
| the same cone in a subtracted pure-soft oversample | 9723 | +0.10 |

CS conserves pT flow, not particle number. It removes ~40% of the jet's particles above 1 GeV, and its soft survivors
are ~40% of the constituents. Near a jet, 2.4 times more soft particles survive than in background alone, because the
jet's particles take the ghosts. And the modulated ρ strips more pT from the in-plane side of the jet. The last two
push A± in opposite directions, so the net bias depends on R, pT and the jet sample.

### 3. CS plus a background cone from another oversample

The jet's axis placed in a different oversample of the same medium, subtracted with the same CS, and the particles in
that cone subtracted jet by jet. pp A± came out +0.003 ± 0.006 (R = 0.75) and +0.006 ± 0.006 (R = 1), seemingly closed.
But the origin tagging above shows it subtracts 9723 soft particles where 22830 are in the jets. It closed only by
the cancellation between the lost hard particles and the residual. Dropped.

### 4. Cone minus mean soft (adopted)

The jet is found on the CS event, which gives a robust axis and jet pT. Then all particles within R of the axis are
counted, **without** subtraction, and the mean soft content of the same cone over all oversamples of the medium is
subtracted. That mean comes from a KD tree of the pooled soft particles; stage 1 stores it per jet on a fine Δj / R
grid for several pT thresholds. In this model soft and hard particles are independent and add, so the subtraction is
exact on average. The flow at all orders, its η dependence and the frzout edge all enter, with no estimate of ρ, and
it works for event-by-event media too (their oversamples share the plane).

Closure against the truth cone, A± (± 0.005-0.008):

| R | pp truth | pp embedded | medium truth | medium embedded |
|---|---|---|---|---|
| 0.4  | -0.009 | -0.007 | +0.010 | +0.015 |
| 0.75 | -0.004 | +0.007 | +0.023 | +0.030 |
| 1.0  | -0.003 | +0.006 | +0.024 | +0.029 |

At 2 GeV the same: medium truth +0.005 / +0.018 / +0.017, embedded +0.009 / +0.020 / +0.018.

- **Shape:** within a few % of the truth cone in all bins (up to ~10% in single outer bins, within the noise).
- **Hard part:** the hard particles in the cone about the CS-found axis have the truth shape within ±3% and A± -0.001,
  so the axis is not biased.
- **Selection bias:** about +1 particle per jet. Jets are selected on the embedded event, where soft upward
  fluctuations near a jet help it pass. In the R = 1 pp test the soft content of the selected cones exceeds the mean
  by 1%, slightly more in the central bins. It is nearly the same for m and v, so it largely cancels in the ratio.
- **Cost:** errors on A± 1.0-1.5 times those of truth, from the soft fluctuations of the cone. Raising the particle pT
  cut reduces them.

The medium jets of this sample are deflected towards the plane: A±(m) - A±(v) ~ +0.02-0.03 at R >= 0.75, about 4σ in
the unweighted test. Not yet seen with weights.

## How the closure was run

There are no committed scripts; this is the procedure.
1. Run stage 1 in both modes on `v/` and `m/`, with `soft_file` set to a soft HepMC file with many oversamples
   (`event_output.write_soft_file` of a resampled medium). Settings can be changed by importing the module, setting
   its globals and calling `main(nproc)`. Each mode takes ~4 min on 7 workers for 9252 events per case.
2. From the stored features, with stage 2's cuts and unit weights, compute the normalized Δj histograms and A± (with a
   bootstrap over `label`) for each mode and `particles` choice. Compare them with the truth cone.
3. For the origin breakdown, call `jet_background.constituent_subtraction(..., return_index=True)`. Particles with an
   index below the hard event's particle count are hard.

## Open points

The list of all open points is `open_points.md`; this section has the details.

- **Jet input threshold.** Stage 1 clusters the CS event with `pTmin_jet_finder = 1` GeV applied after CS. That puts
  the CS jet pT ~9% below the truth jet's (median; `signed_eec.md`, "Jet pT after CS"), so the jet pT window selects
  different jets in truth and embedded mode. The counts are per particle and A± is a ratio, so the effect is through the
  selection only; not measured. The signed EEC clusters all particles (threshold 0) for this reason. Deferred (2026-12-19): left as is
  until the more detailed look at the background subtraction.
- The rapidity range is enough for jets at |y| < 0.3 with R <= 1 (|η| < 1.3; CS within |y| < 1.6). Forward jets or a
  forward event-plane reference need a wider soft sample: `tools/resample_soft.py --ymax 3` extends the plateau to
  |η| ~ 3, exactly for a boost-invariant medium.
- The selection bias could be measured and corrected with the same embedding: jets found on the CS event versus the
  matched truth jets.
- Untested: the weighted stage 2 on all events, event-by-event media, `rho_mode = "grid_median"` in stage 1, gammajet,
  `deflection_dir = "eta"`, `bin_in_jet_x`.
- For the real data comparison the reference must be built from data: e.g. mixed events or η-reflected cones with a
  flow-modulated density. The model's mean soft cone is the ideal version of that.
