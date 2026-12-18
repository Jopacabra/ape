# Production and analysis notes

What matters when producing events for an analysis, and what the analysis scripts in `analysis/` assume. The HepMC
format itself and its open points are in `event_storage.md`. Update this file when a point is settled or found.

## Production

- **Effective sample size of weighted hard events.** Pythia's hard events are generated with a pTHat bias
  (`jet.pythia.BIAS_POWER`) and carry weights. With `PTHATMIN: 1` and `BIAS_POWER: 4`, a few low-pTHat events get
  enormous weights: in the 30-50% run of `ape/results` (2026-12), 5221 hard events have a Kish effective size
  (sum w)^2 / sum w^2 of 73, and per pT bin of charged hadrons only 3 - 60 (3 in 4 - 6 GeV). Every inclusive hadron
  observable (R_AA, v_n) is then dominated by a handful of events, whatever the number generated: the low-pT errors of
  R_AA (~0.8 on 0.67 at 1 - 2.4 GeV) and v_n (~0.1) come from this. Check (sum w)^2 / sum w^2 per bin before
  trusting a result.
  For inclusive hadrons, generate instead in pTHat slices (several runs with `PTHATMIN` / `PTHATMAX` windows, combined
  with their cross sections), or with a `PTHATMIN` matched to the lowest pT of interest (hadrons of pT come mostly from
  pTHat >~ pT) and a gentler bias. The coupling fit (`coupling_fit/`) already restricts itself to useful pTHat.
  Not yet decided.
- **Soft oversamples per medium.** The soft particles of a medium (`s/`) are as many oversamples as frzout made
  (`soft_transport.frzout`). The stored `Duke_avg/pbpb_30_50_cent_10k` medium has a single one (2901 particles), so the
  soft v_n and the soft term of R_AA have large statistical errors (soft v_2 ~ +- 0.1 per pT bin), and its reference flow
  vector for v_n is that of one event (v_2 = 0.040 from it, against 0.09 - 0.10 from 8 - 12 new oversamples).
  `tools/resample_soft.py` makes new oversamples from the stored `surface.dat` (frzout and UrQMD, no new hydro), into a
  new stored-event directory. UrQMD (`urqmd-afterburner`, pinned submodule) was installed into the `ape` env on
  2026-12-18 with `local/ubuntu_install_duke.sh`'s commands. A resampled medium has a new medium id (the hash of its
  `particles_out.dat`): hard events made before keep the old one, so new hard events are needed with it.
  How many: the error of v_n per pT bin is ~ 1 / sqrt(2 N); a 30-50% oversample has ~93, 39, 15, 2, 1 charged hadrons
  (|eta| < 1) in 1-1.5, 1.5-2, 2-3, 3-4, 4-6 GeV, so 2000 oversamples give ~0.002, 0.003, 0.004, 0.011, 0.016. Above
  ~4 GeV the hard particles take over the yield. 2000 oversamples take ~1.7 GB on disk (`particles_in/out.dat`), and
  each production's `s/<medium_id>.dat` grows to ~0.8 GB.
  Done for `Duke_avg/pbpb_30_50_cent_10k` on 2026-12-18: 2000 oversamples in 20 min on 7 workers, made in the
  `ape-claude` clone (`stored_events/Duke_avg/pbpb_30_50_cent_10k_os2000`, medium id abe1fcabdf12; its links point to the
  source in `ape/stored_events`). Soft v_2 = 0.087 with Psi_2 = 0.005 and v_3 = 0.0007 (the smooth, aligned medium has
  Psi_2 = 0 and v_3 = 0). Charged-hadron v_2{SP}(pT) (|eta| < 1, reference 1 <= |eta| < 2): 0.141 +- 0.002, 0.181 +-
  0.003, 0.232 +- 0.005, 0.307 +- 0.014, 0.38 +- 0.03 in the bins above, equal to <cos 2 phi> about the known plane
  Psi_2 = 0 (a check of the method); v_3{SP} is undefined (reference correlation <= 0).
- **Rapidity window of the hard process.** `RAP_MAX` / `BOOST_MAX` of 0.1 generate hard scatterings near midrapidity
  only. Ratios (R_AA, v_n of hard particles) are hardly affected, but the absolute hard yield per collision in |eta| < 1
  is underestimated, and with it N_hard below (the soft term of R_AA is then too large).

## Analysis conventions

- **Truth level and soft background.** Each observable can be computed for the hard events alone (`m/`, "truth") or
  with the soft particles of their medium (`s/`). For yields and other observables additive in particles, the soft part
  is added per collision: a collision has N_hard = <Ncoll> sigma_gen / sigma_NN hard scatterings of the generated kind
  (`RAA_stage2.py`, `vn_chargedparticles_stage2.py`). Observables conditioned on a hard event (jets, intrajet) need the
  events combined one to one, as `combine_events.py --stream aa` does (N_hard = 1). sigma_NN is a setting of stage 2:
  10 x trento's `CROSS_SECTION` [fm^2] of the run.
- **Low pT is not comparable with data for R_AA.** The pp reference holds only the generated hard scatterings (no soft
  or MPI pp, nothing outside the pTHat and rapidity windows), about 2% of the real pp yield at 1 - 2 GeV. So both R_AA
  curves are cross-hatched below `pT_comparable_min` (6 GeV). For v_n, the curve with soft particles is comparable at all
  pT (the soft bulk dominates the yield there), the hard-only one only above 6 GeV.
- **Species.** Charged hadrons are `observables.CHARGED_HADRONS` (pi, K, p, Sigma+-, Xi-, Omega-, c tau > 1 cm), in
  |eta| < 1, as CMS. The soft and hard parts decay differently (see `event_storage.md`).
- **v_n method.** Scalar product with the soft particles in 1 <= |eta| < 2 as reference, not CMS's 3 < |eta| < 5: the
  soft event has flow only up to |eta| ~ 2 (frzout samples |y| < 2). An averaged medium has no fluctuations: its v_2
  lacks their part, and its v_3 is ~0 (its v_3 reference is noise). Compare v_3 only with event-by-event media.
- **Bootstrap.** Over hard events; the pp and medium versions of a hard event are resampled together (`hard_label`).
  The soft part: Poisson replicas of the counts (R_AA), or random particle groups of each oversample (v_n).

## Data references in `analysis/`

- `HEPData-ins1511868-v1-csv/`: CMS charged-hadron v_2{SP}, v_3{SP} (and cumulants), PbPb 5.02 TeV, up to 100 GeV
  (arXiv:1702.00630). Committed.
- `HEPData-ins1496050-v2-csv/`: CMS charged-hadron R_AA, PbPb 5.02 TeV (arXiv:1611.01664), read by `RAA_stage2.py`.
  Not in the repository (only in the `ape` checkout).
