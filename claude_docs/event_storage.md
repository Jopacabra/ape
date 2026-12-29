# HepMC event storage: open points

The layout and the attributes of the HepMC output are described in the docstrings of `event_output.py` and
`combine_events.py`. This file has the details of what is still open; the list of all open points is `open_points.md`.

## Open points

- **Decays differ between the soft and the hard particles.** UrQMD's final state keeps π⁰, η, Σ⁰, K⁰/K̄⁰ (311, not
  K_S/K_L), Λ, Σ±, Ξ and Ω as stable, while Pythia decays them in the hard part. A combined event is therefore inconsistent
  for any analysis that counts charged or primary particles (Rivet's `ChargedFinalState`, `ALICE::PrimaryParticles`, ...).
  A possible fix: decay the soft hadrons with Pythia's decayer when `s/` is written, keeping the decay history. To be decided.
  It matters now for the charged-hadron R_AA with the soft particles (`analysis/RAA_stage*.py`, `include_soft`;
  `observables.CHARGED_HADRONS` counts π, K, p, Σ±, Ξ⁻, Ω⁻ as final): the soft side counts the charged hyperons and
  lacks the pions and protons from K⁰ and Λ, while the hard side has the daughters of all of them instead. In the soft
  event of `ape/results` (|η| < 1, 1 < pT < 2.4 GeV): 141 charged hadrons, 5 of them hyperons, next to 25 K⁰, 5 Λ,
  6 Ξ⁰ and 2 Σ⁰, i.e. a few to ~10% of the soft yield there, depending on the daughters' pT. The truth-level R_AA and
  everything above ~6 GeV are not affected.

## Open features

- **Centrality at event generation.** trento gives no centrality, so GenHeavyIon's centrality is -1 (unknown) unless
  `combine_events.py --centrality` sets it. It should be determined when the medium is made (e.g. from a calibration of
  trento's entropy or of dNch/dη) and stored in `observables.json`, from which `event_output.heavy_ion` would fill it.

## Open issues

- **Soft and hard particles per collision.** A collision has on average N_hard = ⟨Ncoll⟩ σ_gen / σ_NN hard scatterings
  of the generated kind (pTHat and rapidity window of `jet.pythia`; ≈ 0.4 for the 30-50% run in `ape/results`: Ncoll 194, pTHat 2 - 360 GeV, sigma_gen 0.131 mb from shells only), but
  `combine_events.py --stream aa` adds one soft event per hard event, i.e. N_hard = 1. That is right for observables
  conditioned on a hard event (jets, intrajet), but not for inclusive yields: `analysis/RAA_stage2.py` adds the soft
  spectrum with 1 / N_hard instead. *Wanted (user, 2026-12-28):* put a random number of hard events into every soft event, from a Poisson distribution with mean N_hard; it includes collisions
  without any. The hard events have weights, so either they are drawn in proportion to them, or the combined event needs a rule for its weight. Not implemented. Below ~6 GeV that R_AA is still not comparable with data: the pp reference holds
  only the generated hard scatterings, not the full pp yield per inelastic collision (no soft or, with shells only, MPI pp, no scattering
  outside the rapidity window), so the soft term is far too large there (≈ +20 at 1-2.4 GeV with the old cross section, about 11 times too large, so about 11 times that; not measured again).

- **`--pairing all` with many soft oversamples.** `combine_events.py` reads a hard event's file again for every soft
  oversample (a GenEvent can't be copied), and writes as many events: with the 2000 oversamples of a resampled medium
  (`tools/resample_soft.py`), 2000 times the work and output per hadronization. Use `--pairing one` there, or add a
  pairing with a fixed number of oversamples per hadronization.

- **Hadronization failures.** In events with beam remnants, MPI or ISR, 2.6 - 4% of the hard events cannot be hadronized and have no files; all that were examined contain a diquark. With shells only
  there are none (0 of 10080 and of 14950 in the last fits). With Pythia's shower and the present species, pp at p_T-hat 50 - 200 GeV (2026-12-28, up to 20 attempts): 4 of 171 with ISR and MPI, 0 of 299 with
  ISR only, 0 of 454 without either.

- **`medium_*` attributes from few oversamples.** `medium_psi_n` and `medium_v_n` are copied from the medium's
  `observables.json`, i.e. from as many oversamples as it had (one for `stored_events/Duke_avg/pbpb_30_50_cent_10k`:
  psi_2 = -0.23, where 2000 resampled oversamples give 0.005). Analyses that need the event plane of an averaged
  medium should take it from many soft oversamples (see `production_analysis_notes.md`).

- **Two files per hard event.** `m/<label>` and `v/vac_<label>`: 2e6 files for 1e6 hard events in two directories, a
  problem for file-count quotas and directory listings on cluster file systems (Discovery documents none, but has a
  1 TB scratch quota). One stream per task (many GenEvents per file, `combine_events.py` reading streams) would fix it.

## Conventions changed

- From 2026-12-29, hard events have no GenCrossSection. It was Pythia's running `sigmaGen`, which is wrong by up to a factor 10 with the bias of pTHat (`production_analysis_notes.md`, "Cross section per run"). The cross section of a run is
  in its `cross_section.json`, from `cross_section.py`. `combine_events.py` writes it into the events of its streams (except `soft`), and drops the old one of earlier runs if there is no such file.
  It is that of the hard process per pair of nucleons, without the events left out for disallowed particles: with shells only these are all with heavy quarks, 5 - 8% (|y| < 0.1). By pTHat: 4.7 +- 1.0% (10 - 20 GeV), 5.2 +- 1.1% (20 - 50),
  8.4 +- 1.0% (50 - 100), 6.5 +- 0.7% (100 - 200), 6.9 +- 0.5% (200 - 360).

- From 2026-12-20, the output of a run is in `results/<run name>/hepmc/` (`run_setup.py`), labels have up to 18 digits,
  and the soft file of a medium is written by one task of a run (lock `s/.<medium_id>.lock`, taken over after 2 h).

- From 2026-12, `psi_n` in `observables.json` is the event-plane angle Ψ_n, in (-π/n, π/n]. Media made before have
  n Ψ_n (the angle of Q_n) there; the copies with the collision-system entries (`proj1`, `proj2`, `root_s_nn`) made for
  `stored_events/` have it corrected.
- From 2026-12, HepMC positions are in mm (before: fm, labelled mm).
