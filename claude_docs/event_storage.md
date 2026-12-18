# HepMC event storage: open points

The layout and the attributes of the HepMC output are described in the docstrings of `event_output.py` and
`combine_events.py`. This file lists what is still open.

## Open points

- **Decays differ between the soft and the hard particles.** UrQMD's final state keeps π⁰, η, Σ⁰, K⁰/K̄⁰ (311, not
  K_S/K_L), Λ, Σ±, Ξ and Ω as stable, while Pythia decays them in the hard part. A combined event is therefore inconsistent
  for any analysis that counts charged or primary particles (Rivet's `ChargedFinalState`, `ALICE::PrimaryParticles`, ...).
  A possible fix: decay the soft hadrons with Pythia's decayer when `s/` is written, keeping the decay history. To be decided.

## Open features

- **Centrality at event generation.** trento gives no centrality, so GenHeavyIon's centrality is -1 (unknown) unless
  `combine_events.py --centrality` sets it. It should be determined when the medium is made (e.g. from a calibration of
  trento's entropy or of dNch/dη) and stored in `observables.json`, from which `event_output.heavy_ion` would fill it.

## Open issues

- **Pythia's cross section is slightly too large.** `sigmaGen`, stored as the GenCrossSection of the hard events, also
  counts the events that `pythia.scattering` rejects for disallowed particles. It matters only for an absolute
  normalisation.

## Conventions changed

- From 2026-12, `psi_n` in `observables.json` is the event-plane angle Ψ_n, in (-π/n, π/n]. Media made before have
  n Ψ_n (the angle of Q_n) there; the copies with the collision-system entries (`proj1`, `proj2`, `root_s_nn`) made for
  `stored_events/` have it corrected.
- From 2026-12, HepMC positions are in mm (before: fm, labelled mm).
