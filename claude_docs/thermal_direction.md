# Direction of thermalized partons: controls for the flow they pick up

With `jet.thermalization`, a parton below p.u = `PU_OVER_MU` mu moves with its fluid cell to the end of the medium and gets a
thermal momentum in the cell's frame (`parton_evolution.thermalize`). The boost to the lab gives it the flow of the cell: a bias
of its azimuth and its rapidity. `jet.thermalization.CONTROLS` (2026-12-26) measures what this does to an observable.

## The versions of an event

| version | output | azimuth | rapidity | pT |
|---|---|---|---|---|
| flow (the model) | `hepmc/` | thermal + flow | thermal + flow | thermal + flow |
| `uniform` | `hepmc_uniform/` | random | as in flow | as in flow |
| `keep` | `hepmc_keep/` | of the parton before | of the parton before | as in flow |

- **flow - keep** is what thermalization does to the directions, in azimuth and along the beam. `keep` is a freestreaming direction
  with a thermal pT.
- **flow - uniform** is more than that: `uniform` also erases what the parton had before, its correlation with the jet and any
  asymmetry from the transport. It is no control for the rapidity.
- The pT is that of the flow version (radial flow included), parton by parton, so that all versions have the same pT spectrum.
  Longitudinal flow does not change a pT.
- "Direction" is the direction of the momentum, i.e. azimuth and pseudorapidity. For massless partons that is the rapidity. The
  hadronization gives quarks their constituent mass, so at these pT their rapidity there is smaller, in every version.
- A random direction in 3D is not offered: it breaks boost invariance (it turns the longitudinal flow of a parton at large eta_s
  into pT at midrapidity).
- `uniform` and `keep` are controls, not models: a parton that is part of the fluid flows with it.

## How it is done

Thermalized partons do not evolve any further, so `event_pipeline.thermal_direction` changes a copy of the evolved record. All
versions share the shower, the event label, the weight and the seed of the hadronization. Hard events without thermalized
partons come out identical. Compare them event by event (same label), and bootstrap over hard events with the same draw for all
versions. An event whose hadronization fails in one version is dropped in all of them. `hepmc_<control>/` links to `v/` and `s/` of
`hepmc/`, so `combine_events.py` and the analysis scripts read it like `hepmc/`. With `WRITE_DATAFRAME`, only the flow version is
stored, with `thermalized` and `p_unthermalized`, from which the others follow.

## First numbers (parton level)

134 hard events, unweighted, pTHat 50 - 200 GeV, 30-50% PbPb (averaged), shells only, `ALPHA_MAX` 0.36, `flow_sampled`. 15 partons
thermalize per event; their summed pT goes from 21 to 7 GeV per event, with a mean of 0.45 GeV after. "Own jet": the hard parton nearest to the
parton before it thermalized. Asymmetry: (N+ - N-) / (N+ + N-) of the signed deflection (`signed_delta_j.md`), fence 0.4.

| | <cos dphi> to own jet | within R < 1 | asymmetry, R < 1 |
|---|---|---|---|
| before | 0.80 | 0.67 | +0.12 +- 0.04 |
| flow | 0.30 | 0.34 | +0.15 +- 0.05 |
| uniform | 0 | 0.21 | 0 |

The partons that thermalize lean towards the event plane before they do. Not separated: flow drift, geometry, and the threshold in
p.u, which selects partons that move with the flow.

## Limits

- **No signed asymmetry along the beam in a boost-invariant medium.** The medium (2+1D hydro) and the point where the hard scattering
  happens are the same for every jet rapidity, and symmetric under reflection in the frame where the jet is at y = 0. So the
  "eta" deflection of `signed_delta_j.md` has to average to zero, up to the partner jet, the rapidity cuts, and artefacts of the time step in the lab.
  What longitudinal expansion can do there is symmetric: a different width in eta than in phi. A signed effect needs 3+1D
  hydro (`plasma.py` can read it), and jets away from y = 0.
- The versions differ in string masses too, and so in the number of hadrons, not only in their directions.
- The energy and momentum that a thermalized parton loses are gone in all versions (no medium response).
