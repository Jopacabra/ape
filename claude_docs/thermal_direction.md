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
- `jet.FLOW: "isotropic"` does not change thermalized partons. `keep` completes that baseline (`production_analysis_notes.md`).
- `jet.FLOW: "none"` does (user, 2026-12-30): the parton stays at its transverse position until the medium ends there, and its thermal momentum is boosted by the longitudinal expansion only. So
  the flow version, `hepmc/`, has no transverse flow in azimuth or pT, and neither do `uniform` and `keep`, which take their pT from it. The direction of the parton before is still lost, unlike in `keep`.

## How it is done

Thermalized partons do not evolve any further, so `event_pipeline.thermal_direction` changes a copy of the evolved record. All
versions share the shower, the event label, the weight and the seed of the hadronization. Hard events without thermalized
partons come out identical. Compare them event by event (same label), and bootstrap over hard events with the same draw for all
versions. An event whose hadronization fails in one version is dropped in all of them. `hepmc_<control>/` links to `v/` and `s/` of
`hepmc/`, so `combine_events.py` and the analysis scripts read it like `hepmc/`. With `WRITE_DATAFRAME`, only the flow version is
stored, with `thermalized` and `p_unthermalized`, from which the others follow.

## First numbers (2026-12-26)

Hard events, unweighted, pTHat 50 - 200 GeV, 30-50% PbPb (averaged), shells only, `ALPHA_MAX` 0.36, `flow_sampled`. 15 partons
thermalize per event; their summed pT goes from 21 to 7 GeV per event, with a mean of 0.45 GeV after. "Jet": the nearest hard parton (as it
was produced), for a thermalized parton the one nearest before it thermalized. No jet finding. A = (N+ - N-) / (N+ + N-) of the signed azimuthal deflection
(`signed_delta_j.md`) within R < 1, jets within 0.2 of an axis left out. Errors from a bootstrap over events.

**Thermalized partons**, 426 events. `keep` has the direction before thermalization, so it is the reference:

| | A | N+ - N- per event | within R < 1 (292 events) | <cos dphi> (292 events) |
|---|---|---|---|---|
| keep | +0.111 +- 0.020 | +0.79 +- 0.15 | 0.65 | 0.79 |
| flow | +0.105 +- 0.026 | +0.38 +- 0.10 | 0.33 | 0.25 |
| uniform (mean of 200 draws) | -0.002 +- 0.002 | 0 | 0.22 | 0 |
| flow - keep | -0.007 +- 0.031 | -0.42 +- 0.16 | | |

The partons that thermalize lean towards the event plane before they do, and the flow does not add to it measurably. It takes half of
them out of the cone. Not separated: flow drift, geometry, and the threshold in p.u, which selects partons that move with the flow.

**All partons and hadrons**, 293 events, 4 hadronizations each, paired differences of A within R < 1:

| | A flow | flow - keep | flow - uniform |
|---|---|---|---|
| all partons | +0.004 +- 0.010 | -0.022 +- 0.008 | +0.002 +- 0.007 |
| hadrons, pT < 1 GeV | +0.016 +- 0.006 | +0.015 +- 0.006 | +0.014 +- 0.006 |
| hadrons, 1 - 2 GeV | +0.004 +- 0.010 | -0.010 +- 0.009 | +0.006 +- 0.009 |
| hadrons, > 2 GeV | -0.002 +- 0.018 | -0.006 +- 0.007 | +0.003 +- 0.007 |

Differences of 2.5 sigma among many comparisons, with opposite signs for partons and soft hadrons: hints, not results. A comparison of the versions with high statistics has not been made. What
they do to an observable is noise of the model, to be checked for each one.

**Along the beam** (293 events): the signed asymmetry in eta is zero in every version (all partons, flow: -0.009 +- 0.009), as it has to be (Limits). The
widths differ: flow - keep of <deta^2> within R < 1 is -0.0099 +- 0.0015 for all partons (flow 0.134) and of <dphi^2> +0.001 +- 0.002. For
hadrons below 1 GeV both widths grow, by 0.002 +- 0.001 and 0.005 +- 0.001.

The number of hadrons below 1 GeV per event is 7% larger in uniform and 5% smaller in keep than in flow.

## Limits

- **No signed asymmetry along the beam in a boost-invariant medium.** The medium (2+1D hydro) and the point where the hard scattering
  happens are the same for every jet rapidity, and symmetric under reflection in the frame where the jet is at y = 0. So the
  "eta" deflection of `signed_delta_j.md` has to average to zero, up to the partner jet, the rapidity cuts, and artefacts of the time step in the lab.
  What longitudinal expansion can do there is symmetric: a different width in eta than in phi. A signed effect needs 3+1D
  hydro (`plasma.py` can read it), and jets away from y = 0.
- The versions differ in string masses too, and so in the number of hadrons, not only in their directions.
- The energy and momentum that a thermalized parton loses are gone in all versions (no medium response).
