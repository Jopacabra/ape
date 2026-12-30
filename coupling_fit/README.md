# Automatic coupling fit

Fits `global_constants.ALPHA_MAX`, the value at which the running coupling of the medium's scatterings freezes (`coupling.py`), of the full model to R_AA of charged hadrons in 30-50% PbPb at 5.02 TeV (CMS,
arXiv:1611.01664, Table 11), for p_T = 19.2 - 165 GeV. One command does everything, from event generation to the plot:

```bash
conda activate ape
python coupling_fit/run.py              # start, or continue after any interruption
python coupling_fit/run.py --status     # progress, without generating anything
python coupling_fit/run.py --fit-only   # repeat the fit with the events there are
# Another model, to compare: its own directory, and optionally fewer events. Give the same options to continue.
python coupling_fit/run.py --out coupling_fit/output_X --ape-config coupling_fit/ape_config_X.yml --max-events 1200
python coupling_fit/compare.py coupling_fit/output coupling_fit/output_X --events 1200 --plot FILE.png
```

For the baseline without transverse flow (`jet.FLOW: "none"`), use `ape_config_no_flow.yml`, a copy of `ape_config.yml` with this one change (`tests/test_coupling_fit.py` checks it):

```bash
python coupling_fit/run.py --out coupling_fit/output_no_flow --ape-config coupling_fit/ape_config_no_flow.yml
```

Partons radiate more without flow at the same coupling (`claude_docs/subeikonal_terms_and_frames.md` section 5), so expect a lower ALPHA_MAX. Starting `COUPLINGS` in `settings.yml` at 0.17, 0.25, 0.33, 0.41 may save time.

The preliminary fit with the present radiation gives ALPHA_MAX = 0.403 +- 0.087 from hadrons (2026-12-25, 10080 events): `claude_docs/running_coupling.md` section 7. It stopped short of
`TARGET_ERROR`: the simulation still contributed 0.039.

Expect many hours: the fits of the fixed coupling g (until 2026-12-23) took about 7 hours per 10000 events with 14 workers on an 8-core laptop, at three couplings, and there are four values of ALPHA_MAX now.
The first fit comes after ~30 minutes.

**Interruptions.** Ctrl-C, a closed terminal, a crash or a power failure cost at most the chunks in progress, about a minute of work per
process. The same command continues. Workers never outlive the main process, and a chunk that crashes or hangs is tried twice and then
left out (`--retry-failed` tries it again).

## What it does

1. Makes hard events in pp and in the medium of the saved, averaged hydro event, at ALPHA_MAX = 0.25, 0.33, 0.41 and 0.49 (`COUPLINGS`). The full model is used, with
   the settings in `ape_config.yml`: shells only (`SHOWER: False`, no ISR and MPI), alpha_s(M_Z) = 0.118 at two loops, and the soft form of N_0 (`N0_SOFT`). All cases share the same hard events and production points.
2. Fits ALPHA_MAX after 600 events. If it is significantly outside of the simulated values, they move by one step of 0.08. Events at couplings that
   are still needed are kept.
3. Adds events until the simulation contributes less than `TARGET_ERROR` to the error of ALPHA_MAX, or `MAX_EVENTS` is reached.

In `coupling_fit/output/` (or `--out DIR`): `result.json`, `fit.png`, `fit_jets.png`, `log.txt`, and the events in `chunks/`. To improve a finished fit,
lower `TARGET_ERROR` in `settings.yml` and run the command again.

`settings.yml` says which settings can be changed at any time. The others, `ape_config.yml` and the physics code are compared with those
of the existing events, and a run with different ones is refused instead of mixing them.

## Why it is fast

- **Every set of final partons is hadronized 200 - 300 times.** With one hadronization, ~97% of the variance above 48 GeV comes from
  it. Repeating it takes ~1 ms, if the event record is built only once.
- **pp is showered 5 times for every hard event.** It is cheap, and after the hadronization the shower is the largest source of noise.
- **Soft partons can be left to the vacuum shower** (`PARTON_PT_MIN`, `PARTON_PT_MIN_OVER_PTHAT`), off by default since the jets
  (2026-12-22). Below 5 GeV or 5% of pT-hat, partons hardly contribute to hadrons above 19 GeV, and skipping their evolution makes a
  medium event ~2.4 times faster. Test: scaling the momenta of all partons below the limit by 0.7 changes the pp yields by 3 - 5% or less in
  nearly all bins, within errors, for 5 GeV, but by -7% in the two lowest bins for 10 GeV. Pilot on the same 1160 events at g = 2.126
  (2026-12-22): without the limit, hadron R_AA changes by -2.2 +- 2.4%, but jet R_AA falls by 15 - 35% in nearly every bin, for ATLAS,
  CMS and ALICE and R = 0.4 and 0.6 alike, worth about +10% in g: jets lose much of their energy through soft partons that leave the cone.
  The limit is only for hadron-only fits.
- **Only useful pT-hat**, and the same hard events for pp and all couplings, so that their fluctuations partly cancel.

## The fit

All simulated R_AA, 12 pT bins at four values of ALPHA_MAX, are described by one smooth surface with six parameters, in which -ln R_AA goes like a
power of ALPHA_MAX that changes slowly with ALPHA_MAX: 1.5 - 1.6 for the energy loss of a gluon in a brick at 0.16, 0.8 - 1.1 at 0.34, because only the soft
scatterings feel ALPHA_MAX. The same error of R_AA is therefore a much larger relative error than it was for g (power ~5). Then ALPHA_MAX is fitted to the data with the errors of data and simulation, see `fit.py`. Check in the log or `result.json`:

- **`surface`:** chi^2 of the surface. If it is much larger than the number of degrees of freedom, the surface does not describe the
  simulation.
- **Correlation of the systematic errors.** CMS does not give it. T_AA and luminosity are fully correlated. For the others, a correlation
  length of 1 in ln p_T is assumed. The result is also given for 0, 0.3, 3 and infinity.
- **`cross_check`:** ALPHA_MAX from 48 - 165 GeV alone. If it disagrees, or chi^2 is large, the model does not have the p_T dependence of the data,
  and the fitted value is a compromise.
- **Not included** in the error: nuclear PDFs (the hard events are pp in both cases), fluctuations of the medium (one averaged event),
  and the uncertainty of the model itself.

## Jets

The same events also give the R_AA of inclusive jets (`generate.py`): anti-kT, E-scheme, truth level, full jets for every R of
`JET_RADII` and charged-particle jets up to R = 0.6 (ALICE's largest), counted in 1 GeV bins from 20 to 700 GeV, on the first
`JET_HADRONIZATIONS_*` hadronizations. ALPHA_MAX is fitted separately to each data set of `JETS` (`jet_data.py`, tables in `data/jets/`), with
the surface and errors of the hadrons; with three bins or fewer the surface drops its x^2 and x ln(ALPHA_MAX) terms. `fit_jets.png` shows each
data set with the model at its own ALPHA_MAX and at that of the hadrons. The difference to the hadrons has the simulation's error from the
same bootstrap replicas, so its correlation is included; the data of different experiments are taken as independent.

- **ATLAS** (R = 0.4) has no 30-50% class: 30-40% and 40-50% are combined, weighted by <T_AA>, in the bins they share (79 - 199 GeV),
  with their systematic, T_AA and luminosity errors fully correlated (an assumption). Its systematic errors in HEPData are only ~1.2%,
  so T_AA (3.5%) and luminosity (1.9%) dominate. The correlations of its statistical errors are in other bins and are not used.
- **CMS** (R = 0.4, 0.6, 1.0) has 30-50% only at 250 - 400 GeV, in two bins. **ALICE** (charged jets, R = 0.4, 0.6) has systematic
  errors of 17 - 38%.
- `JETS_MAIN` (ATLAS) decides, with the hadrons, where the couplings go (the fewest, at least four, that enclose both results) and when to stop
  (`TARGET_ERROR_JETS`).
- **Not in the model:** medium response (the lost energy does not come back as a wake), which matters more for large R.

Events that cannot be hadronized are left out of pp and medium alike, as in `evolve_jet.py`. With shells only there are none. (With Pythia's shower, about 4%; all of those examined contain a diquark.)
Hard scatterings with heavy quarks are rejected since 2026-12-28, so a fit from before cannot be continued with the present code.
