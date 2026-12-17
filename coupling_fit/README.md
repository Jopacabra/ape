# Automatic coupling fit

Fits the in-medium coupling g (`global_constants.G`) of the full model to R_AA of charged hadrons in 30-50% PbPb at 5.02 TeV (CMS,
arXiv:1611.01664, Table 11), for p_T = 19.2 - 165 GeV. One command does everything, from event generation to the plot:

```bash
conda activate ape
python coupling_fit/run.py              # start, or continue after any interruption
python coupling_fit/run.py --status     # progress, without generating anything
python coupling_fit/run.py --fit-only   # repeat the fit with the events there are
```

Expect 1 - 3 hours with 6 workers (~30 events per minute, 2000 - 5000 events). The first fit comes after ~20 minutes.

**Interruptions.** Ctrl-C, a closed terminal, a crash or a power failure cost at most the chunks in progress, about a minute of work per
process. The same command continues. Workers never outlive the main process, and a chunk that crashes or hangs is tried twice and then
left out (`--retry-failed` tries it again).

## What it does

1. Makes hard events in pp and in the medium of the saved, averaged hydro event, at g = 1.4, 1.7 and 2.0. The full model is used, with
   the settings in `ape_config.yml`. All cases share the same hard events and production points.
2. Fits g after 600 events. If it is significantly outside of the simulated couplings, they move by 0.3. Events at couplings that
   are still needed are kept.
3. Adds events until the simulation contributes less than `TARGET_ERROR` to the error of g, or `MAX_EVENTS` is reached.

In `coupling_fit/output/` (or `--out DIR`): `result.json`, `fit.png`, `log.txt`, and the events in `chunks/`. To improve a finished fit,
lower `TARGET_ERROR` in `settings.yml` and run the command again.

`settings.yml` says which settings can be changed at any time. The others, `ape_config.yml` and the physics code are compared with those
of the existing events, and a run with different ones is refused instead of mixing them.

## Why it is fast

- **Every set of final partons is hadronized 200 - 300 times.** With one hadronization, ~97% of the variance above 48 GeV comes from
  it. Repeating it takes ~1 ms, if the event record is built only once.
- **pp is showered 5 times for every hard event.** It is cheap, and after the hadronization the shower is the largest source of noise.
- **Soft partons only shower in vacuum**, below 5 GeV or 5% of pT-hat. Nearly all partons are soft, but they hardly contribute to hadrons
  above 19 GeV. Test: scaling the momenta of all partons below the limit by 0.7 changes the pp yields by 3 - 5% or less in nearly all bins,
  within errors, for 5 GeV, but by -7% in the two lowest bins for 10 GeV. The limit relative to pT-hat was not tested separately.
- **Only useful pT-hat**, and the same hard events for pp and all couplings, so that their fluctuations partly cancel.

## The fit

All simulated R_AA, 12 pT bins at three couplings, are described by one smooth surface with five parameters, in which -ln R_AA goes like a
power of g. Then g is fitted to the data with the errors of data and simulation, see `fit.py`. Check in the log or `result.json`:

- **`surface`:** chi^2 of the surface. If it is much larger than the number of degrees of freedom, the surface does not describe the
  simulation.
- **Correlation of the systematic errors.** CMS does not give it. T_AA and luminosity are fully correlated. For the others, a correlation
  length of 1 in ln p_T is assumed. g is also given for 0, 0.3, 3 and infinity.
- **`cross_check`:** g from 48 - 165 GeV alone. If it disagrees, or chi^2 is large, the model does not have the p_T dependence of the data,
  and the fitted g is a compromise.
- **Not included** in the error of g: nuclear PDFs (the hard events are pp in both cases), fluctuations of the medium (one averaged event),
  and the uncertainty of the model itself.

About 4% of the hard events cannot be hadronized: one color tag is unmatched after `proximity_color`, and all of those examined contain a
diquark. They are left out of pp and medium alike, as in `evolve_jet.py`.
