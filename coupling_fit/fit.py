"""
Fit of ALPHA_MAX (coupling.py), here alpha, to R_AA, from the chunks written by generate.py.

Model: R_AA in the pT bins of the data, as the ratio of the weighted yields of the same hard events with and without medium. The
simulated points, all pT bins at four values of alpha, are described by one smooth surface with six parameters,

    -ln R_AA = exp(t0 + t1 x + t2 x^2 + (t3 + t4 x) y + t5 y^2),    x = ln(pT / 50 GeV),    y = ln(alpha / alpha0),    alpha0: the second value.

-ln R_AA grows about like the energy loss. For a gluon in a brick (first order in opacity, 20 - 200 GeV, T = 0.2 - 0.3 GeV), that goes like alpha^1.5 at
alpha = 0.16 and like alpha^0.8 - 1.1 at 0.34, because a larger alpha is reached at lower q^2 only: hence the term y^2, which describes it within 1.5%.
An interpolation in alpha for every bin separately would have 48 parameters, follow the noise, and bias the result. Whether the surface describes the
simulation is reported as "surface": chi^2 per degree of freedom. Then alpha is the only parameter in the fit to the data.

chi^2(alpha) = r^T C^-1 r with r = ln R_data - ln R_model(alpha). Relative errors make C independent of the model, which avoids the bias of
normalization errors towards small values. C contains
    statistical errors of the data        uncorrelated
    T_AA and luminosity                   fully correlated
    other systematic errors               correlated over a distance SYS_CORRELATION_LENGTH in ln pT. The publication does not give the
                                          correlation, so this is an assumption. The fit is repeated with other lengths.
    statistical errors of the simulation  from the bootstrap, with their correlation between bins

The bootstrap resamples hard events, with the same choice for pp and all couplings, because they share them.
"""
import io
import os

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

STEP = 0.0005  # of the scan in alpha
# Weak prior on the parameters of the surface (mean, width). Only matters as long as there are few events.
PRIOR = np.array([[np.log(0.4), 1.5], [-0.5, 1.5], [0.0, 1.0], [1.4, 0.6], [0.0, 0.5], [-0.3, 0.5]])


########
# Data #
########
def load_data(path, pT_min, pT_max):
    """CMS table (HEPData csv) restricted to bins inside [pT_min, pT_max], as a dict of arrays. Errors are relative."""
    with open(path) as f:
        table = pd.read_csv(io.StringIO("".join(line for line in f if line.strip() and not line.startswith("#"))))
    lo, hi = table["PT [GEV] LOW"].to_numpy(), table["PT [GEV] HIGH"].to_numpy()
    table = table[(lo >= pT_min - 1e-6) & (hi <= pT_max + 1e-6)]
    R = table["RAA"].to_numpy()
    error = lambda name: 0.5 * (table[f"{name} +"].abs() + table[f"{name} -"].abs()).to_numpy() / R
    return {"lo": table["PT [GEV] LOW"].to_numpy(), "hi": table["PT [GEV] HIGH"].to_numpy(), "R": R, "stat": error("stat"),
            "sys": error("sys"), "taa": error("sys,TAA"), "lumi": error("sys,lumi")}


def bin_edges(data):
    if not np.allclose(data["hi"][:-1], data["lo"][1:]):
        raise ValueError("The pT bins of the data have gaps.")
    return np.append(data["lo"], data["hi"][-1])


def data_covariance(data, length):
    """Covariance of ln R_AA. length: correlation length of the systematic errors in ln pT, 0 (none) to inf (full)."""
    x = 0.5 * np.log(data["lo"] * data["hi"])
    distance = np.abs(x[:, None] - x[None, :])
    correlation = np.eye(len(x)) if length == 0 else np.exp(-distance / length)
    return (np.diag(data["stat"] ** 2) + np.outer(data["sys"], data["sys"]) * correlation
            + np.outer(data["taa"], data["taa"]) + np.outer(data["lumi"], data["lumi"]))


##############
# Simulation #
##############
def load_chunks(directory, cases, n_chunks, columns=None):
    """
    Weights (N,) and yields {case: (N, bins)} of the events that all cases have, out of the first n_chunks chunks. Events whose
    hadronization failed in one of the cases are left out of all of them, and so are events that are not the same hard event in all
    cases, which should not happen. Also returns a summary of problems.

    columns: {name: (key, lo, hi)} gives instead {name: {case: (N, bins)}}: the array `key` of the chunks, and for jets (lo, hi not
    None) its 1 GeV bins summed into the bins [lo, hi) of the data, chunk by chunk, so that the fine bins never fill the memory.
    """
    weights, picked = [], {name: {case: [] for case in cases} for name in (columns or {"yields": ("yields", None, None)})}
    info = {"chunks": 0, "events": 0, "failed_hadronization": 0, "different_hard_events": 0, "logged_errors": 0, "last_error": ""}
    for chunk in range(n_chunks):
        paths = [chunk_path(directory, case, chunk) for case in cases]
        if not all(map(os.path.exists, paths)):
            continue
        files = []
        for path in paths:
            with np.load(path) as f:
                files.append({key: f[key] for key in f.files})
        same = np.all([(f["event"] == files[0]["event"]) & np.isclose(f["weight"], files[0]["weight"], rtol=1e-12)
                       & np.isclose(f["pTHat"], files[0]["pTHat"], rtol=1e-12) for f in files], axis=0)
        info["different_hard_events"] += int((~same).sum())
        ok = same & np.all([f["n_ok"] > 0 for f in files], axis=0)
        info["chunks"] += 1
        info["events"] += int(ok.sum())
        info["failed_hadronization"] += int((same & ~ok).sum())
        for f in files:
            info["logged_errors"] += int(f["n_errors"])
            info["last_error"] = str(f["last_error"]) or info["last_error"]
        weights.append(files[0]["weight"][ok])
        for name, (key, lo, hi) in (columns or {"yields": ("yields", None, None)}).items():
            for case, f in zip(cases, files):
                if key not in f:
                    raise RuntimeError(f"{paths[cases.index(case)]} has no {key}: made without jets?")
                picked[name][case].append((f[key] if lo is None else rebin(f[key], f["jet_edges"], lo, hi))[ok])
    if not weights:
        raise RuntimeError("No complete chunks yet.")
    if info["different_hard_events"] > 0.01 * info["events"]:
        raise RuntimeError(f"{info['different_hard_events']} events are not the same hard events in all cases. Do not trust this output.")
    picked = {name: {case: np.concatenate(y) for case, y in by_case.items()} for name, by_case in picked.items()}
    return np.concatenate(weights), (picked if columns else picked["yields"]), info


def rebin(fine, fine_edges, lo, hi):
    """Counts (N, fine bins) summed into the bins [lo, hi), whose edges have to be edges of the fine bins."""
    index = np.searchsorted(fine_edges, np.append(lo, hi[-1]))
    if not np.allclose(fine_edges[np.minimum(index, len(fine_edges) - 1)], np.append(lo, hi[-1])) or not np.allclose(lo[1:], hi[:-1]):
        raise ValueError(f"The bins {lo} - {hi} are not made of the 1 GeV bins of the jets, or have gaps.")
    return np.add.reduceat(np.asarray(fine, dtype=float)[:, :index[-1]], index[:-1], axis=1)  # The last bin ends at hi[-1]


def case_name(alpha):
    return f"a{alpha:.3f}"


def chunk_path(directory, case, chunk):
    return os.path.join(directory, "chunks", case, f"{chunk:06d}.npz")


def simulated_RAA(weights, yields, n_bootstrap, rng):
    """R_AA for every coupling: central values (couplings, bins) and bootstrap replicas (replicas, couplings, bins)."""
    cases = list(yields)  # pp first
    stacked = np.concatenate([weights[:, None] * yields[case] for case in cases], axis=1)
    N, n_bins = len(weights), yields[cases[0]].shape[1]
    sums = np.empty((n_bootstrap + 1, stacked.shape[1]))
    sums[0] = stacked.sum(axis=0)
    for i in range(1, n_bootstrap + 1):
        sums[i] = np.bincount(rng.integers(0, N, N), minlength=N) @ stacked
    sums = sums.reshape(n_bootstrap + 1, len(cases), n_bins)
    with np.errstate(divide="ignore", invalid="ignore"):
        R = sums[:, 1:] / sums[:, :1]
    return R[0], R[1:]


###########
# Surface #
###########
class Surface:
    """
    Smooth description of the simulated R_AA in pT and alpha, for the central values and for every bootstrap replica. With three bins
    or fewer, the terms x^2 and x y are left out (t2 = t4 = 0): they would not be constrained.
    """
    def __init__(self, data, nodes, R, replicas):
        self.nodes, self.x = np.asarray(nodes, dtype=float), 0.5 * np.log(data["lo"] * data["hi"]) - np.log(50.0)
        free = np.ones(len(PRIOR), dtype=bool) if len(self.x) > 3 else np.array([True, True, False, True, False, True])
        low, high = np.nanpercentile(np.where(np.isfinite(replicas), replicas, np.nan), [15.87, 84.13], axis=0)
        self.sigma = 0.5 * (high - low)
        usable = np.isfinite(R) & np.isfinite(self.sigma) & (self.sigma > 0) & np.isfinite(replicas).all(axis=0)
        if usable.sum() < free.sum() + 3:
            raise RuntimeError("Too few events for a fit.")
        design = self._design(self.nodes)[usable][:, free]
        sigma, prior = self.sigma[usable], PRIOR[free]

        def solve(points, start):
            def residuals(t):
                return np.concatenate([(np.exp(-np.exp(np.minimum(design @ t, 5.0))) - points) / sigma, (t - prior[:, 0]) / prior[:, 1]])
            return least_squares(residuals, start, x_scale=prior[:, 1])

        def full(t):
            theta = np.zeros(len(PRIOR))
            theta[free] = t
            return theta
        best = solve(R[usable], prior[:, 0])
        self.theta = full(best.x)
        self.replicas = np.array([full(solve(r[usable], best.x).x) for r in replicas])
        self.chi2, self.ndf = float((best.fun[:-len(prior)] ** 2).sum()), int(usable.sum()) - int(free.sum())

    def _design(self, alpha):
        """(len(alpha), bins, parameters)"""
        y, x = np.meshgrid(np.log(np.atleast_1d(alpha) / self.nodes[1]), self.x, indexing="ij")
        return np.stack([np.ones_like(x), x, x ** 2, y, x * y, y ** 2], axis=-1)

    def ln_RAA(self, alpha, theta):
        """theta (n, parameters) -> (n, len(alpha), bins)"""
        return -np.exp(np.einsum("abp,np->nab", self._design(alpha), np.atleast_2d(theta)))


#######
# Fit #
#######
def fit(data, surface, length, part=None):
    """
    Best alpha for one correlation length, from the bins `part` (mask, default: all). Returns a dict with alpha_max, its errors, chi^2, whether
    it lies within the simulated values, and the curve of chi^2.

    Errors: "error_data" propagates the covariance of the data through the fit. "error_simulation" is the spread of the fits to the
    bootstrap replicas. "error" is the sum in quadrature.
    """
    part = np.ones(len(data["R"]), dtype=bool) if part is None else part
    data = {key: value[part] if isinstance(value, np.ndarray) else value for key, value in data.items()}
    nodes, C_data, ln_data = surface.nodes, data_covariance(data, length), np.log(data["R"])
    step = nodes[1] - nodes[0]
    scanned = np.arange(max(nodes[0] - 2 * step, 0.02), nodes[-1] + 2 * step + 0.5 * STEP, STEP)
    curve = lambda alpha, theta: surface.ln_RAA(alpha, theta)[:, :, part]

    def chi2_of(theta, inverse):
        r = ln_data - curve(scanned, theta)
        return np.einsum("nab,nab->na", r @ inverse, r)

    alpha = nodes[1]
    for _ in range(3):  # The error of the simulation depends on alpha
        inverse = np.linalg.inv(C_data + np.cov(curve(alpha, surface.replicas)[:, 0], rowvar=False))
        chi2 = chi2_of(surface.theta, inverse)[0]
        alpha = scanned[np.argmin(chi2)]
    slope = (curve(alpha + STEP, surface.theta) - curve(alpha - STEP, surface.theta))[0, 0] / (2 * STEP)
    estimator = inverse @ slope / (slope @ inverse @ slope)  # d alpha / d ln R_data
    error_data = np.sqrt(estimator @ C_data @ estimator)
    best = np.concatenate([scanned[np.argmin(chi2_of(theta, inverse), axis=1)]
                           for theta in np.array_split(surface.replicas, max(len(surface.replicas) // 100, 1))])
    error_simulation = best.std(ddof=1)
    return {"alpha_max": round(float(alpha), 6), "error": float(np.hypot(error_data, error_simulation)), "error_data": float(error_data),
            "error_simulation": float(error_simulation), "chi2": float(chi2.min()), "ndf": int(part.sum()) - 1,
            "interpolated": bool(nodes[0] <= alpha <= nodes[-1]), "curve": (scanned, chi2), "replicas": best}


def fit_all(directory, nodes, n_chunks, settings, data_path):
    """Fit in the main range, with other correlation lengths, and in the range for the cross-check. Returns results and plot data."""
    s = settings["fit"]
    data = load_data(data_path, *s["PT_RANGE"])
    weights, yields, info = load_chunks(directory, ["pp"] + [case_name(alpha) for alpha in nodes], n_chunks)
    R, replicas = simulated_RAA(weights, yields, s["BOOTSTRAP_REPLICAS"], np.random.default_rng(1))
    surface = Surface(data, nodes, R, replicas)
    lo, hi = s["PT_RANGE_CROSS_CHECK"]
    part = (data["lo"] >= lo - 1e-6) & (data["hi"] <= hi + 1e-6)
    result = {"couplings": [float(alpha) for alpha in nodes], "simulation": info,
              "surface": {"chi2": surface.chi2, "ndf": surface.ndf, "parameters": surface.theta.tolist(),
                          "errors": surface.replicas.std(axis=0, ddof=1).tolist()},
              "main": fit(data, surface, s["SYS_CORRELATION_LENGTH"]),
              "other_lengths": {str(length): fit(data, surface, float(length)) for length in s["OTHER_CORRELATION_LENGTHS"]},
              "cross_check": fit(data, surface, s["SYS_CORRELATION_LENGTH"], part)}
    return result, {"data": data, "R": R, "surface": surface}


def fit_jets(directory, nodes, n_chunks, settings):
    """
    Fit of alpha to each jet data set of settings["fit"]["JETS"] ({name: pT range}), on the same events and bootstrap replicas as the
    hadrons (fit_all), so that differences have the simulation's error with its correlation. Returns results and plot data.
    """
    import jet_data
    s = settings["fit"]
    sets = {name: jet_data.load(name, *pT_range) for name, pT_range in s["JETS"].items()}
    import generate  # For jet_key only. Its imports need APE_CONFIG, which run.py sets.
    columns = {name: (generate.jet_key(kind, R), data["lo"], data["hi"]) for name, (data, kind, R) in sets.items()}
    weights, yields, info = load_chunks(directory, ["pp"] + [case_name(alpha) for alpha in nodes], n_chunks, columns)
    results, plots = {}, {}
    for name, (data, kind, R_jet) in sets.items():
        R, replicas = simulated_RAA(weights, yields[name], s["BOOTSTRAP_REPLICAS"], np.random.default_rng(1))
        surface = Surface(data, nodes, R, replicas)
        results[name] = {"kind": kind, "R": R_jet, "pT_range": [float(data["lo"][0]), float(data["hi"][-1])],
                         "surface": {"chi2": surface.chi2, "ndf": surface.ndf, "parameters": surface.theta.tolist()},
                         "main": fit(data, surface, s["SYS_CORRELATION_LENGTH"]),
                         "other_lengths": {str(length): fit(data, surface, float(length)) for length in s["OTHER_CORRELATION_LENGTHS"]}}
        plots[name] = {"data": data, "R": R, "surface": surface}
    return results, plots, info


def difference(a, b):
    """ALPHA_MAX of fit a minus that of fit b. The data are independent; the simulation's error comes from the shared bootstrap replicas."""
    error_simulation = float(np.std(a["replicas"] - b["replicas"], ddof=1))
    error_data = float(np.hypot(a["error_data"], b["error_data"]))
    return {"difference": round(a["alpha_max"] - b["alpha_max"], 6), "error": float(np.hypot(error_data, error_simulation)), "error_data": error_data,
            "error_simulation": error_simulation}


########
# Plot #
########
def plot(path, result, plot_data, settings):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter, ScalarFormatter

    INK, MUTED, BLUE, ORANGE, GRID = "#191919", "#666666", "#257de0", "#f47230", "#e6e6e6"
    data, R, surface = (plot_data[key] for key in ("data", "R", "surface"))
    nodes, main, check = surface.nodes, result["main"], result["cross_check"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.5, 1]}, layout="constrained")

    edges, center = bin_edges(data), np.sqrt(data["lo"] * data["hi"])
    best = surface.ln_RAA(main["alpha_max"], surface.theta)[0, 0]
    spread = surface.ln_RAA(main["alpha_max"], surface.replicas)[:, 0].std(axis=0, ddof=1)
    left.fill_between(center, np.exp(best - spread), np.exp(best + spread), color=BLUE, alpha=0.2, lw=0)
    left.plot(center, np.exp(best), color=BLUE, lw=2, label=rf"APE, $\alpha_{{max}}$ = {main['alpha_max']:.3f} (band: simulation)")
    for k, node in enumerate(nodes):
        style, marker, shift = (":", "--", "-.", (0, (1, 3)), (0, (5, 5)))[k % 5], "v^sDo"[k % 5], 1 + 0.03 * (k - (len(nodes) - 1) / 2)
        left.plot(center, np.exp(surface.ln_RAA(node, surface.theta)[0, 0]), color=MUTED, lw=1, ls=style)
        left.errorbar(center * shift, R[k], yerr=surface.sigma[k], color=MUTED, lw=0.8, fmt=marker, ms=4, alpha=0.8,
                      label=rf"APE, $\alpha_{{max}}$ = {node:.2f}")
    common = np.sqrt(data["taa"] ** 2 + data["lumi"] ** 2)
    left.errorbar(center, data["R"], yerr=data["R"] * data["stat"], fmt="o", ms=7, color=ORANGE, lw=2, zorder=5,
                  label="CMS 30-50%, stat. (box: syst.)")
    left.bar(center, 2 * data["R"] * data["sys"], bottom=data["R"] * (1 - data["sys"]), width=0.5 * np.diff(edges), fill=False,
             edgecolor=ORANGE, lw=1)
    left.text(0.98, 0.04, rf"$T_{{AA}}$ and luminosity (not shown): $\pm${100 * common.mean():.0f}%, common to all points",
              transform=left.transAxes, ha="right", color=MUTED, fontsize=8)
    left.set(xscale="log", xlabel=r"$p_T$ [GeV]", ylabel=r"$R_{AA}$, charged hadrons, $|\eta| < 1$", ylim=(0, 1.3))
    left.set_xticks([20, 30, 50, 70, 100, 150])
    left.xaxis.set_major_formatter(ScalarFormatter())
    left.xaxis.set_minor_formatter(NullFormatter())
    left.axhline(1, color=MUTED, lw=0.8)
    left.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1), ncols=3)

    for part, color, pT in ((main, BLUE, settings["fit"]["PT_RANGE"]), (check, ORANGE, settings["fit"]["PT_RANGE_CROSS_CHECK"])):
        alpha, chi2 = part["curve"]
        right.plot(alpha, chi2 - chi2.min(), color=color, lw=2, label=rf"{pT[0]:.0f} - {pT[1]:.0f} GeV: "
                   rf"$\alpha_{{max}} = {part['alpha_max']:.3f} \pm {part['error']:.3f}$, $\chi^2$ / ndf = {part['chi2']:.1f} / {part['ndf']}")
    for node in nodes:
        right.axvline(node, color=GRID, lw=1, zorder=0)
    right.axhline(1, color=MUTED, lw=0.8)
    right.set(xlabel=r"$\alpha_{max}$ (vertical lines: simulated)", ylabel=r"$\chi^2 - \chi^2_{min}$", ylim=(0, 8),
              xlim=(nodes[0] - 0.05, nodes[-1] + 0.05))
    right.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1))
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED, labelcolor=INK)
    tmp = f"{path}.tmp.png"
    fig.savefig(tmp, dpi=150)
    plt.close(fig)
    os.replace(tmp, path)


def plot_jets(path, hadrons, jets, jet_plots, comparison):
    """
    One panel per jet data set: data, the simulated couplings, and the model at the ALPHA_MAX of this data set and at that of the hadrons.
    Last panel: ALPHA_MAX of every data set, against that of the hadrons.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter, ScalarFormatter

    INK, MUTED, BLUE, ORANGE, GRID = "#191919", "#666666", "#257de0", "#f47230", "#e6e6e6"
    names = list(jets)
    n_cols = 3
    n_rows = -(-(len(names) + 1) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 3.6 * n_rows), layout="constrained", squeeze=False)
    alpha_had = hadrons["alpha_max"]
    for ax, name in zip(axes.flat, names):
        (data, R, surface), result = (jet_plots[name][k] for k in ("data", "R", "surface")), jets[name]
        center, alpha = np.sqrt(data["lo"] * data["hi"]), result["main"]["alpha_max"]
        for value, color, label in ((alpha, BLUE, rf"APE, $\alpha_{{max}}$ = {alpha:.3f} (fit)"),
                                    (alpha_had, ORANGE, rf"APE, $\alpha_{{max}}$ = {alpha_had:.3f} (hadrons)")):
            best = surface.ln_RAA(value, surface.theta)[0, 0]
            spread = surface.ln_RAA(value, surface.replicas)[:, 0].std(axis=0, ddof=1)
            ax.fill_between(center, np.exp(best - spread), np.exp(best + spread), color=color, alpha=0.2, lw=0)
            ax.plot(center, np.exp(best), color=color, lw=1.8, label=label)
        for k, node in enumerate(surface.nodes):
            ax.errorbar(center * (1 + 0.02 * (k - (len(surface.nodes) - 1) / 2)), R[k], yerr=surface.sigma[k], color=MUTED, lw=0.8,
                        fmt="v^sDo"[k % 5], ms=3.5, alpha=0.8, label=rf"APE, $\alpha_{{max}}$ = {node:.2f}" if name == names[0] else None)
        ax.errorbar(center, data["R"], yerr=data["R"] * data["stat"], fmt="o", ms=5, color=INK, lw=1.5, zorder=5, label=data["label"])
        ax.bar(center, 2 * data["R"] * data["sys"], bottom=data["R"] * (1 - data["sys"]), width=0.6 * (data["hi"] - data["lo"]),
               fill=False, edgecolor=INK, lw=0.8)
        norm = np.sqrt(data["taa"] ** 2 + data["lumi"] ** 2).mean()
        ax.set_title(f"{'Full' if result['kind'] == 'full' else 'Charged-particle'} jets, R = {result['R']:g}\n"
                     rf"$\alpha_{{max}} = {alpha:.3f} \pm {result['main']['error']:.3f}$, $\chi^2$/ndf = {result['main']['chi2']:.1f}/{result['main']['ndf']}",
                     fontsize=8.5)
        ax.text(0.98, 0.04, (rf"$T_{{AA}}$, luminosity: $\pm${100 * norm:.1f}%" if norm else "no separate norm. error"),
                transform=ax.transAxes, ha="right", color=MUTED, fontsize=7.5)
        ax.set(xscale="log", xlabel=r"$p_T^{jet}$ [GeV]", ylabel=r"jet $R_{AA}$", ylim=(0, 1.2))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.axhline(1, color=MUTED, lw=0.8)
        ax.legend(frameon=False, fontsize=6.5, loc="lower left", bbox_to_anchor=(0, 0.08))

    ax = axes.flat[len(names)]
    labels = ["charged hadrons (CMS)"] + names
    values = [hadrons] + [jets[name]["main"] for name in names]
    y = np.arange(len(labels))[::-1]
    ax.axvspan(alpha_had - hadrons["error"], alpha_had + hadrons["error"], color=ORANGE, alpha=0.2, lw=0)
    for yk, value, label in zip(y, values, labels):
        ax.errorbar(value["alpha_max"], yk, xerr=value["error"], fmt="o", color=ORANGE if label.startswith("charged") else BLUE, ms=5, lw=1.5)
        extra = "" if label.startswith("charged") else (f"   $\\Delta\\alpha_{{max}}$ = {comparison[label]['difference']:+.3f} $\\pm$ "
                                                        f"{comparison[label]['error']:.3f}")
        ax.text(1.02, yk, extra, transform=ax.get_yaxis_transform(), va="center", fontsize=7.5, color=MUTED, in_layout=False)  # Else it widens the first column
    ax.set_yticks(y, labels, fontsize=8)
    ax.set(xlabel=r"$\alpha_{max}$ (error: data and simulation)")
    for a in axes.flat[len(names) + 1:]:
        a.set_visible(False)
    for a in axes.flat[:len(names) + 1]:
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(colors=MUTED, labelcolor=INK)
    tmp = f"{path}.tmp.png"
    fig.savefig(tmp, dpi=150)
    plt.close(fig)
    os.replace(tmp, path)
