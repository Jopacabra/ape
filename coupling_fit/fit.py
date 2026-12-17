"""
Fit of the coupling g to R_AA, from the chunks written by generate.py.

Model: R_AA in the pT bins of the data, as the ratio of the weighted yields of the same hard events with and without medium. The
simulated points, all pT bins at three couplings, are described by one smooth surface with five parameters,

    -ln R_AA = exp(t0 + t1 x + t2 x^2) (g / g0)^(t3 + t4 x),    x = ln(pT / 50 GeV),    g0: the middle coupling.

It goes to R_AA = 1 without coupling. The power is expected, because -ln R_AA grows about like the energy loss, which goes like ~g^5.4
in this model. An interpolation in g for every bin separately would have 36 parameters, follow the noise, and bias g. Whether the
surface describes the simulation is reported as "surface": chi^2 per degree of freedom. Then g is the only parameter in the fit to the data.

chi^2(g) = r^T C^-1 r with r = ln R_data - ln R_model(g). Relative errors make C independent of the model, which avoids the bias of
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

G_STEP = 0.002
# Weak prior on the parameters of the surface (mean, width). Only matters as long as there are few events.
PRIOR = np.array([[np.log(0.4), 1.5], [-0.5, 1.5], [0.0, 1.0], [5.0, 2.0], [0.0, 1.0]])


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
def load_chunks(directory, cases, n_chunks):
    """
    Weights (N,) and yields {case: (N, bins)} of the events that all cases have, out of the first n_chunks chunks. Events whose
    hadronization failed in one of the cases are left out of all of them, and so are events that are not the same hard event in all
    cases, which should not happen. Also returns a summary of problems.
    """
    weights, yields = [], {case: [] for case in cases}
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
        for case, f in zip(cases, files):
            yields[case].append(f["yields"][ok])
    if not weights:
        raise RuntimeError("No complete chunks yet.")
    if info["different_hard_events"] > 0.01 * info["events"]:
        raise RuntimeError(f"{info['different_hard_events']} events are not the same hard events in all cases. Do not trust this output.")
    return np.concatenate(weights), {case: np.concatenate(y) for case, y in yields.items()}, info


def case_name(g):
    return f"g{g:.3f}"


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
    """Smooth description of the simulated R_AA in pT and g, for the central values and for every bootstrap replica."""
    def __init__(self, data, nodes, R, replicas):
        self.nodes, self.x = np.asarray(nodes, dtype=float), 0.5 * np.log(data["lo"] * data["hi"]) - np.log(50.0)
        low, high = np.nanpercentile(np.where(np.isfinite(replicas), replicas, np.nan), [15.87, 84.13], axis=0)
        self.sigma = 0.5 * (high - low)
        usable = np.isfinite(R) & np.isfinite(self.sigma) & (self.sigma > 0) & np.isfinite(replicas).all(axis=0)
        if usable.sum() < len(PRIOR) + 3:
            raise RuntimeError("Too few events for a fit.")
        design = self._design(self.nodes)[usable]
        sigma = self.sigma[usable]

        def solve(points, start):
            def residuals(t):
                return np.concatenate([(np.exp(-np.exp(np.minimum(design @ t, 5.0))) - points) / sigma, (t - PRIOR[:, 0]) / PRIOR[:, 1]])
            return least_squares(residuals, start, x_scale=PRIOR[:, 1])
        best = solve(R[usable], PRIOR[:, 0])
        self.theta = best.x
        self.replicas = np.array([solve(r[usable], best.x).x for r in replicas])
        self.chi2, self.ndf = float((best.fun[:-len(PRIOR)] ** 2).sum()), int(usable.sum()) - len(PRIOR)

    def _design(self, g):
        """(len(g), bins, parameters)"""
        y, x = np.meshgrid(np.log(np.atleast_1d(g) / self.nodes[1]), self.x, indexing="ij")
        return np.stack([np.ones_like(x), x, x ** 2, y, x * y], axis=-1)

    def ln_RAA(self, g, theta):
        """theta (n, parameters) -> (n, len(g), bins)"""
        return -np.exp(np.einsum("gbp,np->ngb", self._design(g), np.atleast_2d(theta)))


#######
# Fit #
#######
def fit(data, surface, length, part=None):
    """
    Best g for one correlation length, from the bins `part` (mask, default: all). Returns a dict with g, its errors, chi^2, whether g
    lies within the simulated couplings, and the curve of chi^2.

    Errors: "error_data" propagates the covariance of the data through the fit. "error_simulation" is the spread of the fits to the
    bootstrap replicas. "error" is the sum in quadrature.
    """
    part = np.ones(len(data["R"]), dtype=bool) if part is None else part
    data = {key: value[part] for key, value in data.items()}
    nodes, C_data, ln_data = surface.nodes, data_covariance(data, length), np.log(data["R"])
    step = nodes[1] - nodes[0]
    scanned = np.arange(max(nodes[0] - 2 * step, 0.1), nodes[-1] + 2 * step + 0.5 * G_STEP, G_STEP)
    curve = lambda g, theta: surface.ln_RAA(g, theta)[:, :, part]

    def chi2_of(theta, inverse):
        r = ln_data - curve(scanned, theta)
        return np.einsum("ngb,ngb->ng", r @ inverse, r)

    g = nodes[1]
    for _ in range(3):  # The error of the simulation depends on g
        inverse = np.linalg.inv(C_data + np.cov(curve(g, surface.replicas)[:, 0], rowvar=False))
        chi2 = chi2_of(surface.theta, inverse)[0]
        g = scanned[np.argmin(chi2)]
    slope = (curve(g + G_STEP, surface.theta) - curve(g - G_STEP, surface.theta))[0, 0] / (2 * G_STEP)
    estimator = inverse @ slope / (slope @ inverse @ slope)  # d g / d ln R_data
    error_data = np.sqrt(estimator @ C_data @ estimator)
    best = np.concatenate([scanned[np.argmin(chi2_of(theta, inverse), axis=1)]
                           for theta in np.array_split(surface.replicas, max(len(surface.replicas) // 100, 1))])
    error_simulation = best.std(ddof=1)
    return {"g": round(float(g), 6), "error": float(np.hypot(error_data, error_simulation)), "error_data": float(error_data),
            "error_simulation": float(error_simulation), "chi2": float(chi2.min()), "ndf": int(part.sum()) - 1,
            "interpolated": bool(nodes[0] <= g <= nodes[-1]), "curve": (scanned, chi2)}


def fit_all(directory, nodes, n_chunks, settings, data_path):
    """Fit in the main range, with other correlation lengths, and in the range for the cross-check. Returns results and plot data."""
    s = settings["fit"]
    data = load_data(data_path, *s["PT_RANGE"])
    weights, yields, info = load_chunks(directory, ["pp"] + [case_name(g) for g in nodes], n_chunks)
    R, replicas = simulated_RAA(weights, yields, s["BOOTSTRAP_REPLICAS"], np.random.default_rng(1))
    surface = Surface(data, nodes, R, replicas)
    lo, hi = s["PT_RANGE_CROSS_CHECK"]
    part = (data["lo"] >= lo - 1e-6) & (data["hi"] <= hi + 1e-6)
    result = {"couplings": [float(g) for g in nodes], "simulation": info,
              "surface": {"chi2": surface.chi2, "ndf": surface.ndf, "parameters": surface.theta.tolist(),
                          "errors": surface.replicas.std(axis=0, ddof=1).tolist()},
              "main": fit(data, surface, s["SYS_CORRELATION_LENGTH"]),
              "other_lengths": {str(length): fit(data, surface, float(length)) for length in s["OTHER_CORRELATION_LENGTHS"]},
              "cross_check": fit(data, surface, s["SYS_CORRELATION_LENGTH"], part)}
    return result, {"data": data, "R": R, "surface": surface}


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
    best = surface.ln_RAA(main["g"], surface.theta)[0, 0]
    spread = surface.ln_RAA(main["g"], surface.replicas)[:, 0].std(axis=0, ddof=1)
    left.fill_between(center, np.exp(best - spread), np.exp(best + spread), color=BLUE, alpha=0.2, lw=0)
    left.plot(center, np.exp(best), color=BLUE, lw=2, label=f"APE, g = {main['g']:.2f} (band: simulation)")
    for k, (g, style, marker, shift) in enumerate(zip(nodes, (":", "--", "-."), "v^s", (0.97, 1.0, 1.03))):
        left.plot(center, np.exp(surface.ln_RAA(g, surface.theta)[0, 0]), color=MUTED, lw=1, ls=style)
        left.errorbar(center * shift, R[k], yerr=surface.sigma[k], color=MUTED, lw=0.8, fmt=marker, ms=4, alpha=0.8,
                      label=f"APE, g = {g:.1f}")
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
        g, chi2 = part["curve"]
        right.plot(g, chi2 - chi2.min(), color=color, lw=2, label=rf"{pT[0]:.0f} - {pT[1]:.0f} GeV: "
                   rf"$g = {part['g']:.2f} \pm {part['error']:.2f}$, $\chi^2$ / ndf = {part['chi2']:.1f} / {part['ndf']}")
    for g in nodes:
        right.axvline(g, color=GRID, lw=1, zorder=0)
    right.axhline(1, color=MUTED, lw=0.8)
    right.set(xlabel="g (vertical lines: simulated)", ylabel=r"$\chi^2 - \chi^2_{min}$", ylim=(0, 8),
              xlim=(nodes[0] - 0.2, nodes[-1] + 0.2))
    right.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1))
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED, labelcolor=INK)
    tmp = f"{path}.tmp.png"
    fig.savefig(tmp, dpi=150)
    plt.close(fig)
    os.replace(tmp, path)
