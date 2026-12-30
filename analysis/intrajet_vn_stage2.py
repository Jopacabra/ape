import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

# run_analysis.py sets the APE_* variables, for its run; without them the values here apply
label = os.environ.get("APE_LABEL", "DukeAvg PbPb 30-50%")


# Statistics settings
n_bootstrap_samples = 1000      # plenty for a standard error
bootstrap_method = "boot"       # "boot" (vectorized) or "analytic" (delta method, O(N))
boot_max_elems = 2_000_000      # caps memory per bootstrap batch

# Jet cuts
jet_minpt = 20.0
jet_maxpt = 200.0
rap_min_jet_axis = 0.0
rap_max_jet_axis = 0.5
phi_fence_jet_axis = 0.4
fence_y = True
min_constituents = 2
# jet-finder settings used only in the plot title
R_list = [0.4, 0.75, 1.0]      # jet radii to overlay (v1 only)
R_colors = ["r", "g", "b"]    # one colour per R
rap_min_jet_finder = 0.0
rap_max_jet_finder = 2

# Binning
cut_by = "pt"
pTmin_vn = 40.0
pTmax_vn = 200.0
num_pt_bins = 8
spacing = "lin"
xmin_vn = 0.2
xmax_vn = 1
num_x_bins = 5

flow = "x"
refaxis = "jet"
event_type = "dijet"
plot_group = "diff"
ratio_band = "percentile"   # "percentile" (68% interval, robust) or "std"

feature_dir = os.environ.get("APE_FEATURE_DIR", f"intrajet_vn_{flow}_features_tauf_shower/")
plot_dir = os.environ.get("APE_PLOT_DIR", "")

# Storage for plotting
v_jet_pts, v_jet_ys, v_jet_phis = [], [], []
m_jet_pts, m_jet_ys, m_jet_phis = [], [], []
bin_vals_v1, bin_errs_v1, bin_vals_v2, bin_errs_v2, bin_vals_v3, bin_errs_v3 = [], [], [], [], [], []
v_bin_vals_v1, v_bin_errs_v1, v_bin_vals_v2, v_bin_errs_v2, v_bin_vals_v3, v_bin_errs_v3 = [], [], [], [], [], []

flow_i = 0
color = ["r", "g", "b", "m"]

# ---------- statistics ----------
def weighted_mean_err_analytic(X, w):
    """X: (N,k). Weighted mean and delta-method SE (ratio estimator)."""
    sw = w.sum()
    m = (w[:, None] * X).sum(0) / sw
    se = np.sqrt(((w[:, None] * (X - m)) ** 2).sum(0)) / sw
    return m, se

def weighted_mean_err_boot(X, w, B, rng):
    """Vectorized paired bootstrap; the same resample indices are shared by all columns of X."""
    N = len(w)
    batch = max(1, boot_max_elems // N)
    means, done = [], 0
    while done < B:
        nb = min(batch, B - done)
        idx = rng.integers(0, N, size=(nb, N))
        ww = w[idx]                                   # (nb, N)
        num = np.einsum("bn,bnk->bk", ww, X[idx])     # (nb, k)
        means.append(num / ww.sum(1)[:, None])
        done += nb
    means = np.concatenate(means)
    return means.std(axis=0, ddof=1)

def weighted_mean_boot_reps(X, w, B, rng):
    """Vectorized paired bootstrap; returns replicate weighted means, shape (B, k)."""
    N = len(w)
    batch = max(1, boot_max_elems // N)
    means, done = [], 0
    while done < B:
        nb = min(batch, B - done)
        idx = rng.integers(0, N, size=(nb, N))
        ww = w[idx]
        num = np.einsum("bn,bnk->bk", ww, X[idx])
        means.append(num / ww.sum(1)[:, None])
        done += nb
    return np.concatenate(means)

def bin_stats(X, w, rng):
    """Returns (mean[k], se[k], reps[B,k] or None)."""
    ok = ~np.isnan(X).any(axis=1)
    X, w = X[ok], w[ok]
    if len(w) < 2:
        return [np.nan] * 3, [np.nan] * 3, None
    X = X.astype(np.float64)
    m, se_an = weighted_mean_err_analytic(X, w)
    if bootstrap_method == "analytic":
        return m, se_an, None
    reps = weighted_mean_boot_reps(X, w, n_bootstrap_samples, rng)
    return m, reps.std(axis=0, ddof=1), reps

# ---------- binning ----------
if cut_by == "pt":
    if spacing == "lin":
        cut_bins = np.linspace(pTmin_vn, pTmax_vn, num_pt_bins + 1)
    else:
        cut_bins = np.logspace(np.log10(pTmin_vn), np.log10(pTmax_vn), num_pt_bins + 1)
else:
    cut_bins = np.linspace(xmin_vn, xmax_vn, num_x_bins + 1)

rng = np.random.default_rng()
K = 0   # index of the harmonic to plot: 0 -> v1


# ---------- per-R analysis ----------
def analyze(R):
    out = {}
    for case in ["v", "m"]:      # v = pp, m = AA
        T = np.load(os.path.join(feature_dir, f"jets_{case}_R{R}.npy"))
        pt, y, phi, nconst = T["pt"], T["y"], T["phi"], T["nconst"]
        n0 = len(T)

        phim = np.mod(phi, np.pi / 2)
        cuts = [
            ("too small pT",  pt < jet_minpt),
            ("too large pT",  pt > jet_maxpt),
            ("too small phi", phim < phi_fence_jet_axis / 2),
            ("too large phi", fence_y & (phim > np.pi / 2 - phi_fence_jet_axis / 2)),
            ("too small rap", np.abs(y) < rap_min_jet_axis),
            ("too large rap", np.abs(y) > rap_max_jet_axis),
            ("too few constituents", nconst < min_constituents),
        ]
        alive = np.ones(n0, bool)
        for name, bad in cuts:
            hit = alive & bad
            print(f"[R={R}] Number of {name} {case} jets: {hit.sum()}")
            alive &= ~bad
        print(f"[R={R}] just right {case} jets: {alive.sum()} (of {n0} stored)")

        T = T[alive]
        w = T["w"]
        X = np.column_stack([T["v1"], T["v2"], T["v3"]])
        domain = T["pt"] if (cut_by == "pt" or event_type == "dijet") else T["pt"] / T["gamma_pt"]

        vals, errs, reps_list = [], [], []
        for lo, hi in zip(cut_bins[:-1], cut_bins[1:]):
            sel = (domain > lo) & (domain < hi)
            m, se, reps = bin_stats(X[sel], w[sel], rng)
            vals.append(m[K]); errs.append(se[K])
            reps_list.append(None if reps is None else reps[:, K])
        out[case] = dict(vals=np.array(vals), errs=np.array(errs), reps=reps_list,
                         pt=T["pt"], y=T["y"], phi=T["phi"], w=w)
    return out


def ratio_v1(res):
    """Ratio AA/pp for the chosen harmonic, with band. Returns (ratio, lo, hi)."""
    AA, PP = res["m"]["vals"], res["v"]["vals"]
    AAe, PPe = res["m"]["errs"], res["v"]["errs"]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = AA / PP
        err = np.abs(r) * np.sqrt((AAe / AA) ** 2 + (PPe / PP) ** 2)   # linear fallback
    lo, hi = r - err, r + err
    for b in range(len(r)):
        ra, rp = res["m"]["reps"][b], res["v"]["reps"][b]
        if ra is None or rp is None:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            rr = ra / rp
        rr = rr[np.isfinite(rr)]
        if len(rr) < 2:
            continue
        if ratio_band == "std":
            e = rr.std(ddof=1)
            lo[b], hi[b] = r[b] - e, r[b] + e
        else:
            lo[b], hi[b] = np.percentile(rr, [15.865, 84.135])
        sig = abs(PP[b]) / PPe[b]
        if sig < 3:
            print(f"WARNING: bin {b}: pp v1 mean is only {sig:.1f} sigma from 0; ratio poorly defined")
    return r, lo, hi


results = {R: analyze(R) for R in R_list}


# ---------- in-plot label ----------
def inplot_label(ax, lines, x=0.04, y=0.96, dy=0.075, fs=9):
    """lines: list of (text, dict(weight=..., fontsize=...)) stacked top-down."""
    for k, (txt, kw) in enumerate(lines):
        kw = {"fontsize": fs, **kw}
        ax.text(x, y - k * dy, txt, transform=ax.transAxes,
                ha="left", va="top", **kw)


# ---------- plot ----------
cut_bin_cents = (cut_bins[1:] + cut_bins[:-1]) / 2
fig = plt.figure(figsize=(7, 5))
axis = fig.add_subplot()

if plot_group in ("ratio",):
    axis.axhline(1, color="black", lw=1.5, ls="--", zorder=1, alpha=0.5)
    ylabel = r"AA / pp $\langle v_1\rangle$"
else:
    axis.axhline(0, color="black", lw=1.5, ls="--", zorder=1, alpha=0.5)
    ylabel = r"$\langle v_1\rangle$" if plot_group != "diff" else r"$\Delta \langle v_1\rangle$ (AA $-$ pp)"

def draw(x, y, lo, hi, c, ls, lab, mk="o"):
    axis.plot(x, y, marker=mk, ms=7, ls=ls, color=c, lw=2, label=lab, zorder=3)
    axis.fill_between(x, lo, hi, color=c, alpha=0.25, zorder=2)

for R, c in zip(R_list, R_colors):
    res = results[R]
    AA, AAe, PP, PPe = res["m"]["vals"], res["m"]["errs"], res["v"]["vals"], res["v"]["errs"]
    lab = rf"$R$ = {R}"
    if plot_group == "ratio":
        r, lo, hi = ratio_v1(res)
        draw(cut_bin_cents, r, lo, hi, c, "-", lab)
    elif plot_group == "diff":
        d, de = AA - PP, np.sqrt(AAe**2 + PPe**2)
        draw(cut_bin_cents, d, d - de, d + de, c, "-", lab)
    elif plot_group == "m":
        draw(cut_bin_cents, AA, AA - AAe, AA + AAe, c, "-", lab)
    elif plot_group == "v":
        draw(cut_bin_cents, PP, PP - PPe, PP + PPe, c, "-", lab)
    elif plot_group == "both":
        draw(cut_bin_cents, PP, PP - PPe, PP + PPe, c, ":", rf"pp, {lab}")
        draw(cut_bin_cents, AA, AA - AAe, AA + AAe, c, "-", rf"AA, {lab}")

axis.set_ylabel(ylabel, fontsize=10)
axis.set_xlabel(r"$x_j$" if cut_by == "x" else r"Jet $p_T$ (GeV)", fontsize=10)

fence_txt = rf"$\phi$ fence = {phi_fence_jet_axis}" #+ (", fence $y$" if fence_y else "")
inplot_label(axis, [
    ("APE Work in Progress", dict(weight="bold", fontsize=11)),
    (rf"Pb-Pb vs pp, {label}", {}),
    (rf"anti-$k_{{T}}$, ${jet_minpt:g} < p_{{T}}^{{jet}} < {jet_maxpt:g}$ GeV, "
     rf"${rap_min_jet_axis:g} < |y_{{jet}}| < {rap_max_jet_axis:g}$", {}),
    (rf"$N_{{const}} \geq {min_constituents}$, "
     rf"${rap_min_jet_finder:g} < |y_{{const}}| < {rap_max_jet_finder:g}$", {}),
    (fence_txt, {}),
])

# ---- ALICE/CMS-like axes styling ----
axis.legend(fontsize=10, loc="upper right", frameon=False)
axis.xaxis.set_minor_locator(AutoMinorLocator())
axis.yaxis.set_minor_locator(AutoMinorLocator())
axis.tick_params(which="both", direction="in", top=True, right=True)
axis.tick_params(which="major", length=6)
axis.tick_params(which="minor", length=3)
axis.set_ylim(-0.002, 0.065)

money_fname = os.path.join(plot_dir, f"intrajet_v1_{refaxis}axis_jet{cut_by}_{plot_group}.png")
fig.savefig(money_fname, dpi=150, bbox_inches="tight")
print(f"Saved to: {money_fname}")


# ---------- diagnostic histograms (first R only) ----------
r0 = results[R_list[0]]
v, m = r0["v"], r0["m"]

def hist_fig(name, xv, xm, xlabel, bins=100, ylabel=None, weights=False):
    f = plt.figure(figsize=(8, 6)); a = f.add_subplot()
    a.hist(xv, bins=bins, color="g", alpha=0.5, label="pp", weights=v["w"] if weights else None)
    a.hist(xm, bins=bins, color="r", alpha=0.5, label="AA", weights=m["w"] if weights else None)
    a.set_xlabel(xlabel)
    if ylabel: a.set_ylabel(ylabel)
    a.set_title(rf"$R$ = {R_list[0]}", fontsize=10)
    a.legend()
    f.savefig(os.path.join(plot_dir, name), dpi=150, bbox_inches="tight", pad_inches=0.05)

pt_bins = np.linspace(10, 120, 30)
hist_fig("vn_rap_hist.png", v["y"], m["y"], r"$y_r$")
hist_fig("vn_phi_hist.png", v["phi"], m["phi"], r"$\phi$")
hist_fig("vn_pT_hist_stat.png", v["pt"], m["pt"], r"jet $p_T$", pt_bins, r"$N$ Statistical")
hist_fig("vn_pT_hist_phys.png", v["pt"], m["pt"], r"jet $p_T$", pt_bins, r"$N$ Physical", weights=True)
