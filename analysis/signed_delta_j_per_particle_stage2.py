# Stage 2 of the signed per-particle deflection: cuts, binning, paired bootstrap and the plot. See stage 1 for the modes.
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MaxNLocator

np.seterr(divide="ignore", invalid="ignore")

# run_analysis.py sets the APE_* variables, for its run; without them the values here apply
feature_dir = os.environ.get("APE_FEATURE_DIR", "sdjpp_features_taufshower/")
plot_dir = os.environ.get("APE_PLOT_DIR", "")
mode = "truth"                # "truth" or "embedded": the subdirectory of feature_dir written by stage 1
particles = None              # which particles of a jet (None: "constituents" in truth mode, "cone_minus_mean" embedded):
                              # "constituents": anti-kT constituents (embedded: after constituent subtraction, biased,
                              #     see stage 1); "cone": all particles within R of the axis (truth: ~ the constituents;
                              #     embedded: hard and soft, not subtracted); "cone_minus_mean" (embedded): the cone minus
                              #     the mean soft content of the same cone over all oversamples of the medium
label = os.environ.get("APE_LABEL", "30-50% Cent.")

# Statistics
n_bootstrap_samples = 1000
bootstrap_band = "std"        # error bars = std of replicates
# The replicates resample hard events (hard_label), the same draw for m and v and for every R, so that the m/v ratio
# and the R dependence keep their correlations.

# Jet cuts
jet_minpt = 40.0
jet_maxpt = 160.0
rap_min_jet_axis = 0.0
rap_max_jet_axis = 0.3
phi_fence_jet_axis = 0.4      # jets within phi_fence/2 of the in-plane axis (and, fence_y, the out-of-plane axis) of
fence_y = True                # psi2 are dropped: there the sign of Delta j is undefined
R_list = [0.4, 0.75, 1.0]
# jet-finder settings, used only in the plot title
rap_min_jet_finder = 0.0  # LABEL ONLY
rap_max_jet_finder = 2.0  # LABEL ONLY

# Constituent cuts -- jets are constructed with constituents > 1 GeV. This does not change jet def.
cons_minpt = 1.0              # minimum constituent pT (GeV); 0 = no cut -- up to cut in stage 1.

# Binning: Delta j in [-R, R] for each R, n_bins_per_side bins on each side. Constituents beyond R (a softer subjet
# merged off the WTA axis: ~0.1% in pp) are dropped and counted, and so is the particle on the WTA axis (Delta j = 0
# exactly, one per jet; it used to fall into the bin just below 0). cone_minus_mean: n_bins_per_side must divide stage
# 1's cone_bins_per_side, cons_minpt must be one of its soft_mean_thresholds.
n_bins_per_side = 6
bin_in_jet_x = False          # False: normalized dN/d(dj) vs aco.  True: mean dj vs jet_x
jet_x_bins = np.linspace(0.0, 1.0, 10 + 1)
jet_x_min, jet_x_max = 0.0, 1.0

event_type = "dijet"
deflection_dir = "phi"
plot_group = "ratio"           # "ratio", "diff", "both", "m", or "v"
xmax = max(R_list)
xmin = -xmax
flow_i = 0
colors = ["r", "g", "b", "m"]

# Asymmetry (lower) panel
show_asym_panel = True
diff_norm = "pp"               # "diff" only: "pp" -> (D+ - D-)/(f_pp+ + f_pp-);  "self" -> (D+ - D-)/(D+ + D-)
asym_mirror = False            # also draw the (redundant) antisymmetric copy at -|Δj|


def aco_edges(R):
    return np.linspace(-R, R, 2 * n_bins_per_side + 1)


def asym_edges_of(R):
    return jet_x_bins if bin_in_jet_x else np.linspace(0.0, R, n_bins_per_side + 1)


# ---------- per-jet bin matrices ----------
def bin_index(vals, edges):
    """(lo, hi] binning like the original. Returns -1 for out of range / NaN."""
    b = np.searchsorted(edges, vals, side="left") - 1
    b[(b < 0) | (b >= len(edges) - 1) | np.isnan(vals)] = -1
    return b


def particles_of(jets, n, defl_flat, cpt_flat, keep):
    """Delta j of the particles (pT >= cons_minpt) of the kept jets, and the index of their jet among the kept ones."""
    jet_of = np.repeat(np.arange(len(jets)), n)
    cm = keep[jet_of] & (cpt_flat >= cons_minpt)
    return defl_flat[cm].astype(np.float64), (np.cumsum(keep) - 1)[jet_of[cm]]


def build_matrices(jets, parts, keep, edges, dense=None):
    """
    Returns A (Nj, nb) and D (Nj, nb) or None, such that for a multiplicity vector m:
       aco mode: value = (m@A) / ((m@A).sum() * delta)
       xj mode:  value = (m@A) / (m@D)       (weighted mean dj per particle)
    parts: [(defl, jet index)] of the kept jets' particles; dense: (Nj, nb) counts to subtract (mean soft), or None.
    Particles on the axis (Δj == 0 exactly) are left out.
    """
    nk, nb = int(keep.sum()), len(edges) - 1
    w = jets["w"][keep]
    if not bin_in_jet_x:
        C = np.zeros(nk * nb)
        for a, ji in parts:
            b = bin_index(a, edges)
            ok = (b >= 0) & (a != 0)
            C += np.bincount(ji[ok] * nb + b[ok], minlength=nk * nb)
        C = C.reshape(nk, nb)
        if dense is not None:
            C = C - dense
        return w[:, None] * C, None

    if dense is not None:
        raise NotImplementedError("bin_in_jet_x with cone_minus_mean")
    S = np.zeros(nk); cnt = np.zeros(nk)
    for a, ji in parts:
        ok = ~np.isnan(a) & (a != 0)
        S += np.bincount(ji, weights=np.where(ok, a, 0.0), minlength=nk)
        cnt += np.bincount(ji, weights=ok.astype(float), minlength=nk)
    jb = bin_index(jets["x"][keep].astype(np.float64), edges)
    ok = jb >= 0
    A = np.zeros((nk, nb)); D = np.zeros((nk, nb))
    rows = np.where(ok)[0]
    A[rows, jb[ok]] = (w * S)[ok]
    D[rows, jb[ok]] = (w * cnt)[ok]
    return A, D


def build_pm(jets, parts, keep, edges, dense_pn=None):
    """
    Per-jet weighted counts of particles with Δj > 0 (P) and Δj < 0 (N), shape (Nkept, nb+1).
    Binned in folded |Δj| (or parent-jet x_j); last column = integral over all bins. dense_pn: (P, N) counts to
    subtract, (Nkept, nb) each, or None. Δj == 0 exactly goes to neither side.
    """
    nk, nb = int(keep.sum()), len(edges) - 1
    w = jets["w"][keep].astype(np.float64)
    P = np.zeros((nk, nb)); N = np.zeros((nk, nb))
    for a, ji in parts:
        if bin_in_jet_x:
            b = bin_index(jets["x"][keep].astype(np.float64), edges)[ji]
        else:
            b = bin_index(np.abs(a), edges)

        def counts(sel):
            return np.bincount(ji[sel] * nb + b[sel], minlength=nk * nb).reshape(nk, nb).astype(float)

        P += counts((a > 0) & (b >= 0))
        N += counts((a < 0) & (b >= 0))
    if dense_pn is not None:
        P, N = P - dense_pn[0], N - dense_pn[1]
    with_total = lambda C: w[:, None] * np.column_stack([C, C.sum(axis=1)])
    return with_total(P), with_total(N)


def estimate(A, D, m, delta):
    num = m @ A
    if D is None:
        return num / (num.sum() * delta)
    return num / (m @ D)


# ---------- load, cut, bin ----------
for R in R_list:
    assert np.allclose(aco_edges(R), -aco_edges(R)[::-1])
rng = np.random.default_rng()
fdir = os.path.join(feature_dir, mode)


def load(case, R, name):
    return np.load(os.path.join(fdir, f"{name}_{case}_{R}_{deflection_dir}.npy"))


def analyze(case, R):
    jets = load(case, R, "jets")
    defl, cpt = load(case, R, "defl"), load(case, R, "cpt")
    pt, eta = jets["pt"], jets["eta"]
    phim = np.mod(jets["phi_rel"], np.pi / 2)            # azimuth relative to psi2, folded

    cuts = [
        ("too small pT",  pt < jet_minpt),
        ("too large pT",  pt > jet_maxpt),
        ("too small phi", phim < phi_fence_jet_axis / 2),
        ("too large phi", bool(fence_y) & (phim > np.pi / 2 - phi_fence_jet_axis / 2)),
        ("too small rap", np.abs(eta) < rap_min_jet_axis),
        ("too large rap", np.abs(eta) > rap_max_jet_axis),
    ]
    alive = np.ones(len(jets), bool)
    print(f"\n=== R={R} case={case} mode={mode} ===  ({len(jets)} stored jets)")
    for name, bad in cuts:
        print(f"  {name:<14}: {(alive & bad).sum()}")
        alive &= ~bad
    keep = alive
    print(f"  Accepted jets : {keep.sum()}")

    use = particles or ("cone_minus_mean" if mode == "embedded" else "constituents")
    if use == "constituents":
        parts = [particles_of(jets, jets["n"], defl, cpt, keep)]
    elif use in ("cone", "cone_minus_mean"):
        parts = [particles_of(jets, jets["n_cone"], load(case, R, "defl_cone"), load(case, R, "cpt_cone"), keep)]
    else:
        raise ValueError(use)
    a = parts[0][0]
    n_cut = np.bincount(parts[0][1], minlength=int(keep.sum()))
    print(f"  Particles: {use}")
    print(f"  Mean particles (pT>={cons_minpt}): {n_cut.mean():.2f}")
    print(f"  Fraction N<=2    : {(n_cut <= 2).mean():.2f}")
    print(f"  Beyond |Δj| = R (dropped): {np.mean(np.abs(a) > R):.3%};  on the axis, Δj = 0 (dropped): "
          f"{np.mean(a == 0):.2%}")

    edges = jet_x_bins if bin_in_jet_x else aco_edges(R)
    delta = edges[1] - edges[0]
    dense = dense_pn = None
    if use == "cone_minus_mean":
        if mode != "embedded":
            raise ValueError("cone_minus_mean needs the embedded features")
        import json
        with open(os.path.join(fdir, f"stats_{case}_{R}_{deflection_dir}.json")) as fh:
            st = json.load(fh)
        thresholds, nside = st["soft_mean_thresholds"], st["cone_bins_per_side"]
        if cons_minpt not in thresholds or nside % n_bins_per_side:
            raise ValueError(f"cone_minus_mean: cons_minpt in {thresholds}, n_bins_per_side dividing {nside}")
        fine = load(case, R, "soft_mean")[keep, thresholds.index(cons_minpt)].astype(np.float64)   # (Nk, 2 nside)
        g = nside // n_bins_per_side
        dense = fine.reshape(len(fine), 2 * n_bins_per_side, g).sum(axis=2)
        dense_pn = (fine[:, nside:].reshape(len(fine), n_bins_per_side, g).sum(axis=2),
                    fine[:, :nside][:, ::-1].reshape(len(fine), n_bins_per_side, g).sum(axis=2))
        print(f"  Mean soft particles in the cone (subtracted): {fine.sum(axis=1).mean():.2f}")
    A, D = build_matrices(jets, parts, keep, edges, dense)
    P, N = build_pm(jets, parts, keep, asym_edges_of(R), dense_pn)
    return dict(A=A, D=D, P=P, N=N, delta=delta, labels=jets["label"][keep]), jets[keep]


data, kept = {}, {}
for R in R_list:
    data[R], kept[R] = {}, {}
    for case in ["v", "m"]:
        data[R][case], kept[R][case] = analyze(case, R)

# Paired bootstrap: one multiplicity per hard event (label), shared by m, v and all R
labels, inverse = np.unique(np.concatenate([d["labels"] for dR in data.values() for d in dR.values()]),
                            return_inverse=True)
offsets = np.cumsum([0] + [len(d["labels"]) for dR in data.values() for d in dR.values()])
mult = rng.multinomial(len(labels), np.full(len(labels), 1.0 / len(labels)), size=n_bootstrap_samples).astype(float)
res = {}
k = 0
for R in R_list:
    res[R] = {}
    for case in ["v", "m"]:
        d = data[R][case]
        idx = inverse[offsets[k]:offsets[k + 1]]
        k += 1
        ones = np.ones(len(idx))
        m = mult[:, idx]                                   # (B, Nj)
        num = m @ d["A"]
        reps = num / (num.sum(axis=1, keepdims=True) * d["delta"]) if d["D"] is None else num / (m @ d["D"])
        central = estimate(d["A"], d["D"], ones, d["delta"])
        res[R][case] = dict(central=central, reps=reps, err=np.nanstd(reps, axis=0, ddof=1),
                            cp=ones @ d["P"], cn=ones @ d["N"], bp=m @ d["P"], bn=m @ d["N"])
print(f"\nbootstrap: {n_bootstrap_samples} replicates over {len(labels)} hard events")

# ---------- derived quantities ----------
groups = ["m", "v"] if plot_group == "both" else [plot_group]
style = {"m": ("-", " Pb-Pb"), "v": ("--", " pp"), "ratio": ("-", ""), "diff": ("-", "")}

def finite_std(b):
    b = np.where(np.isfinite(b), b, np.nan)
    return np.nanstd(b, axis=0, ddof=1)

def top_value(R, g, key):
    m, v = res[R]["m"][key], res[R]["v"][key]
    if g == "ratio": return m / v
    if g == "diff":  return m - v
    if g == "m":     return m
    if g == "v":     return v
    raise ValueError(g)

def top_series(R):
    return [(g, top_value(R, g, "central"), finite_std(top_value(R, g, "reps")), *style[g])
            for g in groups]

# asymmetry: f± = N± / N_total (bin width cancels in every quantity below)
def normalize(p, n):
    tot = np.asarray(p[..., -1] + n[..., -1])[..., None]
    return p / tot, n / tot

def asym_value(R, g, key):
    """key = 'c' (central) or 'b' (bootstrap). Returns (..., nb+1); last entry = integrated."""
    m, v = res[R]["m"], res[R]["v"]
    mp, mn = normalize(m[key + "p"], m[key + "n"])
    vp, vn = normalize(v[key + "p"], v[key + "n"])
    if g == "m":
        return (mp - mn) / (mp + mn)
    if g == "v":
        return (vp - vn) / (vp + vn)
    if g == "ratio":
        rp, rn = mp / vp, mn / vn
        return (rp - rn) / (rp + rn)
    if g == "diff":
        dp, dn = mp - vp, mn - vn
        out = (dp - dn) / ((vp + vn) if diff_norm == "pp" else (dp + dn))
        if diff_norm == "self":
            out[..., -1] = np.nan          # integrated D+ + D- == 0 by construction
        return out
    raise ValueError(g)

def asym_series(R):
    return [(g, asym_value(R, g, "c"), finite_std(asym_value(R, g, "b")), *style[g])
            for g in groups]

# ---------- plot ----------
def centers(e):
    return (e[1:] + e[:-1]) / 2
x_label = r'jet $x_j$' if bin_in_jet_x else r'$\Delta j$ (rad)'
y_label_n = r'Mean $\Delta j$ (rad)' if bin_in_jet_x else r'(1/N)dN/d$\Delta j$'
plot_xmin = jet_x_min if bin_in_jet_x else xmin
plot_xmax = jet_x_max if bin_in_jet_x else xmax

if show_asym_panel:
    fig, (axis, axr) = plt.subplots(2, 1, sharex=True, figsize=(6, 4.8),
                                    gridspec_kw=dict(height_ratios=[3, 1.2], hspace=0.0))
else:
    fig, axis = plt.subplots(figsize=(12 / 2, 7 / 2))
    axr = None

axis.axhline(y=1 if plot_group == "ratio" else 0, color='black', linewidth=1.5,
             linestyle='--', zorder=1, alpha=0.5)

def band(ax, x, y, e, c, ls, lab, ms=7, hollow=False):
    ax.plot(x, y, marker='o', markersize=ms, linestyle=ls, color=c, linewidth=2, label=lab,
            mfc="none" if hollow else c, zorder=3)
    ax.fill_between(x, y - e, y + e, color=c, alpha=0.25, zorder=2, lw=0)

for i, R in enumerate(R_list):
    for g, vals, errs, ls, suffix in top_series(R):
        band(axis, centers(jet_x_bins if bin_in_jet_x else aco_edges(R)), vals, errs, colors[i], ls, f"R={R}{suffix}")

if plot_group == "ratio":
    if deflection_dir == "phi":
        axis.set_ylabel(r'$R_{\Delta j_{\psi_2}}$', fontsize=10)
    elif deflection_dir == "eta":
        axis.set_ylabel(r'$R_{\Delta j_{\eta}}$', fontsize=10)
    #axis.set_ylim(0.85, 1.65)
elif plot_group == "diff":
    axis.set_ylabel(r'$\Delta$ (1/N)dN/d$\Delta j$', fontsize=10)
else:  # "m", "v", "both"
    axis.set_ylabel(y_label_n, fontsize=10)

axis.set_xlim(plot_xmin, plot_xmax)

# ---- asymmetry panel ----
if axr is not None:
    axr.axhline(0, color="black", lw=1.2, ls="--", alpha=0.5, zorder=1)
    if not bin_in_jet_x and not asym_mirror:
        axr.axvspan(plot_xmin, 0, color="0.92", lw=0, zorder=0)
        axr.text(0.02, 0.92, r"folded: $A(|\Delta j|)$ at $+|\Delta j|$", transform=axr.transAxes,
                 fontsize=7, va="top", ha="left", color="0.35")
    ymax = 0.0
    ymin = 0.0
    print("\n=== asymmetry panel ===")
    for i, R in enumerate(R_list):
        for g, vals, errs, ls, suffix in asym_series(R):
            y, e = vals[:-1], errs[:-1]
            asym_centers = centers(asym_edges_of(R))
            band(axr, asym_centers, y, e, colors[i], ls, None, ms=4)
            if asym_mirror and not bin_in_jet_x:
                band(axr, -asym_centers, -y, e, colors[i], ls, None, ms=4, hollow=True)
            fin = np.isfinite(y) & np.isfinite(e)
            if fin.any():
                ymax = max(ymax, np.max(np.abs(y[fin]) + e[fin]))
                ymin = min(ymin, np.min(y[fin] - e[fin]))
            print(f"R={R} [{g}] integrated A = {vals[-1]:+.4f} ± {errs[-1]:.4f}")
            for c, yy, ee in zip(asym_centers, y, e):
                print(f"    {c:.3f}: {yy:+.4f} ± {ee:.4f}")
    if np.isfinite(ymax) and ymax > 0 and ymin < 0:
        axr.set_ylim(1.2 * ymin, 1.2 * ymax)
    elif np.isfinite(ymax) and ymax > 0:
        axr.set_ylim(-0.1, 1.2 * ymax)
    asym_ylabel = {"m": r"$A_\pm$", "v": r"$A_\pm$", "both": r"$A_\pm$",
                   "ratio": r"$A_\pm[R_{\Delta j_{\psi_2}}] = \frac{R_+ - R_-}"
            r"{R_+ + R_-}$", "diff": r"$A_\pm[D]$"}[plot_group]
    axr.set_ylabel(asym_ylabel, fontsize=10)
    axr.set_xlabel(x_label, fontsize=10)
    axr.yaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True, prune="upper"))
    axr.xaxis.set_minor_locator(AutoMinorLocator())
    axr.yaxis.set_minor_locator(AutoMinorLocator())
    axr.tick_params(which="both", direction="in", top=True, right=True)
    axr.tick_params(which="major", length=6)
    axr.tick_params(which="minor", length=3)
    fig.align_ylabels([axis, axr])
else:
    axis.set_xlabel(x_label, fontsize=10)

# ---- experiment-style in-plot label ----
def inplot_label(ax, lines, x=0.04, y=0.96, dy=0.075, fs=9):
    """lines: list of (text, dict(weight=..., fontsize=...)) stacked top-down."""
    for k, (txt, kw) in enumerate(lines):
        kw = {"fontsize": fs, **kw}
        ax.text(x, y - k * dy, txt, transform=ax.transAxes, ha="left", va="top", **kw)

fence_txt = rf"$\phi$ fence = {phi_fence_jet_axis}" + (", fence $y$" if fence_y else "")
inplot_label(axis, [
    ("APE Work in Progress", dict(weight="bold", fontsize=11)),
    (rf"Pb-Pb vs pp, {label}, {mode}, " + (particles or ("cone - <soft>" if mode == "embedded" else "constituents")).replace("_", " "), {}),
    (rf"anti-$k_{{T}}$, $R$ = {', '.join(map(str, R_list))}",    {}),
    (rf"${jet_minpt:g} < p_{{T}}^{{jet}} < {jet_maxpt:g}$ GeV, "
     rf"${rap_min_jet_axis:g} < |y_{{jet}}| < {rap_max_jet_axis:g}$", {}),
    (rf"$p_{{T}}^{{const}} > {cons_minpt:g}$ GeV, "
     rf"${rap_min_jet_finder:g} < |y_{{const}}| < {rap_max_jet_finder:g}$", {}),
    (fence_txt,                                                  {}),
])

# ---- ALICE/CMS-like axes styling ----
axis.legend(fontsize=10, loc="upper right", frameon=False)
axis.xaxis.set_minor_locator(AutoMinorLocator())
axis.yaxis.set_minor_locator(AutoMinorLocator())
axis.tick_params(which="both", direction="in", top=True, right=True)
axis.tick_params(which="major", length=6)
axis.tick_params(which="minor", length=3)

bin_suffix = "xj" if bin_in_jet_x else deflection_dir
fname = f"delta_j_{bin_suffix}_{mode}.png"
fig.savefig(os.path.join(plot_dir, fname), dpi=150, bbox_inches='tight')
print(os.path.join(plot_dir, fname))

# ---------- diagnostics ----------
for field, xlabel, fn in [("eta", r"$y$", "hist_rap.png"), ("phi", r"$\phi$", "hist_phi.png"),
                          ("pt", r"jet $p_T$", "hist_pT.png"), ("x", r"jet $x_j$", "hist_xj.png")]:
    R_diag = R_list[-1]
    v, m = kept[R_diag]["v"][field], kept[R_diag]["m"][field]
    if field == "x":
        if np.isnan(v).all() and np.isnan(m).all():
            continue                                  # dijet: no x_j
        bins = np.arange(0, 1, 0.05)
    else:
        bins = 100
    fig_h, ax_h = plt.subplots(figsize=(8, 6))
    ax_h.hist(v[~np.isnan(v)], bins=bins, color="g", alpha=0.5, label="pp")
    ax_h.hist(m[~np.isnan(m)], bins=bins, color="r", alpha=0.5, label="AA")
    ax_h.set_xlabel(xlabel); ax_h.legend()
    fig_h.savefig(os.path.join(plot_dir, fn), dpi=150, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig_h)
