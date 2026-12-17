import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MaxNLocator

np.seterr(divide="ignore", invalid="ignore")

feature_dir = "sdjpp_features_taufshower/"
label = "30-50% Cent."

# Statistics
n_bootstrap_samples = 1000
bootstrap_band = "std"        # error bars = std of replicates

# Jet cuts
jet_minpt = 40.0
jet_maxpt = 160.0
rap_min_jet_axis = 0.0
rap_max_jet_axis = 0.3
phi_fence_jet_axis = 0.4
fence_y = True
R_list = [0.4, 0.75, 1.0]
# jet-finder settings, used only in the plot title
rap_min_jet_finder = 0.0  # LABEL ONLY
rap_max_jet_finder = 2.0  # LABEL ONLY

# Constituent cuts -- jets are constructed with constituents > 1 GeV. This does not change jet def.
cons_minpt = 1.0              # minimum constituent pT (GeV); 0 = no cut -- up to cut in stage 1.

# Binning
aco_bins = np.linspace(-0.4, 0.4, 12 + 1)
delta_phi = aco_bins[1] - aco_bins[0]
bin_in_jet_x = False          # False: normalized dN/d(dj) vs aco.  True: mean dj vs jet_x
jet_x_bins = np.linspace(0.0, 1.0, 10 + 1)
jet_x_min, jet_x_max = 0.0, 1.0

event_type = "dijet"
deflection_dir = "phi"
plot_group = "ratio"           # "ratio", "diff", "both", "m", or "v"
xmin, xmax = -0.4, 0.4
flow_i = 0
colors = ["r", "g", "b", "m"]

# Asymmetry (lower) panel
show_asym_panel = True
diff_norm = "pp"               # "diff" only: "pp" -> (D+ - D-)/(f_pp+ + f_pp-);  "self" -> (D+ - D-)/(D+ + D-)
asym_mirror = False            # also draw the (redundant) antisymmetric copy at -|Δj|

# ---------- per-jet bin matrices ----------
def bin_index(vals, edges):
    """(lo, hi] binning like the original. Returns -1 for out of range / NaN."""
    b = np.searchsorted(edges, vals, side="left") - 1
    b[(b < 0) | (b >= len(edges) - 1) | np.isnan(vals)] = -1
    return b

def build_matrices(jets, defl_flat, cpt_flat, keep, edges):
    """
    Returns A (Nj, nb) and D (Nj, nb) or None, such that for a multiplicity vector m:
       aco mode: value = (m@A) / ((m@A).sum() * delta_phi)
       xj mode:  value = (m@A) / (m@D)       (weighted mean dj per particle)
    constituents with pT < cons_minpt are dropped
    """
    n = jets["n"]
    nk, nb = int(keep.sum()), len(edges) - 1
    jet_of = np.repeat(np.arange(len(jets)), n)
    cm = keep[jet_of] & (cpt_flat >= cons_minpt)
    a = defl_flat[cm].astype(np.float64)
    ji = (np.cumsum(keep) - 1)[jet_of[cm]]
    w = jets["w"][keep]

    if not bin_in_jet_x:
        b = bin_index(a, edges)
        ok = b >= 0
        C = np.bincount(ji[ok] * nb + b[ok], minlength=nk * nb).reshape(nk, nb)
        return w[:, None] * C, None

    isn = np.isnan(a)
    S = np.bincount(ji, weights=np.where(isn, 0.0, a), minlength=nk)
    cnt = np.bincount(ji, weights=(~isn).astype(float), minlength=nk)
    jb = bin_index(jets["x"][keep].astype(np.float64), edges)
    ok = jb >= 0
    A = np.zeros((nk, nb)); D = np.zeros((nk, nb))
    rows = np.where(ok)[0]
    A[rows, jb[ok]] = (w * S)[ok]
    D[rows, jb[ok]] = (w * cnt)[ok]
    return A, D

def build_pm(jets, defl_flat, cpt_flat, keep, edges):
    """
    Per-jet weighted counts of constituents with Δj > 0 (P) and Δj < 0 (N), shape (Nkept, nb+1).
    Binned in folded |Δj| (or parent-jet x_j); last column = integral over all bins.
    Δj == 0 exactly goes to neither side.
    """
    nk, nb = int(keep.sum()), len(edges) - 1
    jet_of = np.repeat(np.arange(len(jets)), jets["n"])
    cm = keep[jet_of] & (cpt_flat >= cons_minpt)
    a = defl_flat[cm].astype(np.float64)
    ji = (np.cumsum(keep) - 1)[jet_of[cm]]
    w = jets["w"][keep].astype(np.float64)

    if bin_in_jet_x:
        b = bin_index(jets["x"][keep].astype(np.float64), edges)[ji]
    else:
        b = bin_index(np.abs(a), edges)

    n_zero = int((a == 0).sum())
    if n_zero:
        print(f"  WARNING: {n_zero} constituents ({n_zero / len(a):.2%}) have Δj == 0 exactly; "
              f"excluded from the asymmetry")

    def counts(sel):
        C = np.bincount(ji[sel] * nb + b[sel], minlength=nk * nb).reshape(nk, nb).astype(float)
        return w[:, None] * np.column_stack([C, C.sum(axis=1)])

    return counts((a > 0) & (b >= 0)), counts((a < 0) & (b >= 0))

def estimate(A, D, m):
    num = m @ A
    if D is None:
        return num / (num.sum() * delta_phi)
    return num / (m @ D)

def bootstrap_reps(A, D, P, N, B, rng):
    """Joint replicates: same jet resampling for the main observable and the N+/N- counts."""
    nj = A.shape[0]
    out = np.empty((B, A.shape[1]))
    bp, bn = np.empty((B, P.shape[1])), np.empty((B, P.shape[1]))
    for i in range(B):
        m = np.bincount(rng.integers(0, nj, nj), minlength=nj).astype(np.float64)
        out[i] = estimate(A, D, m)
        bp[i], bn[i] = m @ P, m @ N
    return out, bp, bn

# ---------- load, cut, bin ----------
edges = jet_x_bins if bin_in_jet_x else aco_bins
if bin_in_jet_x:
    asym_edges = jet_x_bins
else:
    assert np.allclose(aco_bins, -aco_bins[::-1]), "aco_bins must be symmetric about 0 for the asymmetry"
    asym_edges = np.unique(np.round(np.concatenate([[0.0], np.abs(aco_bins)]), 12))
rng = np.random.default_rng()

def analyze(case, R):
    jets = np.load(os.path.join(feature_dir, f"jets_{case}_{R}_{deflection_dir}.npy"))
    defl = np.load(os.path.join(feature_dir, f"defl_{case}_{R}_{deflection_dir}.npy"))
    cpt  = np.load(os.path.join(feature_dir, f"cpt_{case}_{R}_{deflection_dir}.npy"))
    pt, eta, phi = jets["pt"], jets["eta"], jets["phi"]
    phim = np.mod(phi, np.pi / 2)

    cuts = [
        ("too small pT",  pt < jet_minpt),
        ("too large pT",  pt > jet_maxpt),
        ("too small phi", phim < phi_fence_jet_axis / 2),
        ("too large phi", bool(fence_y) & (phim > np.pi / 2 - phi_fence_jet_axis / 2)),
        ("too small rap", np.abs(eta) < rap_min_jet_axis),
        ("too large rap", np.abs(eta) > rap_max_jet_axis),
    ]
    alive = np.ones(len(jets), bool)
    print(f"\n=== R={R} case={case} ===  ({len(jets)} stored jets)")
    for name, bad in cuts:
        print(f"  {name:<14}: {(alive & bad).sum()}")
        alive &= ~bad
    keep = alive
    print(f"  Accepted jets : {keep.sum()}")
    jet_of = np.repeat(np.arange(len(jets)), jets["n"])
    cm_all = keep[jet_of] & (cpt >= cons_minpt)
    n_cut = np.bincount(jet_of[cm_all], minlength=len(jets))[keep]
    print(f"  Mean constituents (pT>={cons_minpt}): {n_cut.mean():.2f}")
    print(f"  Fraction N<=2    : {(n_cut <= 2).mean():.2f}")

    A, D = build_matrices(jets, defl, cpt, keep, edges)
    P, N = build_pm(jets, defl, cpt, keep, asym_edges)
    ones = np.ones(A.shape[0])
    central = estimate(A, D, ones)
    reps, bp, bn = bootstrap_reps(A, D, P, N, n_bootstrap_samples, rng)
    out = dict(central=central, reps=reps, err=np.nanstd(reps, axis=0, ddof=1),
               cp=ones @ P, cn=ones @ N, bp=bp, bn=bn)
    return out, jets[keep]

res, kept = {}, {}              # res[R][case], kept[R][case]
for R in R_list:
    res[R], kept[R] = {}, {}
    for case in ["v", "m"]:
        res[R][case], kept[R][case] = analyze(case, R)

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
bin_centers = (edges[1:] + edges[:-1]) / 2
asym_centers = (asym_edges[1:] + asym_edges[:-1]) / 2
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
        band(axis, bin_centers, vals, errs, colors[i], ls, f"R={R}{suffix}")

if plot_group == "ratio":
    if deflection_dir == "phi":
        axis.set_ylabel(r'$R_{\Delta j_{\psi_2}}$', fontsize=10)
    elif deflection_dir == "eta":
        axis.set_ylabel(r'$R_{\Delta j_{\eta}}$', fontsize=10)
    axis.set_ylim(0.85, 1.65)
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
    (rf"Pb-Pb vs pp, {label}",                                   {}),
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
fname = f"delta_j_{bin_suffix}.png"
fig.savefig(fname, dpi=150, bbox_inches='tight')
print(fname)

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
    fig_h.savefig(fn, dpi=150, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig_h)
