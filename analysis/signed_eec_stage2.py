# usage: python signed_eec_stage2.py
# Signed EEC (top) + folded toward/away asymmetry A(|xi|) (bottom panel).
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MaxNLocator

np.seterr(divide="ignore", invalid="ignore")

feature_dir = "eec_features_taufshower/"
label = "30-50% Cent."

# Statistics
n_bootstrap_samples = 1000

# Jet cuts (identical to Delta j)
jet_minpt = 40.0
jet_maxpt = 160.0
rap_min_jet_axis = 0.0
rap_max_jet_axis = 0.3
phi_fence_jet_axis = 0.4
fence_y = True
R_list = [0.4, 0.75, 1.0]
colors = ["r", "g", "b", "m"]
rap_min_jet_finder = 0.0  # LABEL ONLY
rap_max_jet_finder = 2.0  # LABEL ONLY

# Constituent cut -- applied BEFORE pairing
cons_minpt = 1.0

# EEC definition
deflection_dir = "phi"   # "phi": + if subleading partner toward the event plane; "eta": as signed_deflection
pair_metric = "dR"     # "proj": signed dphi (dy for "eta");  "dR": sgn * sqrt(dy^2 + dphi^2)
eec_power = 1.0          # pair weight (pT_i pT_j / pT_jet^2)^eec_power
normalization = "jets"   # "jets": (1/N_jet) dSigma/dxi ;  "area": unit integral

# Binning -- mirror-symmetric about 0 (required for the fold)
binning = "log"          # "log" or "linear"
rl_min, rl_max, n_half = 0.01, 0.4, 10
max_pairs_per_block = 4_000_000

plot_group = "ratio"     # "ratio", "diff", "both", "m", or "v"
top_ylim = None          # e.g. (0.85, 1.65) for ratio; None = auto

# Asymmetry (lower) panel
show_asym_panel = True
diff_norm = "pp"         # "diff" only: "pp" -> (D+ - D-)/(S_pp+ + S_pp-);  "self" -> (D+ - D-)/(D+ + D-)
                         #              "asym" -> A_PbPb - A_pp (difference of the two asymmetries)
asym_mirror = False      # also draw the (redundant) antisymmetric copy at -|xi|

# ---------- binning ----------
def make_edges():
    if binning == "log":
        pos = np.concatenate([[0.0], np.geomspace(rl_min, rl_max, n_half)])
    else:
        pos = np.linspace(0.0, rl_max, n_half + 1)
    return np.concatenate([-pos[:0:-1], pos])

edges = make_edges()
widths = np.diff(edges)
nb = len(edges) - 1
h = nb // 2
assert nb % 2 == 0 and np.allclose(edges, -edges[::-1]), "bins must be mirror-symmetric"
asym_edges = edges[h:]

def centers(e):
    lo, hi = e[:-1], e[1:]
    if binning == "log":
        return np.where(lo * hi > 0, np.sign(lo + hi) * np.sqrt(np.abs(lo * hi)), 0.5 * (lo + hi))
    return 0.5 * (lo + hi)

def bin_index(vals, edges):
    """(lo, hi] binning. Returns -1 for out of range / NaN."""
    b = np.searchsorted(edges, vals, side="left") - 1
    b[(b < 0) | (b >= len(edges) - 1) | np.isnan(vals)] = -1
    return b

def wrap(dphi):
    return (dphi + np.pi) % (2 * np.pi) - np.pi

# ---------- per-jet pair histograms ----------
def pair_hist(jets, cons, keep):
    """C (Nk, nb): per kept jet, sum over pairs of (pT_i pT_j / pT_jet^2)^n binned in signed xi."""
    nk = int(keep.sum())
    jet_of = np.repeat(np.arange(len(jets)), jets["n"])
    cm = keep[jet_of] & (cons["pt"] >= cons_minpt)
    ji = (np.cumsum(keep) - 1)[jet_of[cm]]
    pt = cons["pt"][cm].astype(np.float64)
    y = cons["y"][cm].astype(np.float64)
    ph = cons["phi"][cm].astype(np.float64)

    kj = jets[keep]
    jpt2 = kj["pt"].astype(np.float64) ** 2
    if deflection_dir == "phi":
        jsign = np.where(np.mod(kj["phi"].astype(np.float64), np.pi) < np.pi / 2, 1.0, -1.0)
    else:
        jsign = np.sign(kj["eta"].astype(np.float64))

    cnt = np.bincount(ji, minlength=nk)
    start = np.cumsum(cnt) - cnt
    C = np.zeros((nk, nb))
    n_pairs = n_zero = 0
    for m in np.unique(cnt[cnt >= 2]):
        rows = np.flatnonzero(cnt == m)
        iu, ju = np.triu_indices(m, 1)
        P = len(iu)
        step = max(1, max_pairs_per_block // P)
        for s in range(0, len(rows), step):
            r = rows[s:s + step]
            idx = start[r][:, None] + np.arange(m)
            a, b = idx[:, iu], idx[:, ju]
            a_lead = pt[a] >= pt[b]
            lead = np.where(a_lead, a, b)
            sub = np.where(a_lead, b, a)
            dphi = wrap(ph[sub] - ph[lead])
            dy = y[sub] - y[lead]
            sg = jsign[r][:, None]
            toward = -sg * dphi if deflection_dir == "phi" else sg * dy
            val = np.sign(toward) * np.hypot(dy, dphi) if pair_metric == "dR" else toward
            val = np.where(toward == 0, np.nan, val)          # no side -> excluded
            n_zero += int((toward == 0).sum())
            wgt = (pt[a] * pt[b] / jpt2[r][:, None]) ** eec_power
            bi = bin_index(val.ravel(), edges)
            ok = bi >= 0
            loc = np.repeat(np.arange(len(r)), P)[ok]
            C[r] += np.bincount(loc * nb + bi[ok], weights=wgt.ravel()[ok],
                                minlength=len(r) * nb).reshape(len(r), nb)
            n_pairs += len(r) * P
    if n_zero:
        print(f"  WARNING: {n_zero} pairs ({n_zero / max(n_pairs, 1):.2%}) have zero "
              f"toward-displacement; excluded")
    return C, n_pairs

# ---------- estimators ----------
def spectrum(A, wj, m):
    num = m @ A
    norm = (m @ wj) if normalization == "jets" else num.sum()
    return num / (norm * widths)

def bootstrap_spectra(A, wj, B, rng):
    N = A.shape[0]
    out = np.empty((B, nb))
    for i in range(B):
        m = np.bincount(rng.integers(0, N, N), minlength=N).astype(np.float64)
        out[i] = spectrum(A, wj, m)
    return out

# ---------- load, cut, pair ----------
rng = np.random.default_rng()

def analyze(case, R):
    jets = np.load(os.path.join(feature_dir, f"jets_{case}_{R}.npy"))
    cons = np.load(os.path.join(feature_dir, f"cons_{case}_{R}.npy"))
    assert cons.size == jets["n"].sum()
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
    if deflection_dir == "eta":
        cuts.append(("eta == 0", eta == 0))
    alive = np.ones(len(jets), bool)
    print(f"\n=== R={R} case={case} ===  ({len(jets)} stored jets)")
    for name, bad in cuts:
        print(f"  {name:<14}: {(alive & bad).sum()}")
        alive &= ~bad
    keep = alive
    print(f"  Accepted jets : {keep.sum()}")

    C, n_pairs = pair_hist(jets, cons, keep)
    print(f"  Pairs (pT>={cons_minpt}) : {n_pairs}  ({n_pairs / max(keep.sum(), 1):.1f} / jet)")
    wj = jets["w"][keep].astype(np.float64)
    A = wj[:, None] * C
    central = spectrum(A, wj, np.ones(A.shape[0]))
    reps = bootstrap_spectra(A, wj, n_bootstrap_samples, rng)
    return dict(central=central, reps=reps), jets[keep]

res, kept = {}, {}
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

def pm(x):
    """Signed spectrum (..., nb) -> (S+, S-) each (..., nb/2 + 1), ordered by |xi|;
    last column = integral over all |xi| bins (bin widths mirror-symmetric -> consistent)."""
    xw = x * widths
    p, n = x[..., h:], x[..., :h][..., ::-1]
    ip = np.asarray(np.nansum(xw[..., h:], axis=-1))[..., None]
    inn = np.asarray(np.nansum(xw[..., :h], axis=-1))[..., None]
    return np.concatenate([p, ip], -1), np.concatenate([n, inn], -1)

def asym_value(R, g, key):
    """key = 'central' or 'reps'. Returns (..., nb/2 + 1); last entry = integrated."""
    mp, mn = pm(res[R]["m"][key])
    vp, vn = pm(res[R]["v"][key])
    if g == "m":
        return (mp - mn) / (mp + mn)
    if g == "v":
        return (vp - vn) / (vp + vn)
    if g == "ratio":
        rp, rn = mp / vp, mn / vn
        return (rp - rn) / (rp + rn)
    if g == "diff":
        if diff_norm == "asym":
            return (mp - mn) / (mp + mn) - (vp - vn) / (vp + vn)
        dp, dn = mp - vp, mn - vn
        out = (dp - dn) / ((vp + vn) if diff_norm == "pp" else (dp + dn))
        if diff_norm == "self" and normalization == "area":
            out[..., -1] = np.nan          # integrated D+ + D- == 0 by construction
        return out
    raise ValueError(g)

def asym_series(R):
    return [(g, asym_value(R, g, "central"), finite_std(asym_value(R, g, "reps")), *style[g])
            for g in groups]

# ---------- integrated summary ----------
groups_print = ["m", "v", "ratio", "diff"]
print(f"\nIntegrated asymmetry (all |xi| bins; diff_norm = {diff_norm}):")
print(f"  {'R':>5} " + " ".join(f"{g:>20}" for g in groups_print))
for R in R_list:
    cells = []
    for g in groups_print:
        ai, ae = asym_value(R, g, "central")[-1], finite_std(asym_value(R, g, "reps"))[-1]
        cells.append(f"{ai:+.4f} ± {ae:.4f}")
    print(f"  {R:>5} " + " ".join(f"{c:>20}" for c in cells))

# ---------- plot ----------
bin_centers = centers(edges)
asym_centers = centers(asym_edges)

side = r"\psi_2" if deflection_dir == "phi" else r"\eta"
if pair_metric == "proj":
    var = r"\Delta\phi" if deflection_dir == "phi" else r"\Delta y"
    x_label = rf"signed ${var}_{{\rm sub-lead}}$" + (" (rad)" if deflection_dir == "phi" else "")
else:
    var = r"R_L"
    x_label = rf"signed $R_L$ (+: subleading toward ${side}$)"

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

base = rf"$\Sigma_{{\rm EEC}}({var})$"
top_ylabel = {"ratio": r"$\Sigma_{\rm EEC}^{\rm PbPb}/\Sigma_{\rm EEC}^{\rm pp}$",
              "diff":  r"$\Sigma_{\rm EEC}^{\rm PbPb}-\Sigma_{\rm EEC}^{\rm pp}$",
              "m": base, "v": base, "both": base}[plot_group]
axis.set_ylabel(top_ylabel, fontsize=10)
if top_ylim is not None:
    axis.set_ylim(*top_ylim)

# x scale (shared with the lower panel)
if binning == "log":
    axis.set_xscale("symlog", linthresh=rl_min, linscale=0.5)
axis.set_xlim(-rl_max, rl_max)

# ---- asymmetry panel ----
if axr is not None:
    axr.axhline(0, color="black", lw=1.2, ls="--", alpha=0.5, zorder=1)
    axr.axvline(0, color="0.6", lw=0.8, zorder=1)
    if not asym_mirror:
        axr.axvspan(-rl_max, 0, color="0.92", lw=0, zorder=0)
        axr.text(0.02, 0.92, rf"folded: $A(|{var}|)$ at $+|{var}|$", transform=axr.transAxes,
                 fontsize=7, va="top", ha="left", color="0.35")
    ymax = 0.0
    ymin = 0.0
    print("\n=== asymmetry panel ===")
    for i, R in enumerate(R_list):
        for g, vals, errs, ls, suffix in asym_series(R):
            y, e = vals[:-1], errs[:-1]
            band(axr, asym_centers, y, e, colors[i], ls, None, ms=4)
            if asym_mirror:
                band(axr, -asym_centers, -y, e, colors[i], ls, None, ms=4, hollow=True)
            fin = np.isfinite(y) & np.isfinite(e)
            if fin.any():
                ymax = max(ymax, np.max(np.abs(y[fin]) + e[fin]))
                ymin = min(ymin, np.min(y[fin] - e[fin]))
            print(f"R={R} [{g}] integrated A = {vals[-1]:+.4f} ± {errs[-1]:.4f}")
            for c, yy, ee in zip(asym_centers, y, e):
                print(f"    {c:.4f}: {yy:+.4f} ± {ee:.4f}")
    if np.isfinite(ymax) and ymax > 0 and ymin < 0:
        axr.set_ylim(1.1 * ymin, 1.1 * ymax)
    elif np.isfinite(ymax) and ymax > 0:
        axr.set_ylim(-0.075, 1.1 * ymax)
    asym_ylabel = {"m": r"$A_\pm$", "v": r"$A_\pm$", "both": r"$A_\pm$",
                   "ratio": r"$A_\pm[\mathcal{R}] = \frac{\mathcal{R}_+ - \mathcal{R}_-}"
                            r"{\mathcal{R}_+ + \mathcal{R}_-}$",
                   "diff": r"$A_\pm^{\rm PbPb} - A_\pm^{\rm pp}$" if diff_norm == "asym"
                           else r"$A_\pm[D]$"}[plot_group]
    axr.set_ylabel(asym_ylabel, fontsize=10)
    axr.set_xlabel(x_label, fontsize=10)
    axr.yaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True, prune="upper"))
    if binning == "linear":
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
    for k, (txt, kw) in enumerate(lines):
        kw = {"fontsize": fs, **kw}
        ax.text(x, y - k * dy, txt, transform=ax.transAxes, ha="left", va="top", **kw)

fence_txt = rf"$\phi$ fence = {phi_fence_jet_axis}" #+ (", fence $y$" if fence_y else "")
inplot_label(axis, [
    ("APE Work in Progress", dict(weight="bold", fontsize=11)),
    (rf"Pb-Pb vs pp, {label}", {}),
    (rf"anti-$k_{{T}}$, $R$ = {', '.join(map(str, R_list))}", {}),
    (rf"${jet_minpt:g} < p_{{T}}^{{jet}} < {jet_maxpt:g}$ GeV, "
     rf"${rap_min_jet_axis:g} < |y_{{jet}}| < {rap_max_jet_axis:g}$", {}),
    (rf"$p_{{T}}^{{const}} > {cons_minpt:g}$ GeV, "
     rf"${rap_min_jet_finder:g} < |y_{{const}}| < {rap_max_jet_finder:g}$", {}),
    (rf"$w = (p_{{T,i}}p_{{T,j}}/p_{{T,jet}}^2)^{{{eec_power:g}}}$, " + fence_txt, {}),
])

# ---- ALICE/CMS-like axes styling ----
axis.legend(fontsize=9 if plot_group == "both" else 10, loc="upper right", frameon=False,
            ncol=2 if plot_group == "both" else 1)
if binning == "linear":
    axis.xaxis.set_minor_locator(AutoMinorLocator())
axis.yaxis.set_minor_locator(AutoMinorLocator())
axis.tick_params(which="both", direction="in", top=True, right=True)
axis.tick_params(which="major", length=6)
axis.tick_params(which="minor", length=3)

fname = f"aeec_{deflection_dir}_{pair_metric}_{plot_group}" + ("_asym" if show_asym_panel else "") + ".png"
fig.savefig(fname, dpi=150, bbox_inches='tight')
print(fname)

# ---------- diagnostics ----------
for field, xlabel, fn in [("eta", r"$y$", "hist_rap.png"), ("phi", r"$\phi$", "hist_phi.png"),
                          ("pt", r"jet $p_T$", "hist_pT.png"), ("x", r"jet $x_j$", "hist_xj.png")]:
    R_diag = R_list[-1]
    v, m = kept[R_diag]["v"][field], kept[R_diag]["m"][field]
    if field == "x":
        if np.isnan(v).all() and np.isnan(m).all():
            continue
        bins = np.arange(0, 1, 0.05)
    else:
        bins = 100
    fig_h, ax_h = plt.subplots(figsize=(8, 6))
    ax_h.hist(v[~np.isnan(v)], bins=bins, color="g", alpha=0.5, label="pp")
    ax_h.hist(m[~np.isnan(m)], bins=bins, color="r", alpha=0.5, label="AA")
    ax_h.set_xlabel(xlabel); ax_h.legend()
    fig_h.savefig(fn, dpi=150, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig_h)
