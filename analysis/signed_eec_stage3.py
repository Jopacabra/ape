# usage: python stage3_aeec_asym.py
# Positive/negative asymmetry of the signed EEC:
#   A(|dphi|) = (S(+|dphi|) - S(-|dphi|)) / (S(+|dphi|) + S(-|dphi|))
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

feature_dir = "eec_features_taufshower/"
label = "30-50% Cent."

# Statistics
n_bootstrap_samples = 1000

# Jet cuts (identical to stage 2 / Delta j)
jet_minpt = 20.0
jet_maxpt = 200.0
rap_min_jet_axis = 0.0
rap_max_jet_axis = 0.5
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

# Binning -- mirror-symmetric about 0 (required for folding)
binning = "log"          # "log" or "linear"
rl_min, rl_max, n_half = 0.01, 0.4, 10

max_pairs_per_block = 4_000_000

plot_group = "ratio"     # "m", "v", "both", "ratio" (asymmetry of PbPb/pp), "diff" (A_PbPb - A_pp)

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

def bin_index(vals, edges):
    """(lo, hi] binning. Returns -1 for out of range / NaN."""
    b = np.searchsorted(edges, vals, side="left") - 1
    b[(b < 0) | (b >= len(edges) - 1) | np.isnan(vals)] = -1
    return b

def wrap(dphi):
    return (dphi + np.pi) % (2 * np.pi) - np.pi

# ---------- per-jet pair histograms (same as stage 2) ----------
def pair_hist(jets, cons, keep):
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
            wgt = (pt[a] * pt[b] / jpt2[r][:, None]) ** eec_power
            bi = bin_index(val.ravel(), edges)
            ok = bi >= 0
            loc = np.repeat(np.arange(len(r)), P)[ok]
            C[r] += np.bincount(loc * nb + bi[ok], weights=wgt.ravel()[ok],
                                minlength=len(r) * nb).reshape(len(r), nb)
    return C

# ---------- spectra, folding ----------
def spectrum(A, wj, m):
    """(1/N_jet) dSigma/d(angle). Normalization cancels in every asymmetry below."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return (m @ A) / ((m @ wj) * widths)

def halves(x):
    """(..., nb) -> (S+, S-) each (..., nb/2), ordered by increasing |angle|."""
    return x[..., h:], x[..., :h][..., ::-1]

def asym(pos, neg):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (pos - neg) / (pos + neg)

def integrated(x):
    """Integrated (S+, S-) over all |angle| bins, shape (...)."""
    p, n = halves(x * widths)
    return np.nansum(p, axis=-1), np.nansum(n, axis=-1)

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

    C = pair_hist(jets, cons, keep)
    wj = jets["w"][keep].astype(np.float64)
    A = wj[:, None] * C
    central = spectrum(A, wj, np.ones(A.shape[0]))
    reps = bootstrap_spectra(A, wj, n_bootstrap_samples, rng)
    return dict(central=central, reps=reps)        # UNfolded signed spectra

res = {R: {case: analyze(case, R) for case in ["v", "m"]} for R in R_list}

# ---------- asymmetries ----------
def clean_std(boot):
    boot = np.where(np.isfinite(boot), boot, np.nan)
    return np.nanstd(boot, axis=0, ddof=1)

def asymmetry(R, group):
    """Returns (vals, errs) of the differential asymmetry, and (A_int, err) integrated."""
    m, v = res[R]["m"], res[R]["v"]
    if group in ("m", "v"):
        s = res[R][group]
        vals, boot = asym(*halves(s["central"])), asym(*halves(s["reps"]))
        ic, ib = asym(*integrated(s["central"])), asym(*integrated(s["reps"]))
    elif group == "ratio":
        with np.errstate(divide="ignore", invalid="ignore"):
            rc, rb = m["central"] / v["central"], m["reps"] / v["reps"]   # signed ratio R(angle)
            pm, nm = integrated(m["central"]); pv, nv = integrated(v["central"])
            pmb, nmb = integrated(m["reps"]); pvb, nvb = integrated(v["reps"])
            ic, ib = asym(pm / pv, nm / nv), asym(pmb / pvb, nmb / nvb)
        vals, boot = asym(*halves(rc)), asym(*halves(rb))
    elif group == "diff":
        vals = asym(*halves(m["central"])) - asym(*halves(v["central"]))
        boot = asym(*halves(m["reps"])) - asym(*halves(v["reps"]))
        ic = asym(*integrated(m["central"])) - asym(*integrated(v["central"]))
        ib = asym(*integrated(m["reps"])) - asym(*integrated(v["reps"]))
    else:
        raise ValueError(group)
    return (vals, clean_std(boot)), (ic, clean_std(ib[:, None])[0])

# ---------- integrated summary ----------
groups_print = ["m", "v", "ratio", "diff"]
print("\nIntegrated asymmetry (all |angle| bins):")
print(f"  {'R':>5} " + " ".join(f"{g:>20}" for g in groups_print))
for R in R_list:
    cells = []
    for g in groups_print:
        _, (ai, ae) = asymmetry(R, g)
        cells.append(f"{ai:+.4f} ± {ae:.4f}")
    print(f"  {R:>5} " + " ".join(f"{c:>20}" for c in cells))

# ---------- plot ----------
fe = edges[h:]
lo, hi = fe[:-1], fe[1:]
if binning == "log":
    bin_centers = np.where(lo > 0, np.sqrt(lo * hi), 0.5 * (lo + hi))
else:
    bin_centers = 0.5 * (lo + hi)

fig, axis = plt.subplots(figsize=(12 / 2, 7 / 2))
axis.axhline(y=0, color='black', linewidth=1.5, linestyle='--', zorder=1, alpha=0.5)

def band(x, y, e, c, ls, lab):
    axis.plot(x, y, marker='o', markersize=7, linestyle=ls, color=c, linewidth=2, label=lab, zorder=3)
    axis.fill_between(x, y - e, y + e, color=c, alpha=0.25, zorder=2)

for i, R in enumerate(R_list):
    if plot_group == "both":
        for g, ls, sys_lab in [("m", "-", "PbPb"), ("v", "--", "pp")]:
            (vals, errs), _ = asymmetry(R, g)
            band(bin_centers, vals, errs, colors[i], ls, f"R={R} {sys_lab}")
    else:
        (vals, errs), _ = asymmetry(R, plot_group)
        band(bin_centers, vals, errs, colors[i], '-', f"R={R}")

side = r"\psi_2" if deflection_dir == "phi" else r"\eta"
if pair_metric == "proj":
    x_label = r"$|\Delta\phi_{\rm sub-lead}|$ (rad)" if deflection_dir == "phi" \
        else r"$|\Delta y_{\rm sub-lead}|$"
else:
    x_label = r"$|R_L|$"
y_label = {
    "m":     rf"$A_{{\rm EEC}}^{{{side}}}$ (PbPb)",
    "v":     rf"$A_{{\rm EEC}}^{{{side}}}$ (pp)",
    "both":  rf"$A_{{\rm EEC}}^{{{side}}}$",
    "ratio": rf"$A^{{{side}}}$ of $\Sigma_{{\rm EEC}}^{{\rm PbPb}}/\Sigma_{{\rm EEC}}^{{\rm pp}}$",
    "diff":  rf"$A_{{\rm EEC}}^{{{side}}}$(PbPb) $-$ $A_{{\rm EEC}}^{{{side}}}$(pp)",
}[plot_group]
axis.set_xlabel(x_label, fontsize=10)
axis.set_ylabel(y_label, fontsize=10)

if binning == "log":
    axis.set_xscale("log"); axis.set_xlim(rl_min / 4, rl_max)
else:
    axis.set_xlim(0, rl_max)
    axis.xaxis.set_minor_locator(AutoMinorLocator())

def inplot_label(ax, lines, x=0.04, y=0.96, dy=0.075, fs=9):
    for k, (txt, kw) in enumerate(lines):
        kw = {"fontsize": fs, **kw}
        ax.text(x, y - k * dy, txt, transform=ax.transAxes, ha="left", va="top", **kw)

fence_txt = rf"$\phi$ fence = {phi_fence_jet_axis}" + (", fence $y$" if fence_y else "")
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

axis.legend(fontsize=9 if plot_group == "both" else 10, loc="upper right", frameon=False,
            ncol=2 if plot_group == "both" else 1)
axis.yaxis.set_minor_locator(AutoMinorLocator())
axis.tick_params(which="both", direction="in", top=True, right=True)
axis.tick_params(which="major", length=6)
axis.tick_params(which="minor", length=3)

fname = f"aeec_asym_{deflection_dir}_{pair_metric}_{plot_group}.png"
fig.savefig(fname, dpi=150, bbox_inches='tight')
print(fname)
