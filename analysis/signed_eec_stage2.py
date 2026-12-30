# usage: python signed_eec_stage2.py
# Stage 2 of the signed EEC: cuts, pairs, paired bootstrap, and the plot of the signed EEC (top) with the folded
# toward/away asymmetry A(|xi|) (bottom panel). See stage 1 for the modes and the background subtraction.
import os, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MaxNLocator

np.seterr(divide="ignore", invalid="ignore")

# run_analysis.py sets the APE_* variables, for its run; without them the values here apply
feature_dir = os.environ.get("APE_FEATURE_DIR", "eec_features_taufshower/")
plot_dir = os.environ.get("APE_PLOT_DIR", "")
mode = "truth"           # "truth" or "embedded": the subdirectory of feature_dir written by stage 1
particles = None         # which particles of a jet are paired (None: "constituents" in truth mode, "cone_minus_bkg"
                         # embedded): "constituents": anti-kT constituents (embedded: after constituent subtraction,
                         #     biased); "cone": all particles within R of the axis (embedded: hard and soft, not
                         #     subtracted); "cone_minus_bkg" (embedded): EEC(S) - EEC(S x B) + EEC(B x B') - EEC(B) with
                         #     the background cones B of other oversamples (stage 1); "cone_hard" (embedded): the hard
                         #     particles of the same cone, the model's truth (closure tests of cone_minus_bkg)
label = os.environ.get("APE_LABEL", "30-50% Cent.")

# Statistics
n_bootstrap_samples = 1000
# The replicates resample hard events (hard_label), the same draw for m and v and for every R, so that the m/v ratio
# and the R dependence keep their correlations.
unweighted = False       # True: every jet weight 1 (closure tests: a background artifact does not depend on the weight)

# Jet cuts (identical to Delta j)
jet_minpt = 40.0
jet_maxpt = 160.0
rap_min_jet_axis = 0.0
rap_max_jet_axis = 0.3
phi_fence_jet_axis = 0.4  # jets within phi_fence/2 of the in-plane axis (and, fence_y, the out-of-plane axis) of psi2
fence_y = True            # are dropped: there the sign is undefined
R_list = [0.4, 0.75, 1.0]
colors = ["r", "g", "b", "m"]
rap_min_jet_finder = 0.0  # LABEL ONLY
rap_max_jet_finder = 2.0  # LABEL ONLY

# Constituent cut -- applied BEFORE pairing; at least stage 1's pTmin_particles (jets are clustered from all particles
# above its pTmin_jet_finder, 0 by default: this cut does not change the jet definition)
cons_minpt = 1.0

# EEC definition
deflection_dir = "phi"   # "phi": + if the subleading partner is on the side of the leading one towards the nearest
                         # in-plane direction of psi2 (as observables.signed_deflection_phi, about the jet axis's side);
                         # "eta": + if it is at larger |y| (sign of the jet's rapidity)
pair_metric = "dR"       # "proj": signed dphi (dy for "eta");  "dR": sgn * sqrt(dy^2 + dphi^2)
eec_power = 1.0          # pair weight (pT_i pT_j / pT_jet^2)^eec_power; pT_jet is the CS jet's in embedded mode
normalization = "jets"   # "jets": (1/N_jet) dSigma/dxi ;  "area": unit integral

# Binning -- mirror-symmetric about 0 (required for the fold), n_half bins per side for each R, from 0 (log: rl_min) to
# the largest |xi| of that R. Pairs beyond it are dropped (their weight is printed).
binning = "log"          # "log" or "linear"
rl_min, n_half = 0.01, 10
rl_max = None            # None: 2R for each R, the largest distance of two particles in the cone (constituents of the
                         # WTA axis can lie slightly beyond R); a number: the same cutoff for every R
max_pairs_per_block = 2_000_000

plot_group = "ratio"     # "ratio", "diff", "both", "m", or "v"
top_ylim = None          # e.g. (0.85, 1.65) for ratio; None = auto

# Asymmetry (lower) panel
show_asym_panel = True
diff_norm = "pp"         # "diff" only: "pp" -> (D+ - D-)/(S_pp+ + S_pp-);  "self" -> (D+ - D-)/(D+ + D-)
                         #              "asym" -> A_PbPb - A_pp (difference of the two asymmetries)
asym_mirror = False      # also draw the (redundant) antisymmetric copy at -|xi|

# ---------- binning ----------
def xi_max(R):
    return 2.0 * R if rl_max is None else float(rl_max)

def make_edges(R):
    top = xi_max(R)
    if binning == "log":
        if not rl_min < top:
            raise ValueError(f"rl_min {rl_min} must be below the cutoff {top} of R = {R}")
        pos = np.concatenate([[0.0], np.geomspace(rl_min, top, n_half)])
    else:
        pos = np.linspace(0.0, top, n_half + 1)
    return np.concatenate([-pos[:0:-1], pos])

EDGES = {R: make_edges(R) for R in R_list}
nb = 2 * n_half
h = n_half
for _e in EDGES.values():
    assert len(_e) - 1 == nb and np.allclose(_e, -_e[::-1]), "bins must be mirror-symmetric"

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
def group_pairs(ca, cb, within):
    """
    All pairs of groups g: one of the ca[g] members of set A and one of the cb[g] of set B (within: A = B, each unordered
    pair once). Yields blocks (g, a, b): group and local indices, at most ~max_pairs_per_block pairs.
    """
    tot = ca.astype(np.int64) * cb
    cum = np.cumsum(tot)
    g0 = 0
    while g0 < len(tot):
        g1 = max(g0 + 1, int(np.searchsorted(cum, cum[g0] - tot[g0] + max_pairs_per_block, side="right")))
        t = tot[g0:g1]
        if t.sum():
            g = np.repeat(np.arange(g0, g1), t)
            k = np.arange(t.sum()) - np.repeat(np.cumsum(t) - t, t)
            a, b = k // cb[g], k % cb[g]
            if within:
                g, a, b = g[a < b], a[a < b], b[a < b]
            yield g, a, b
        g0 = g1


class Pairs:
    """Accumulates the signed EEC of the kept jets: C (Nk, nb), sum over pairs of (pT_i pT_j / pT_jet^2)^n."""

    def __init__(self, kj, edges):
        self.edges = edges
        self.nk = len(kj)
        self.jpt2 = kj["pt"].astype(np.float64) ** 2
        if deflection_dir == "phi":
            self.jsign = np.sign(np.sin(2 * kj["phi_rel"].astype(np.float64)))
        else:
            self.jsign = np.sign(kj["rap"].astype(np.float64))
        self.C = np.zeros(self.nk * nb)
        self.n_pairs = self.n_zero = 0
        self.w_in = self.w_out = 0.0

    def add(self, coef, A, sa, ca, B, sb, cb, jet, within=False):
        """coef x the pairs of groups g (kept jet jet[g]): A[sa[g]:sa[g]+ca[g]] with B[sb[g]:sb[g]+cb[g]]."""
        for g, a, b in group_pairs(ca, cb, within):
            ia, ib, j = sa[g] + a, sb[g] + b, jet[g]
            pa, pb = A["pt"][ia], B["pt"][ib]
            sgn = np.where(pa >= pb, 1.0, -1.0)                   # sub - lead
            dphi = sgn * wrap(B["phi"][ib] - A["phi"][ia])
            dy = sgn * (B["y"][ib] - A["y"][ia])
            toward = -self.jsign[j] * dphi if deflection_dir == "phi" else self.jsign[j] * dy
            val = np.sign(toward) * np.hypot(dy, dphi) if pair_metric == "dR" else toward
            val = np.where(toward == 0, np.nan, val)              # no side -> excluded
            wgt = coef * (pa * pb / self.jpt2[j]) ** eec_power
            bi = bin_index(val, self.edges)
            ok = bi >= 0
            self.C += np.bincount(j[ok] * nb + bi[ok], weights=wgt[ok], minlength=self.nk * nb)
            if coef > 0 and within:
                self.n_pairs += len(g)
                self.n_zero += int((toward == 0).sum())
                self.w_in += wgt[ok].sum()
                self.w_out += wgt[~ok].sum()

    def matrix(self):
        if self.n_zero:
            print(f"  WARNING: {self.n_zero} pairs ({self.n_zero / max(self.n_pairs, 1):.2%}) have zero "
                  f"toward-displacement; excluded")
        if self.w_in + self.w_out > 0:
            print(f"  EEC weight of the (S) pairs beyond the bins: {self.w_out / (self.w_in + self.w_out):.2%}")
        return self.C.reshape(self.nk, nb)


def select(table, n, keep):
    """The rows of a flat particle table (n rows per jet) of the kept jets with pT >= cons_minpt, their kept-jet index,
    and the start and count of each kept jet's rows."""
    jet_of = np.repeat(np.arange(len(n)), n)
    sel = keep[jet_of] & (table["pt"] >= cons_minpt)
    ji = (np.cumsum(keep) - 1)[jet_of[sel]]
    t = {k: table[k][sel].astype(np.float64) for k in ("pt", "y", "phi")}
    cnt = np.bincount(ji, minlength=int(keep.sum()))
    return t, ji, np.cumsum(cnt) - cnt, cnt


def eec_matrix(case, R, jets, keep, use):
    kj = jets[keep]
    nk = len(kj)
    pairs = Pairs(kj, EDGES[R])
    jet = np.arange(nk)
    if use == "constituents":
        S, _, s0, sc = select(load(case, R, "cons"), jets["n"], keep)
    elif use == "cone_hard":
        S, _, s0, sc = select(load(case, R, "cone_hard"), jets["n_hard"], keep)
    else:
        S, _, s0, sc = select(load(case, R, "cone"), jets["n_cone"], keep)
    pairs.add(1.0, S, s0, sc, S, s0, sc, jet, within=True)
    print(f"  Mean particles (pT>={cons_minpt}): {sc.mean():.2f};  pairs / jet: {pairs.n_pairs / max(nk, 1):.1f}")
    if use == "cone_minus_bkg":
        K = stats(case, R)["n_bkg_cones"]
        bkg = load(case, R, "bkg")
        jet_of = np.repeat(np.arange(len(jets)), jets["n_bkg"])
        sel = keep[jet_of] & (bkg["pt"] >= cons_minpt)
        B = {k: bkg[k][sel].astype(np.float64) for k in ("pt", "y", "phi")}
        seg = (np.cumsum(keep) - 1)[jet_of[sel]] * K + bkg["k"][sel]    # (kept jet, cone), in stage 1's order
        assert np.all(np.diff(seg) >= 0)
        bc = np.bincount(seg, minlength=nk * K)
        b0 = np.cumsum(bc) - bc
        jk = np.repeat(jet, K)                                          # group (jet, cone k) -> kept jet
        nxt = (np.arange(nk * K) // K) * K + (np.arange(nk * K) + 1) % K  # cone k+1 of the same jet
        print(f"  Mean particles per background cone: {bc.mean():.2f} ({K} cones)")
        pairs.add(-1.0 / K, S, s0[jk], sc[jk], B, b0, bc, jk)                 # S x B
        pairs.add(+1.0 / K, B, b0, bc, B, b0[nxt], bc[nxt], jk)              # B x B'
        pairs.add(-1.0 / K, B, b0, bc, B, b0, bc, jk, within=True)          # B
    elif use not in ("constituents", "cone", "cone_hard"):
        raise ValueError(use)
    return pairs.matrix()

# ---------- load, cut, pair ----------
rng = np.random.default_rng()
fdir = os.path.join(feature_dir, mode)

def load(case, R, name):
    return np.load(os.path.join(fdir, f"{name}_{case}_{R}.npy"))

def stats(case, R):
    with open(os.path.join(fdir, f"stats_{case}_{R}.json")) as fh:
        return json.load(fh)

def analyze(case, R):
    jets = load(case, R, "jets")
    pt, eta = jets["pt"], jets["eta"]
    phim = np.mod(jets["phi_rel"], np.pi / 2)            # azimuth relative to psi2, folded
    st = stats(case, R)
    if cons_minpt < st["pTmin_particles"]:
        print(f"  WARNING: cons_minpt {cons_minpt} below stage 1's pTmin_particles {st['pTmin_particles']}")

    cuts = [
        ("too small pT",  pt < jet_minpt),
        ("too large pT",  pt > jet_maxpt),
        ("too small phi", phim < phi_fence_jet_axis / 2),
        ("too large phi", bool(fence_y) & (phim > np.pi / 2 - phi_fence_jet_axis / 2)),
        ("too small rap", np.abs(eta) < rap_min_jet_axis),
        ("too large rap", np.abs(eta) > rap_max_jet_axis),
    ]
    if deflection_dir == "eta":
        cuts.append(("rap == 0", jets["rap"] == 0))
    alive = np.ones(len(jets), bool)
    print(f"\n=== R={R} case={case} mode={mode} ===  ({len(jets)} stored jets)")
    for name, bad in cuts:
        print(f"  {name:<14}: {(alive & bad).sum()}")
        alive &= ~bad
    keep = alive
    print(f"  Accepted jets : {keep.sum()}")
    if st.get("loose_jet_maxrap") is not None and rap_max_jet_axis > st["loose_jet_maxrap"]:
        print(f"  WARNING: rap_max_jet_axis above stage 1's loose_jet_maxrap {st['loose_jet_maxrap']}")

    use = particles or ("cone_minus_bkg" if mode == "embedded" else "constituents")
    if use in ("cone_minus_bkg", "cone_hard") and mode != "embedded":
        raise ValueError(f"{use} needs the embedded features")
    print(f"  Particles: {use}")
    C = eec_matrix(case, R, jets, keep, use)
    wj = np.ones(int(keep.sum())) if unweighted else jets["w"][keep].astype(np.float64)
    return dict(A=wj[:, None] * C, wj=wj, labels=jets["label"][keep]), jets[keep]

def spectrum(num, norm, R):
    return num / (norm * np.diff(EDGES[R]))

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
        m = mult[:, inverse[offsets[k]:offsets[k + 1]]]       # (B, Nj)
        k += 1
        num_c, num_b = d["A"].sum(axis=0), m @ d["A"]
        if normalization == "jets":
            norm_c, norm_b = d["wj"].sum(), (m @ d["wj"])[:, None]
        else:
            norm_c, norm_b = num_c.sum(), num_b.sum(axis=1, keepdims=True)
        res[R][case] = dict(central=spectrum(num_c, norm_c, R), reps=spectrum(num_b, norm_b, R))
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

def pm(x, R):
    """Signed spectrum (..., nb) -> (S+, S-) each (..., nb/2 + 1), ordered by |xi|;
    last column = integral over all |xi| bins (bin widths mirror-symmetric -> consistent)."""
    xw = x * np.diff(EDGES[R])
    p, n = x[..., h:], x[..., :h][..., ::-1]
    ip = np.asarray(np.nansum(xw[..., h:], axis=-1))[..., None]
    inn = np.asarray(np.nansum(xw[..., :h], axis=-1))[..., None]
    return np.concatenate([p, ip], -1), np.concatenate([n, inn], -1)

def asym_value(R, g, key):
    """key = 'central' or 'reps'. Returns (..., nb/2 + 1); last entry = integrated."""
    mp, mn = pm(res[R]["m"][key], R)
    vp, vn = pm(res[R]["v"][key], R)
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
x_max = max(xi_max(R) for R in R_list)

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
        band(axis, centers(EDGES[R]), vals, errs, colors[i], ls, f"R={R}{suffix}")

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
axis.set_xlim(-x_max, x_max)

# ---- asymmetry panel ----
if axr is not None:
    axr.axhline(0, color="black", lw=1.2, ls="--", alpha=0.5, zorder=1)
    axr.axvline(0, color="0.6", lw=0.8, zorder=1)
    if not asym_mirror:
        axr.axvspan(-x_max, 0, color="0.92", lw=0, zorder=0)
        axr.text(0.02, 0.92, rf"folded: $A(|{var}|)$ at $+|{var}|$", transform=axr.transAxes,
                 fontsize=7, va="top", ha="left", color="0.35")
    ymax = 0.0
    ymin = 0.0
    print("\n=== asymmetry panel ===")
    for i, R in enumerate(R_list):
        asym_centers = centers(EDGES[R][h:])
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
    (rf"Pb-Pb vs pp, {label}, {mode}, "
     + (particles or ("cone - bkg" if mode == "embedded" else "constituents")).replace("_", " "), {}),
    (rf"anti-$k_{{T}}$, $R$ = {', '.join(map(str, R_list))}", {}),
    (rf"${jet_minpt:g} < p_{{T}}^{{jet}} < {jet_maxpt:g}$ GeV, "
     rf"${rap_min_jet_axis:g} < |y_{{jet}}| < {rap_max_jet_axis:g}$", {}),
    (rf"$p_{{T}}^{{const}} > {cons_minpt:g}$ GeV, "
     rf"${rap_min_jet_finder:g} < |y_{{const}}| < {rap_max_jet_finder:g}$", {}),
    (rf"$w = (p_{{T,i}}p_{{T,j}}/p_{{T,jet}}^2)^{{{eec_power:g}}}$, " + fence_txt
     + (r", $|\xi| < 2R$" if rl_max is None else rf", $|\xi| < {rl_max:g}$"), {}),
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

fname = f"aeec_{deflection_dir}_{pair_metric}_{plot_group}_{mode}" + ("_asym" if show_asym_panel else "") + ".png"
fig.savefig(os.path.join(plot_dir, fname), dpi=150, bbox_inches='tight')
print(os.path.join(plot_dir, fname))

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
    fig_h.savefig(os.path.join(plot_dir, fn), dpi=150, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig_h)
