# Stage 2 of the inclusive jet R_AA: jet cuts, binning, paired bootstrap, and the plot against ATLAS, CMS and ALICE data.
import csv
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, NullFormatter, ScalarFormatter

# run_analysis.py sets the APE_* variables, for its run; without them the values here apply
feature_dir = os.environ.get("APE_FEATURE_DIR", "features_raa_jet/")
tags = ["tauf_shower"]                # must match the stage-1 `runs` keys
labels = [os.environ.get("APE_LABEL", "APE 30-50%")]
label_colors = ["#ec4647"]
n_bootstrap_samples = 1000
n_eff_min = 20                        # warn about bins with fewer effective hard events, in pp or medium

# One panel per (kind, R); kind "full" (ATLAS, CMS) or "charged" (ALICE). The pT axes of the two are not the same quantity.
panels = [("full", 0.4), ("charged", 0.4)]
pT_bins = {
    "full": np.array([40, 50, 63, 79, 100, 125, 158, 199, 251, 316.]),   # merged ATLAS bins; with PTHATMAX
                                      # 360 the last one is low by ~5-7% (jets from harder scatterings are missing)
    "charged": np.array([20, 30, 40, 50, 60, 70, 85, 100, 120, 140.]),   # ALICE's
}
etamax = {
    "full": lambda R: 2.0,            # CMS; ATLAS has |y| < 2.8, but partons beyond RAP_MAX_EVOLVE (2.4) are not quenched
    "charged": lambda R: 0.9 - R,     # ALICE: the jet cone within the track acceptance
}
y_range = (0.0, 1.3)
fname = os.path.join(os.environ.get("APE_PLOT_DIR", ""), "RAA_jet.png")

########
# Data #
########
# Each loader returns a list of dicts: label, color, marker, x, lo, hi (bin edges), y, stat (2, n), sys (2, n) as (down, up),
# and norm, the fractional uncertainty common to all points (<T_AA> and pp luminosity), or None if not tabulated.
ATLAS_DIR = "HEPData-ins1673184-v1-csv/"    # arXiv:1805.05635, |y| < 2.8, R = 0.4. No 30-50% bin: 30-40% and 40-50%
CMS_DIR = "HEPData-ins1848440-v1-csv/"      # arXiv:2102.13080, |eta| < 2
ALICE_DIR = "HEPData-ins2637686-v1-csv/"    # arXiv:2303.00592, charged-particle jets, |eta| < 0.9 - R


def hepdata_blocks(path):
    """The blocks of a HEPData CSV file, each (qualifiers {name: value}, column names, values (rows, columns)); '-' is NaN."""
    blocks, meta, lines = [], {}, []

    def close():
        nonlocal meta, lines
        if lines:
            rows = list(csv.reader(lines))
            values = np.array([[np.nan if v == "-" else float(v) for v in r] for r in rows[1:]])
            blocks.append((meta, rows[0], values))
            meta, lines = {}, []

    with open(path) as f:
        for line in f:
            if line.startswith("#:"):
                close()
                key, _, value = line[2:].strip().partition(",")
                meta[key.strip()] = value.strip(", ")
            elif line.strip():
                lines.append(line)
            else:
                close()
    close()
    return blocks


def dn_up(values, columns, name):
    """|down|, up of the columns '<name> -', '<name> +'."""
    return np.abs(np.array([values[:, columns.index(f"{name} {s}")] for s in "-+"]))


def atlas(kind, R):
    if (kind, R) != ("full", 0.4):
        return []
    out = []
    for table, centrality, color, marker in ((22, "30-40", "#257de0", "o"), (23, "40-50", "#00b894", "s")):
        (meta, cols, v), = hepdata_blocks(os.path.join(ATLAS_DIR, f"Table{table}.csv"))
        assert meta["CENTRALITY"].startswith(centrality)
        y = v[:, cols.index("RAA")]
        # The <T_AA> column is fractional (the same number at every pT, and the paper's 0.15 / 4.94 and 0.11 / 2.63),
        # the luminosity column absolute.
        taa = dn_up(v, cols, "sys TAA uncertainty").mean()
        lumi = (dn_up(v, cols, "sys luminosity uncertainty") / y).mean()
        out.append(dict(label=f"ATLAS {centrality}%, $|y| < 2.8$", color=color, marker=marker, x=v[:, 0], lo=v[:, 1],
                        hi=v[:, 2], y=y, stat=dn_up(v, cols, "stat"), sys=dn_up(v, cols, "sys"), norm=np.hypot(taa, lumi)))
    return out


def cms(kind, R, centrality="30-50"):
    if kind != "full":
        return []
    for k in range(1, 7):
        for meta, cols, v in hepdata_blocks(os.path.join(CMS_DIR, f"Figure7-{k}.csv")):
            if float(meta["R"]) != R or meta["CENTRALITY [pct]"] != centrality:
                continue
            v = v[np.isfinite(v[:, cols.index("RAA")])]
            y = v[:, cols.index("RAA")]
            norm = np.hypot((dn_up(v, cols, "TAA") / y).mean(), (dn_up(v, cols, "lumi") / y).mean())
            return [dict(label=rf"CMS {centrality}%, $|\eta| < 2$", color="#191919", marker="D", x=v[:, 0], lo=v[:, 1],
                         hi=v[:, 2], y=y, stat=dn_up(v, cols, "stat"), sys=dn_up(v, cols, "sys"), norm=norm)]
    return []


def alice(kind, R):
    """
    30-50%, ML-based background correction, as the ratio of the spectra of Fig. 3b (Pb-Pb / <T_AA>, and pp), errors in
    quadrature. Not the R_AA table of Fig. 4: for R = 0.4, 30-50% (Figure4bmiddleML.csv) HEPData v1 has the values one pT
    bin too high (0.489 at 45 GeV, but 35 GeV in the spectra, in the figure of the paper, and in Fig. 8 x Fig. 4a).
    For the other R_AA tables (R = 0.2 30-50%; R = 0.2, 0.4, 0.6 0-10%) this ratio reproduces values and errors.
    """
    path = os.path.join(ALICE_DIR, f"Figure3btopR0{round(100 * R)}.csv")
    if kind != "charged" or not os.path.exists(path):
        return []
    (_, _, aa), = hepdata_blocks(path)
    pp, = [v for _, cols, v in hepdata_blocks(os.path.join(ALICE_DIR, "Figure3bbottom.csv"))
           if cols[1] == f"Jet production spectra R = {R:g}"]
    pp = pp[[list(pp[:, 0]).index(x) for x in aa[:, 0]]]
    y = aa[:, 1] / pp[:, 1]
    # Columns: pT, spectrum, stat +, stat -, sys +, sys -
    stat, sys_ = (np.array([y * np.hypot(aa[:, k] / aa[:, 1], pp[:, k] / pp[:, 1]) for k in (up + 1, up)]) for up in (2, 4))
    edges = pT_bins_alice  # not tabulated; the tabulated pT are their centres
    i = np.searchsorted(edges, aa[:, 0]) - 1
    assert np.allclose((edges[i] + edges[i + 1]) / 2, aa[:, 0])
    return [dict(label=rf"ALICE 30-50%, $|\eta| < {0.9 - R:.1f}$", color="#257de0", marker="o", x=aa[:, 0], lo=edges[i],
                 hi=edges[i + 1], y=y, stat=stat, sys=sys_, norm=None)]


pT_bins_alice = np.array([20, 30, 40, 50, 60, 70, 85, 100, 120, 140.])

#########
# Model #
#########
# R_AA = <jets per hard event in the medium> / <jets per hard event in pp>, both Pythia-weighted means over all hard
# events, with or without jets. With several media the hard events are weighted by the Ncoll of their medium (binary
# scaling), as in RAA_stage2.py. The pp and medium versions of a hard event are resampled together (label).

rng = np.random.default_rng()


def load(tag, case, kind, R):
    """(events, jet yield per event and pT bin (N, nb), pT-weighted yield (N, nb))."""
    path = os.path.join(feature_dir, tag)
    events = np.load(os.path.join(path, f"events_{case}.npy"))
    jets = np.load(os.path.join(path, f"jets_{case}_{kind}_{R}.npy"))
    edges = pT_bins[kind]
    nb = len(edges) - 1
    b = np.searchsorted(edges, jets["pt"], side="right") - 1
    ok = (b >= 0) & (b < nb) & (np.abs(jets["eta"]) < etamax[kind](R))
    index, w = jets["event"][ok] * nb + b[ok], jets["w"][ok]
    H, P = (np.bincount(index, weights=x, minlength=len(events) * nb).reshape(-1, nb) for x in (w, w * jets["pt"][ok]))
    return events, H, P


def n_eff(H):
    """Kish effective number of hard events with jets in each bin."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num(H.sum(0) ** 2 / (H ** 2).sum(0))


def model_raa(tag, kind, R):
    (ev_v, H_v, P_v), (ev_m, H_m, P_m) = load(tag, "v", kind, R), load(tag, "m", kind, R)
    H_m, P_m, w_m = H_m * ev_m["ncoll"][:, None], P_m * ev_m["ncoll"][:, None], ev_m["w"] * ev_m["ncoll"]

    def raa(mult_v, mult_m):
        with np.errstate(divide="ignore", invalid="ignore"):
            return (mult_m @ H_m / (mult_m @ w_m)) / (mult_v @ H_v / (mult_v @ ev_v["w"]))

    hard, index = np.unique(np.concatenate([ev_v["label"], ev_m["label"]]), return_inverse=True)
    index_v, index_m = index[:len(ev_v)], index[len(ev_v):]
    value = raa(np.ones(len(ev_v)), np.ones(len(ev_m)))
    reps = []
    for _ in range(n_bootstrap_samples):
        mult = np.bincount(rng.integers(0, len(hard), len(hard)), minlength=len(hard)).astype(float)
        reps.append(raa(mult[index_v], mult[index_m]))
    reps = np.array(reps)
    err = np.nanstd(np.where(np.isfinite(reps), reps, np.nan), axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_pT = (P_v.sum(0) / ev_v["w"].sum() + P_m.sum(0) / w_m.sum()) / (
            H_v.sum(0) / ev_v["w"].sum() + H_m.sum(0) / w_m.sum())

    n_v, n_m, edges = n_eff(H_v), n_eff(H_m), pT_bins[kind]
    print(f"\n{tag}, {kind} jets, R = {R}: {len(ev_v)} pp and {len(ev_m)} medium events, "
          f"{len(np.intersect1d(ev_v['label'], ev_m['label']))} in both")
    print("   pT [GeV]        R_AA            N_eff pp / medium")
    for k in range(len(value)):
        flag = f"   < {n_eff_min}: not reliable" if min(n_v[k], n_m[k]) < n_eff_min else ""
        print(f"   {edges[k]:3.0f} - {edges[k + 1]:3.0f}   {value[k]:.3f} +- {err[k]:.3f}   {n_v[k]:6.0f} / {n_m[k]:.0f}{flag}")
    return value, err, mean_pT


############
# Plotting #
############
def draw_data(ax, d):
    for x0, x1, y, dn, up in zip(d["lo"], d["hi"], d["y"], *d["sys"]):
        ax.fill_between([x0, x1], y - dn, y + up, color=d["color"], alpha=0.2, lw=0, zorder=2)
    ax.errorbar(d["x"], d["y"], yerr=d["stat"], fmt=d["marker"], color=d["color"], markersize=5, mec="white", mew=0.6,
                elinewidth=1.2, zorder=8, label=d["label"])


def draw_norms(ax, data):
    """Fractional normalization uncertainties, as boxes around 1 at the right edge."""
    for k, d in enumerate([d for d in data if d["norm"] is not None]):
        x1 = 1 - 0.022 * k
        ax.fill_between([x1 - 0.018, x1], 1 - d["norm"], 1 + d["norm"], transform=ax.get_yaxis_transform(),
                        color=d["color"], alpha=0.6, lw=0, zorder=3)


def draw_model(ax, edges, value, err, mean_pT, color, label):
    x = np.repeat(edges, 2)[1:-1]
    ax.fill_between(x, np.repeat(value - err, 2), np.repeat(value + err, 2), color=color, alpha=0.3, lw=0, zorder=5)
    ax.plot(x, np.repeat(value, 2), color=color, lw=1.8, zorder=6, label=label)
    ax.plot(mean_pT, value, "o", color=color, markersize=4, zorder=7)


def inplot_label(ax, lines, x=0.04, y=0.96, dy=0.06, fs=10):
    for k, (txt, kw) in enumerate(lines):
        ax.text(x, y - k * dy, txt, transform=ax.transAxes, ha="left", va="top", **{"fontsize": fs, **kw})


fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 5), sharey=True, squeeze=False,
                         gridspec_kw=dict(wspace=0.08))
for ax, (kind, R) in zip(axes[0], panels):
    ax.axhline(1.0, color="black", ls="--", lw=1, zorder=1)
    data = atlas(kind, R) + cms(kind, R) + alice(kind, R)
    if not data:
        print(f"no 30-50% data for {kind} jets, R = {R}")
    for d in data:
        draw_data(ax, d)
    for tag, label, color in zip(tags, labels, label_colors):
        draw_model(ax, pT_bins[kind], *model_raa(tag, kind, R), color, rf"{label}, $|\eta| < {etamax[kind](R):.1f}$")

    ax.set_xlim(min([pT_bins[kind][0]] + [d["lo"][0] for d in data]), max([pT_bins[kind][-1]] + [d["hi"][-1] for d in data]))
    ax.set_ylim(*y_range)
    draw_norms(ax, data)
    if kind == "full":
        ax.set_xscale("log")
        ax.set_xticks([50, 100, 200, 500])
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
    else:
        ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.set_xlabel(r"$p_{T}^{\mathrm{jet}}$ (GeV/$c$)" if kind == "full"
                  else r"$p_{T}^{\mathrm{ch\,jet}}$ (GeV/$c$)", fontsize=13)
    lines = [(rf"{'Full' if kind == 'full' else 'Charged-particle'} jets, anti-$k_T$, $R$ = {R:g}", {})]
    if ax is axes[0, 0]:
        lines = [("APE Work in Progress", dict(weight="bold", fontsize=13)),
                 (r"Pb-Pb $\sqrt{s_{NN}}$ = 5.02 TeV", {})] + lines
    inplot_label(ax, lines)
    ax.legend(fontsize=9, loc="lower right", frameon=False)
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.tick_params(which="major", length=7)
    ax.tick_params(which="minor", length=3.5)
axes[0, 0].set_ylabel(r"jet $R_{AA}$", fontsize=13)
fig.savefig(fname, dpi=150, bbox_inches="tight")
print(f"\n{fname}")
