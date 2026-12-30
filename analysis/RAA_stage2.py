import os, io, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.ticker import AutoMinorLocator
sys.path.insert(0, '..')
import cross_section

plot_data = "PbPb"
# run_analysis.py sets the APE_* variables, for its run; without them the values here apply
feature_dir = os.environ.get("APE_FEATURE_DIR", "features_raa_tauf/")
plot_dir = os.environ.get("APE_PLOT_DIR", "")
tags = ["g2_0"]                       # must match the stage-1 `runs` keys
labels = [os.environ.get("APE_LABEL", "APE PbPb 30-50%, g=2.0")]
label_colors = ["red"]
n_bootstrap_samples = 1000
include_soft = os.environ.get("APE_INCLUDE_SOFT", "1") == "1"   # also show R_AA with the soft particles of the medium (needs stage-1 case "s", and
                                      # cross_section.json of the run)
sigma_NN_mb = 70.0                    # inelastic NN cross section [mb]: 10 x trento's CROSS_SECTION [fm^2] of the run
soft_label_suffix = " + soft"
pT_comparable_min = 6.0               # [GeV] bins wholly below are cross-hatched: the pp reference holds only the generated
                                      # hard scatterings (no soft or MPI pp), so R_AA there is not comparable with data

species = "charged hadrons"           # must match the stage-1 settings, for the labels
pseudorapidity = True
pTmin_RAA, pTmax_RAA = 1.0, 200.0
rapmin_RAA, rapmax_RAA = 0.0, 1.0
x_scale = "log"

####################
# Hepdata business #
####################
def parse_hepdata_csv(filepath):
    """Parse a multi-block HEPData CSV file into a dict of DataFrames keyed by centrality."""
    datasets = {}
    current_centrality = None
    current_lines = []
    header = None

    with open(filepath, "r") as f:
        for line in f:
            line = line.rstrip("\n")

            # Skip global metadata lines (before any centrality block)
            if line.startswith("#: Centrality") or line.startswith("#: CENTRALITY"):
                # Save previous block if any
                if current_centrality is not None and current_lines:
                    block_text = "\n".join([header] + current_lines)
                    df = pd.read_csv(io.StringIO(block_text))
                    datasets[current_centrality] = df
                # Extract centrality label (last comma-separated field)
                current_centrality = line.split(",")[-1].strip()
                current_lines = []
                header = None
                continue

            if line.startswith("#"):
                continue

            if not line.strip():
                continue

            if current_centrality is not None:
                if header is None:
                    header = line
                else:
                    current_lines.append(line)

    # Save last block
    if current_centrality is not None and current_lines and header:
        block_text = "\n".join([header] + current_lines)
        df = pd.read_csv(io.StringIO(block_text))
        datasets[current_centrality] = df

    return datasets


def combine_uncertainties_asymmetric(stat_up, stat_dn, sys_up, sys_dn):
    """Combine statistical and systematic uncertainties in quadrature (asymmetric)."""
    total_up = np.sqrt(stat_up**2 + sys_up**2)
    total_dn = np.sqrt(stat_dn**2 + sys_dn**2)
    return total_up, total_dn


######################
# New load/bootstrap #
######################
# R_AA per collision, with or without the soft particles of the medium (s/):
#
#   R_AA = [ soft + N_hard <hard_AA> ] / [ N_hard <hard_pp> ],   N_hard = Ncoll sigma_gen / sigma_NN
#
# <hard_*> is the mean spectrum per hard scattering (Pythia-weighted), soft the mean spectrum per collision of the
# medium, and N_hard the mean number of hard scatterings of the generated kind (sigma_gen: pTHat window, rapidity window
# of the hard process) per collision. Without the soft term this is the usual hard-event ratio. With several media the
# hard events are weighted by the Ncoll of their medium (binary scaling); for one medium this changes nothing.
# sigma_gen is in cross_section.json of the run, from a job of its own (cross_section.py). Only the soft term needs it.

def load(tag, case):
    d = np.load(os.path.join(feature_dir, tag, f"{case}.npz"))
    return {k: d[k] for k in d.files}


def weighted_mean(rows, w):
    return (w @ rows) / w.sum()


def bootstrap_index(N, B, rng):
    """Multiplicity vectors of B resamples of N rows."""
    return (np.bincount(rng.integers(0, N, N), minlength=N) for _ in range(B))


def raa_terms(m, v, soft_table, mult_m=None, mult_v=None):
    """(hard AA: Ncoll-weighted mean per hard event, soft: mean per collision, pp: mean per hard event), each as
    (counts, pT sums). soft_table: (counts, sums) of each medium, rows in the order of m["medium_index"]."""
    wm = m["w"] * (1 if mult_m is None else mult_m)
    wv = v["w"] * (1 if mult_v is None else mult_v)
    wn = wm * m["ncoll"]
    hard = weighted_mean(m["counts"], wn), weighted_mean(m["sums"], wn)
    w_medium = np.bincount(m["medium_index"], weights=wm, minlength=len(soft_table[0])) / wm.sum()
    soft = w_medium @ soft_table[0], w_medium @ soft_table[1]
    pp = weighted_mean(v["counts"], wv), weighted_mean(v["sums"], wv)
    return hard, soft, pp


def soft_replica(totals, n_samples, rng):
    """A replica of the soft table: Poisson counts on the counts summed over the oversamples (the pT sums scaled
    alike). Holds also with a single oversample, which can't be bootstrapped."""
    counts, sums = totals
    rep = rng.poisson(counts)
    with np.errstate(divide="ignore", invalid="ignore"):
        rep_sums = np.where(counts > 0, sums * rep / counts, 0.0)
    return rep / n_samples[:, None], rep_sums / n_samples[:, None]


rng = np.random.default_rng()
RAA_dict = {}
for tag, label in zip(tags, labels):
    try:
        v, m = load(tag, "v"), load(tag, "m")
    except FileNotFoundError:
        print(f"Missing features for {tag}"); break
    pT_bins = v["pT_bins"]
    assert np.array_equal(pT_bins, m["pT_bins"])
    if np.any(~np.isfinite(m["ncoll"])):
        raise ValueError(f"{tag}: hard events without medium_ncoll")
    print(f"{tag}: {len(v['w'])} pp events, {len(m['w'])} AA events")

    s = None
    if include_soft:
        try:
            s = load(tag, "s")
        except FileNotFoundError:
            print(f"{tag}: no soft features (s.npz): truth level only")
    media, m["medium_index"] = np.unique(m["medium_id"], return_inverse=True)
    nb = len(pT_bins) - 1
    soft_totals = (np.zeros((len(media), nb)), np.zeros((len(media), nb)))  # summed over oversamples
    n_samples = np.ones(len(media))
    if s is not None:
        for k, mid in enumerate(media):
            sel = s["medium_id"] == mid
            if not sel.any():
                raise ValueError(f"{tag}: no soft event for medium {mid}")
            soft_totals[0][k], soft_totals[1][k], n_samples[k] = s["counts"][sel].sum(0), s["sums"][sel].sum(0), sel.sum()
            print(f"  medium {mid}: {sel.sum()} soft oversamples")
    soft_table = (soft_totals[0] / n_samples[:, None], soft_totals[1] / n_samples[:, None])

    n_hard = np.inf  # hard scatterings per collision: the soft spectrum in units of a hard event's. inf: no soft term
    if s is not None:
        n_hard = cross_section.hard_per_collision(m, sigma_NN_mb, weighted_mean(m["ncoll"], m["w"]))

    def ratios(hard, soft, pp):
        # hard is the Ncoll-weighted mean per hard event, so the binary-scaled pp is pp itself in these units
        with np.errstate(divide="ignore", invalid="ignore"):
            return hard[0] / pp[0], (hard[0] + soft[0] / n_hard) / pp[0]

    hard, soft, pp = raa_terms(m, v, soft_table)
    R_truth, R_soft = ratios(hard, soft, pp)
    print(f"  soft term of R_AA per bin: {R_soft - R_truth}")

    # Bootstrap over hard events. A hard event's pp reference (v/) and its medium version (m/) share the hard scattering,
    # so both are resampled together, matched by hard_label; events present on one side only are drawn alike.
    # The soft counts are Poisson replicas; sigma_gen is held fixed.
    hard_labels, index = np.unique(np.concatenate([m["label"], v["label"]]), return_inverse=True)
    index_m, index_v = index[:len(m["label"])], index[len(m["label"]):]
    print(f"  {len(hard_labels)} hard events, {len(set(m['label']) & set(v['label']))} with both pp and AA")
    reps_truth, reps_soft = [], []
    for mult in bootstrap_index(len(hard_labels), n_bootstrap_samples, rng):
        rt, rs = ratios(*raa_terms(m, v, soft_replica(soft_totals, n_samples, rng), mult[index_m], mult[index_v]))
        reps_truth.append(rt); reps_soft.append(rs)

    def err(reps):
        reps = np.array(reps)
        return np.nanstd(np.where(np.isfinite(reps), reps, np.nan), axis=0, ddof=1)

    # Mean pT of the particles in each bin, pp and AA together
    with np.errstate(divide="ignore", invalid="ignore"):
        pT_truth = (pp[1] + hard[1]) / (pp[0] + hard[0])
        pT_soft = (pp[1] + hard[1] + soft[1] / n_hard) / (pp[0] + hard[0] + soft[0] / n_hard)

    RAA_dict[label] = {"RAA": R_truth, "RAA_err": err(reps_truth), "bin_avg_pT": pT_truth}
    if s is not None:
        RAA_dict[label + soft_label_suffix] = {"RAA": R_soft, "RAA_err": err(reps_soft), "bin_avg_pT": pT_soft,
                                               "soft": True}
############
# Plotting #
############

# Plot
pT_bin_cents = (pT_bins[1:] + pT_bins[0:-1]) / 2
fig = plt.figure(figsize=(8, 6))
axis = fig.add_subplot()

if plot_data == "AuAu":
    # Load data
    filepath = "HEPData-ins625472-v1-Figure_12a.csv"
    datasets = parse_hepdata_csv(filepath)

    colors = cm.plasma(np.linspace(0.05, 0.90, len(datasets)))

    centralities = ["0-10%", "30-40%", "60-70%"]
    for (centrality, df), color in zip(datasets.items(), colors):
        if centrality not in centralities:
            continue
        pt = df["$p_{T}$ (GeV/$c$)"].values
        raa = df["$R_{AA}$"].values
        stat_up = df["stat. +"].values
        stat_dn = np.abs(df["stat. -"].values)
        sys_up = df["sys. (bounds) +"].values
        sys_dn = np.abs(df["sys. (bounds) -"].values)

        # Combined uncertainties (stat ⊕ sys bounds) for error bars
        err_up, err_dn = combine_uncertainties_asymmetric(stat_up, stat_dn, sys_up, sys_dn)

        # pp systematic shown as a shaded band
        pp_up = df["sys. ($pp$) +"].values
        pp_dn = np.abs(df["sys. ($pp$) -"].values)

        axis.errorbar(
            pt, raa,
            yerr=[err_dn, err_up],
            fmt="o",
            color=color,
            markersize=4,
            linewidth=1.2,
            capsize=2,
            label=f"PHENIX PbPb {centrality}",
        )

        # pp normalization uncertainty as a semi-transparent band
        axis.fill_between(
            pt,
            raa - pp_dn,
            raa + pp_up,
            color=color,
            alpha=0.15,
        )

elif plot_data == "PbPb":

    # Load data
    tables = [8, 11, 12]
    colors = cm.plasma(np.linspace(0.05, 0.90, len(tables)))
    for i, table in enumerate(tables):
        filepath = f"HEPData-ins1496050-v2-csv/Table{table}.csv"
        datasets = parse_hepdata_csv(filepath)
        centrality = list(datasets.keys())[0]
        df = datasets[centrality]

        pt = df["PT [GEV]"].values
        raa = df["RAA"].values
        stat_up = df["stat +"].values
        stat_dn = np.abs(df["stat -"].values)
        sys_up = df["sys +"].values
        sys_dn = np.abs(df["sys -"].values)
        sys_TAA_up = df["sys,TAA +"].values
        sys_TAA_dn = np.abs(df["sys,TAA -"].values)
        sys_lumi_up = df["sys,lumi +"].values
        sys_lumi_dn = np.abs(df["sys,lumi -"].values)

        err_up = np.sqrt(stat_up ** 2 + sys_up ** 2 + sys_TAA_up ** 2 + sys_lumi_up ** 2)
        err_dn = np.sqrt(stat_dn ** 2 + sys_dn ** 2 + sys_TAA_dn ** 2 + sys_lumi_dn ** 2)

        axis.errorbar(
            pt, raa,
            yerr=[err_dn, err_up],
            fmt="o",
            color=colors[i],
            markersize=4,
            linewidth=1.2,
            capsize=2,
            label=f"CMS PbPb {centrality}",
        )

# Reference line at R_AA = 1 (no suppression)
axis.axhline(1.0, color="black", linestyle="--", linewidth=1)

# Plot APE result on top
# axis.errorbar(pT_bin_cents, RAA_avg, yerr=RAA_err, marker='o', linestyle='-', color='r', label="APE 0-10%")
for label, color in zip(labels, label_colors):
    for key, ls in ((label, "-"), (label + soft_label_suffix, "--")):
        if key not in RAA_dict:
            continue
        r = RAA_dict[key]
        x = np.repeat(pT_bins, 2)[1:-1]  # shape (2N,)
        y_mean = np.repeat(r["RAA"], 2)
        y_upper = np.repeat(r["RAA"] + r["RAA_err"], 2)
        y_lower = np.repeat(r["RAA"] - r["RAA_err"], 2)
        axis.fill_between(x, y_lower, y_upper, color=color, alpha=0.15 if r.get("soft") else 0.3,
                          linewidth=0)  # Plot error band
        # Cross-hatch the bins below pT_comparable_min: not comparable with data (see the settings)
        low = np.repeat(pT_bins[1:] <= pT_comparable_min * (1 + 1e-9), 2)
        if low.any():
            axis.fill_between(x, y_lower, y_upper, where=low, facecolor="none", edgecolor=color, hatch="xx",
                              alpha=0.5, linewidth=0)
        axis.plot(x, y_mean, color=color, lw=1.8, ls=ls, label=key)  # Plot step line
        axis.plot(r["bin_avg_pT"], r["RAA"], markersize=6, marker="o", color=color,
                  mfc="none" if r.get("soft") else color, ls="none", zorder=10)  # Plot avg pT of bins
axis.set_xlabel(r"$p_T$ (GeV/$c$)", fontsize=14)
axis.set_ylabel(r"$R_{AA}$", fontsize=14)
axis.set_xlim(pTmin_RAA, pTmax_RAA)
fig.savefig(os.path.join(plot_dir, "RAA_all.png"))
axis.set_ylim(0.0, 1.5)
axis.set_xscale(x_scale)


def inplot_label(ax, lines, x=0.04, y=0.96, dy=0.065, fs=11):
    for k, (txt, kw) in enumerate(lines):
        ax.text(x, y - k * dy, txt, transform=ax.transAxes,
                ha="left", va="top", **{"fontsize": fs, **kw})


species_txt = species
v_ = r"\eta" if pseudorapidity else "y"
rap_txt = (rf"$|{v_}| < {rapmax_RAA:g}$" if rapmin_RAA == 0
           else rf"${rapmin_RAA:g} < |{v_}| < {rapmax_RAA:g}$")

inplot_label(axis, [
    ("APE Work in Progress", dict(weight="bold", fontsize=14)),
    (r"Pb-Pb $\sqrt{s_{NN}}$ = 5.02 TeV", {}),  # edit to match your run; the centrality is in its label
    (species_txt, {}),
    (rf"{rap_txt}, ${pTmin_RAA:g} < p_{{T}} < {pTmax_RAA:g}$ GeV/$c$", {}),
])

# ---- ALICE/CMS-like axes styling ----
axis.legend(fontsize=9, loc="lower left", frameon=False)
axis.yaxis.set_minor_locator(AutoMinorLocator())
axis.tick_params(which="both", direction="in", top=True, right=True)
axis.tick_params(which="major", length=7)
axis.tick_params(which="minor", length=3.5)

# axis.grid(True, linestyle=":", alpha=0.5)
# axis.legend(fontsize=9, title_fontsize=10,
#               loc="upper right", ncol=2, framealpha=0.85)
fig.savefig(os.path.join(plot_dir, "RAA.png"))
