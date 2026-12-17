import os, io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.ticker import AutoMinorLocator

plot_data = "PbPb"
feature_dir = "features_raa_tauf/"
tags = ["g2_0"]                       # must match the stage-1 `runs` keys
labels = ["APE PbPb 30-50%, g=2.0"]
label_colors = ["red"]
n_bootstrap_samples = 1000

pids = [211]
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

def load(tag, case):
    d = np.load(os.path.join(feature_dir, tag, f"{case}.npz"))
    return d["counts"], d["sums"], d["w"], d["pT_bins"]


def full_estimate(counts, sums, w):
    """Central value (weighted mean per event, per bin) and mean pT per bin."""
    return (w @ counts) / w.sum(), (w @ sums) / (w @ counts)


def bootstrap_reps(counts, w, B, rng):
    """Replicate weighted-mean spectra, shape (B, nb). Resamples events using
    a multiplicity vector, so there is no copy of the (N, nb) array."""
    N = len(w)
    out = np.empty((B, counts.shape[1]))
    for i in range(B):
        mw = np.bincount(rng.integers(0, N, N), minlength=N) * w
        out[i] = (mw @ counts) / mw.sum()
    return out


rng = np.random.default_rng()
RAA_dict = {}
for tag, label in zip(tags, labels):
    try:
        cv, sv, wv, pT_bins = load(tag, "v")
        cm_, sm, wm, pT_bins_m = load(tag, "m")
    except FileNotFoundError:
        print(f"Missing features for {tag}"); break
    assert np.array_equal(pT_bins, pT_bins_m)
    print(f"{tag}: {len(wv)} pp events, {len(wm)} AA events")

    pp_avg, pT_pp = full_estimate(cv, sv, wv)
    aa_avg, pT_aa = full_estimate(cm_, sm, wm)

    print("Bootstrapping pp..."); pp_reps = bootstrap_reps(cv, wv, n_bootstrap_samples, rng)
    print("Bootstrapping AA..."); aa_reps = bootstrap_reps(cm_, wm, n_bootstrap_samples, rng)

    RAA_avg = aa_avg / pp_avg
    # AA and pp are independent samples, so pair replicate i with replicate i
    # and take the spread of the ratio directly (no linear propagation).
    with np.errstate(divide="ignore", invalid="ignore"):
        rr = aa_reps / pp_reps
    rr = np.where(np.isfinite(rr), rr, np.nan)
    RAA_err = np.nanstd(rr, axis=0, ddof=1)
    pT_bin_avg = (pT_pp * pp_avg + pT_aa * aa_avg) / (pp_avg + aa_avg)

    RAA_dict[label] = {"RAA": RAA_avg, "RAA_err": RAA_err, "bin_avg_pT": pT_bin_avg}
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
    try:
        x = np.repeat(pT_bins, 2)[1:-1]  # shape (2N,)
        y_mean = np.repeat(RAA_dict[label]["RAA"], 2)
        y_upper = np.repeat(RAA_dict[label]["RAA"] + RAA_dict[label]["RAA_err"], 2)
        y_lower = np.repeat(RAA_dict[label]["RAA"] - RAA_dict[label]["RAA_err"], 2)
        axis.fill_between(x, y_lower, y_upper, color=color, alpha=0.3,
                          linewidth=0)  # Plot error band
        axis.plot(x, y_mean, color=color, lw=1.8, label=label)  # Plot step line
        axis.plot(RAA_dict[label]["bin_avg_pT"], RAA_dict[label]["RAA"], markersize=6, marker="o", color=color,
                  ls="none", zorder=10)  # Plot avg pT of bins
    except:
        pass
axis.set_xlabel(r"$p_T$ (GeV/$c$)", fontsize=14)
axis.set_ylabel(r"$R_{AA}$", fontsize=14)
axis.set_xlim(pTmin_RAA, pTmax_RAA)
fig.savefig("RAA_all.png")
axis.set_ylim(0.0, 1.5)
axis.set_xscale(x_scale)


def inplot_label(ax, lines, x=0.04, y=0.96, dy=0.065, fs=11):
    for k, (txt, kw) in enumerate(lines):
        ax.text(x, y - k * dy, txt, transform=ax.transAxes,
                ha="left", va="top", **{"fontsize": fs, **kw})


species_txt = r"charged pions ($\pi^{\pm}$)" if pids is not None else "all particles"
rap_txt = (rf"$|y| < {rapmax_RAA:g}$" if rapmin_RAA == 0
           else rf"${rapmin_RAA:g} < |y| < {rapmax_RAA:g}$")

inplot_label(axis, [
    ("APE Work in Progress", dict(weight="bold", fontsize=14)),
    (r"Pb-Pb $\sqrt{s_{NN}}$ = 5.02 TeV, 30-50%", {}),  # edit to match your run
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
fig.savefig("RAA.png")
