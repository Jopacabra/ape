"""
Stage 2 of charged-hadron v_n(pT): scalar product (SP) with the soft particles as reference, as CMS (arXiv:1702.00630,
HEPData ins1511868) with its forward calorimeters:

    v_n{SP}(pT) = < Re[u_n Q_n,ref^*] > / sqrt( < Re[Q_n,A Q_n,B^*] > )

u_n = exp(i n phi) of a particle of interest (POI) in the pT bin, averaged over the POIs of all collisions, and Q_A, Q_B
the two reference sub-events (eta < 0, eta > 0) of stage 1; a POI at eta > 0 is correlated with Q_A, one at eta < 0
with Q_B. Only the soft particles make the reference.

Choices and what they mean:
- Reference window 1 <= |eta| < 2, not CMS's 3 < |eta| < 5: the soft event has flow only up to |eta| ~ 2 (frzout samples
  |y| < 2). POI and reference sub-event are then at least 1 unit apart, so for soft POIs the short-range non-flow
  (resonance decays in UrQMD) is suppressed, though less than with CMS's 3 units.
- Hard POIs (m/) are correlated with the mean reference of their medium over its soft oversamples. A hard event is
  independent of the soft particles given the medium, so there is no non-flow between them: the "truth" v_n is the
  correlation of the hard particles with the medium's flow, the quantity of interest. In data, the jets' own particles
  in the reference add some non-flow at high pT, which |Delta eta| > 3 keeps small.
- Hard events are combined with the soft particles per collision, as in RAA_stage2.py: each collision has
  N_hard = <Ncoll> sigma_gen / sigma_NN hard scatterings of the generated kind, so
      v_n(with soft) = [num_soft + N_hard num_hard] / [count_soft + N_hard count_hard] / sqrt(ref)
  i.e. the yield-weighted mean of the soft and hard v_n. This curve is the one to compare with data at all pT. The hard
  ("truth") curve alone is not comparable below pT_comparable_min, where the soft particles dominate the yield.
- The pp references (v/) are correlated with the medium's reference as well: their v_n must be zero within errors (a
  null test of the method; their production points come from the medium, but nothing else does).
- Errors: bootstrap over hard events and over random groups of particles of each soft oversample (stage 1), so that the
  reference's own statistical error is included even with a single oversample; sigma_gen (cross_section.json of the run,
  see cross_section.py) is held fixed.

Physics limits: an averaged medium (Duke_avg, one smooth event) has no event-by-event fluctuations, so its v_2 lacks
the fluctuation part of v_2{SP} and its v_3 is ~0 by symmetry; compare v_3 only with event-by-event media.
"""
import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.ticker import AutoMinorLocator
sys.path.insert(0, '..')
import cross_section

# ---------------- settings ----------------
feature_dir = "features_vn/"
tags = ["g2_0"]                         # must match the stage-1 `runs` keys
labels = ["APE PbPb 30-50%, g=2.0"]
label_colors = ["red"]
n_bootstrap_samples = 1000
include_soft = True                     # also show v_n with the soft particles (needs cross_section.json of the run)
show_pp_null_test = True                # v_n of the pp references against the medium's reference: must be ~0
sigma_NN_mb = 70.0                      # inelastic NN cross section [mb]: 10 x trento's CROSS_SECTION [fm^2] of the run
pT_comparable_min = 6.0                 # [GeV] bins of the hard-only curve wholly below are cross-hatched (not comparable)

data_dir = "HEPData-ins1511868-v1-csv"  # CMS, arXiv:1702.00630: v_n{SP}, |eta| < 1, |Delta eta| > 3
data_tables = {2: {"30-40%": 5, "40-50%": 6}, 3: {"30-40%": 12, "40-50%": 13}}
system_label = r"Pb-Pb $\sqrt{s_{NN}}$ = 5.02 TeV, 30-50%"  # edit to match your run
out_png = "vn_chargedparticles.png"
# ------------------------------------------


def load(tag, case):
    d = np.load(os.path.join(feature_dir, tag, f"{case}.npz"))
    return {k: d[k] for k in d.files}


def bootstrap_mult(N, rng):
    return np.bincount(rng.integers(0, N, N), minlength=N).astype(np.float64)


class Soft:
    """The soft particle groups of stage 1, summed per oversample and averaged per medium."""

    def __init__(self, s, media):
        self.s = s
        keys = np.char.add(np.char.add(s["medium_id"], "#"), s["sample"].astype(str))
        self.oversamples, self.row_oversample = np.unique(keys, return_inverse=True)
        medium_of_oversample = np.array([k.split("#")[0] for k in self.oversamples])
        missing = set(media) - set(medium_of_oversample)
        if missing:
            raise ValueError(f"no soft event for media {sorted(missing)}")
        self.oversample_medium = np.array([list(media).index(m) if m in media else -1 for m in medium_of_oversample])
        self.n_media = len(media)

    def per_medium(self, mult=None):
        """Per medium: mean over oversamples of (soft POI numerator (NH, NB), POI counts (NB), reference
        Re[Q_A Q_B^*] (NH)), and the mean Q_A, Q_B (NH) for the hard POIs."""
        s = self.s
        m = np.ones(len(self.row_oversample)) if mult is None else mult
        n_os = len(self.oversamples)

        def per_oversample(x):
            out = np.zeros((n_os,) + x.shape[1:], dtype=x.dtype)
            np.add.at(out, self.row_oversample, m.reshape((-1,) + (1,) * (x.ndim - 1)) * x)
            return out

        U, C, QA, QB = (per_oversample(s[k]) for k in ("U", "counts", "QA", "QB"))
        num = np.real(U[:, :, 0, :] * np.conj(QA)[:, :, None] + U[:, :, 1, :] * np.conj(QB)[:, :, None])
        ref = np.real(QA * np.conj(QB))
        keep = self.oversample_medium >= 0
        k = self.oversample_medium[keep]
        n = np.bincount(k, minlength=self.n_media).astype(np.float64)

        def mean(x):
            out = np.zeros((self.n_media,) + x.shape[1:], dtype=x.dtype)
            np.add.at(out, k, x[keep])
            return out / n.reshape((-1,) + (1,) * (x.ndim - 1))

        return mean(num), mean(C), mean(ref), mean(QA), mean(QB)


def hard_terms(h, medium_index, QA, QB, weights):
    """sum over hard events of weight * (Re[U Q^*] (NH, NB), counts (NB)), with each event's medium's mean reference."""
    K = QA.shape[0]
    num = np.zeros(h["U"].shape[1:2] + h["U"].shape[3:])
    cnt = np.zeros(h["counts"].shape[1])
    for k in range(K):
        sel = medium_index == k
        if not sel.any():
            continue
        wk = weights[sel]
        Uk = np.tensordot(wk, h["U"][sel], 1)  # (NH, 2, NB)
        num += np.real(Uk[:, 0, :] * np.conj(QA[k])[:, None] + Uk[:, 1, :] * np.conj(QB[k])[:, None])
        cnt += wk @ h["counts"][sel]
    return num, cnt


def vn_estimates(m, v, soft, media_index_m, media_index_v, W_medium, n_hard, mult_m=None, mult_v=None, mult_s=None):
    """dict of v_n (NH, NB): truth (hard POIs), with_soft, soft (soft POIs alone), pp (null test)."""
    s_num, s_cnt, s_ref, QA, QB = soft.per_medium(mult_s)
    ref = W_medium @ s_ref  # per collision
    with np.errstate(invalid="ignore"):
        norm = np.where(ref > 0, np.sqrt(ref), np.nan)[:, None]
    wm = m["w"] * (1 if mult_m is None else mult_m) * m["ncoll"]  # binary scaling across media
    h_num, h_cnt = hard_terms(m, media_index_m, QA, QB, wm)
    h_num, h_cnt = h_num / wm.sum(), h_cnt / wm.sum()  # per hard event (Ncoll-weighted mean)
    sn, sc = np.tensordot(W_medium, s_num, 1), W_medium @ s_cnt  # per collision
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        out["truth"] = h_num / h_cnt / norm
        out["with_soft"] = (sn + n_hard * h_num) / (sc + n_hard * h_cnt) / norm
        out["soft"] = sn / sc / norm
        if v is not None:
            wv = v["w"] * (1 if mult_v is None else mult_v)
            p_num, p_cnt = hard_terms(v, media_index_v, QA, QB, wv)
            out["pp"] = p_num / p_cnt / norm
    return out


def read_cms(table):
    df = pd.read_csv(os.path.join(data_dir, f"Table{table}.csv"), comment="#")
    pt, vn = df.iloc[:, 0].values, df.iloc[:, 1].values
    err = np.sqrt(df["stat +"].values ** 2 + df["sys +"].values ** 2)
    return pt, vn, err


rng = np.random.default_rng()
results = {}
for tag, label in zip(tags, labels):
    try:
        m, s = load(tag, "m"), load(tag, "s")
    except FileNotFoundError as ex:
        print(f"Missing features for {tag}: {ex}"); continue
    v = None
    if show_pp_null_test:
        try:
            v = load(tag, "v")
        except FileNotFoundError:
            print(f"{tag}: no pp features (v.npz): no null test")
    harmonics, pT_bins = list(m["harmonics"]), m["pT_bins"]
    assert np.array_equal(pT_bins, s["pT_bins"]) and list(s["harmonics"]) == harmonics
    if np.any(~np.isfinite(m["ncoll"])):
        raise ValueError(f"{tag}: hard events without medium_ncoll")

    media, media_index_m = np.unique(m["medium_id"], return_inverse=True)
    media_index_v = None
    if v is not None:
        v = {k: x[np.isin(v["medium_id"], media)] if np.ndim(x) and len(x) == len(v["w"]) else x for k, x in v.items()}
        media_index_v = np.searchsorted(media, v["medium_id"])
    soft = Soft(s, list(media))
    W_medium = np.bincount(media_index_m, weights=m["w"], minlength=len(media)) / m["w"].sum()  # collisions per medium

    print(f"{tag}: {len(m['w'])} hard events, {len(media)} media, {len(soft.oversamples)} soft oversamples")
    n_hard = np.nan  # only for the curve with soft particles
    if include_soft:
        n_hard = cross_section.hard_per_collision(m, sigma_NN_mb, (m["w"] @ m["ncoll"]) / m["w"].sum())

    args = (m, v, soft, media_index_m, media_index_v, W_medium, n_hard)
    central = vn_estimates(*args)
    reps = {k: [] for k in central}
    for _ in range(n_bootstrap_samples):
        r = vn_estimates(*args, mult_m=bootstrap_mult(len(m["w"]), rng),
                         mult_v=None if v is None else bootstrap_mult(len(v["w"]), rng),
                         mult_s=bootstrap_mult(len(s["counts"]), rng))
        for k in r:
            reps[k].append(r[k])
    with warnings.catch_warnings():  # bins without particles (e.g. no soft ones at high pT) stay NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        err = {k: np.nanstd(np.array(reps[k]), axis=0, ddof=1) for k in reps}
    results[label] = (central, err)
    for h, n in enumerate(harmonics):
        for k in central:
            print(f"  v{n} {k:9s}", np.array2string(central[k][h], precision=3), "+-",
                  np.array2string(err[k][h], precision=3))

# ---------------- plot ----------------
if results:
    fig, axes = plt.subplots(1, len(harmonics), figsize=(6.5 * len(harmonics), 5.5), squeeze=False)
    x = np.repeat(pT_bins, 2)[1:-1]
    low = np.repeat(pT_bins[1:] <= pT_comparable_min * (1 + 1e-9), 2)
    for h, (n, axis) in enumerate(zip(harmonics, axes[0])):
        tables = data_tables.get(n, {})
        colors = cm.viridis(np.linspace(0.15, 0.75, max(len(tables), 1)))
        for (cent, table), color in zip(tables.items(), colors):
            pt, vn, e = read_cms(table)
            axis.errorbar(pt, vn, yerr=e, fmt="o", color=color, markersize=4, capsize=2, label=f"CMS {cent}")
        for (label, (central, err)), color in zip(results.items(), label_colors):
            curves = [("truth", "--", "hard only (truth)")]
            if include_soft:
                curves.insert(0, ("with_soft", "-", "with soft"))
            if "pp" in central:
                curves.append(("pp", ":", "pp ref. (null test)"))
            for key, ls, what in curves:
                y, dy = np.repeat(central[key][h], 2), np.repeat(err[key][h], 2)
                c = "grey" if key == "pp" else color
                axis.fill_between(x, y - dy, y + dy, color=c, alpha=0.2, linewidth=0)
                if key == "truth" and low.any():
                    axis.fill_between(x, y - dy, y + dy, where=low, facecolor="none", edgecolor=c, hatch="xx",
                                      alpha=0.5, linewidth=0)
                axis.plot(x, y, color=c, ls=ls, lw=1.8, label=f"{label}, {what}")
        axis.axhline(0, color="black", lw=0.8)
        axis.set_xscale("log")
        axis.set_xlim(pT_bins[0], pT_bins[-1])
        axis.set_xlabel(r"$p_T$ (GeV/$c$)", fontsize=14)
        axis.set_ylabel(rf"$v_{{{n}}}\{{\mathrm{{SP}}\}}$", fontsize=14)
        axis.yaxis.set_minor_locator(AutoMinorLocator())
        axis.tick_params(which="both", direction="in", top=True, right=True)
        axis.text(0.04, 0.96, "APE Work in Progress", transform=axis.transAxes, ha="left", va="top",
                  fontsize=13, weight="bold")
        axis.text(0.04, 0.89, system_label + "\n" + r"charged hadrons, $|\eta| < 1$", transform=axis.transAxes,
                  ha="left", va="top", fontsize=10)
        axis.legend(fontsize=8, loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print(f"Saved {out_png}")
