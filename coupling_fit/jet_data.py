"""
Jet R_AA in 30-50% PbPb at 5.02 TeV, from the HEPData tables in data/jets/, in the form of fit.load_data: bin edges "lo", "hi",
"R", and relative, symmetric errors "stat", "sys", "taa", "lumi". Truth-level jets, corrected for the background and unfolded, as the model makes them (generate.py).

    ATLAS   arXiv:1805.05635  full jets, R = 0.4, |y| < 2.8. Only 30-40% and 40-50%: combined into 30-50% at 79 - 199 GeV, see atlas().
    CMS     arXiv:2102.13080  full jets, R = 0.2 - 1.0, |eta| < 2, 30-50% only at 250 - 400 GeV (2 bins).
    ALICE   arXiv:2303.00592  charged-particle jets, R = 0.2 - 0.6, |eta| < 0.9 - R. R_AA as the ratio of the spectra, see alice().

The same loaders as analysis/RAA_jet_stage2.py, which plots them, with relative errors and ATLAS combined into 30-50%.
"""
import csv
import os

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "jets")
ATLAS_DIR, CMS_DIR, ALICE_DIR = (os.path.join(HERE, d) for d in ("ATLAS_1805.05635", "CMS_2102.13080", "ALICE_2303.00592"))
ALICE_EDGES = np.array([20, 30, 40, 50, 60, 70, 85, 100, 120, 140.])  # Not tabulated: the tables give the centres
SOURCES = {"ATLAS": ("full", (0.4,)), "CMS": ("full", (0.4, 0.6, 1.0)), "ALICE": ("charged", (0.4, 0.6))}  # Kind of jets, radii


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


def symmetric(values, columns, name):
    """Mean of |down| and up of the columns '<name> -', '<name> +'."""
    return 0.5 * (np.abs(values[:, columns.index(f"{name} -")]) + np.abs(values[:, columns.index(f"{name} +")]))


def atlas_centrality(table):
    """One centrality class: bin edges, R_AA, absolute errors and the fractional T_AA error."""
    (meta, cols, v), = hepdata_blocks(os.path.join(ATLAS_DIR, f"Table{table}.csv"))
    lo, hi, R = v[:, 1], v[:, 2], v[:, cols.index("RAA")]
    # The T_AA column is fractional (the same at every pT, and = error / <T_AA> of Table 1), the luminosity column absolute
    taa = symmetric(v, cols, "sys TAA uncertainty")
    return dict(lo=lo, hi=hi, R=R, stat=symmetric(v, cols, "stat"), sys=symmetric(v, cols, "sys"), taa=taa,
                lumi=symmetric(v, cols, "sys luminosity uncertainty"), centrality=meta["CENTRALITY"])


def atlas_taa():
    """<T_AA> [1/mb] of 30-40% and 40-50%, Table 1."""
    blocks = hepdata_blocks(os.path.join(ATLAS_DIR, "Table1.csv"))
    (_, cols, v), = [b for b in blocks if "<TAA> [1/MB]" in b[1]]
    return [float(v[v[:, 1] == low, 3][0]) for low in (30.0, 40.0)]


def atlas(R):
    """
    30-50% from 30-40% and 40-50%, in the bins they share: 79 - 199 GeV. Above, 40-50% has wider bins (199 - 251 - 398). With equal numbers of events in the two classes,
        R_AA(30-50%) = (T_1 R_1 + T_2 R_2) / (T_1 + T_2),   T = <T_AA>.
    Statistical errors are independent between the classes, and between bins: the correlations ATLAS gives (Tables 31, 32) are
    in the finer bins of the spectra, and the statistical errors (0.4 - 1%) are small next to T_AA (3.5%) and luminosity (1.9%). The
    systematic, T_AA and luminosity errors are taken as fully correlated between the classes: the same jet energy scale and
    unfolding, the same Glauber model and the same pp luminosity. This is an assumption, the publication does not say.
    """
    if R != 0.4:
        raise ValueError("ATLAS has R = 0.4 only.")
    classes = [atlas_centrality(22), atlas_centrality(23)]
    bins = lambda c: set(zip(c["lo"], c["hi"]))
    shared = bins(classes[0]) & bins(classes[1])
    for c in classes:
        keep = np.array([b in shared for b in zip(c["lo"], c["hi"])])
        for key in ("lo", "hi", "R", "stat", "sys", "taa", "lumi"):
            c[key] = c[key][keep]
    if not np.array_equal(classes[0]["hi"], classes[1]["hi"]):
        raise ValueError("ATLAS: the bins of 30-40% and 40-50% differ.")
    w = np.array(atlas_taa()) / sum(atlas_taa())
    R_comb = sum(wk * c["R"] for wk, c in zip(w, classes))
    linear = lambda key: sum(wk * c[key] for wk, c in zip(w, classes)) / R_comb
    return dict(lo=classes[0]["lo"], hi=classes[0]["hi"], R=R_comb, stat=np.sqrt(sum((wk * c["stat"]) ** 2 for wk, c in zip(w, classes))) / R_comb,
                sys=linear("sys"), taa=sum(wk * c["taa"] * c["R"] for wk, c in zip(w, classes)) / R_comb, lumi=linear("lumi"),
                label="ATLAS 30-40% + 40-50%, $|y| < 2.8$")


def cms(R):
    files = {0.4: "Figure7-3.csv", 0.6: "Figure7-4.csv", 1.0: "Figure7-6.csv"}
    if R not in files:
        raise ValueError(f"CMS: no table copied for R = {R}.")
    for meta, cols, v in hepdata_blocks(os.path.join(CMS_DIR, files[R])):
        if float(meta["R"]) == R and meta["CENTRALITY [pct]"] == "30-50":
            v = v[np.isfinite(v[:, cols.index("RAA")])]
            R_AA = v[:, cols.index("RAA")]
            return dict(lo=v[:, 1], hi=v[:, 2], R=R_AA, stat=symmetric(v, cols, "stat") / R_AA, sys=symmetric(v, cols, "sys") / R_AA,
                        taa=symmetric(v, cols, "TAA") / R_AA, lumi=symmetric(v, cols, "lumi") / R_AA, label=r"CMS 30-50%, $|\eta| < 2$")
    raise ValueError(f"CMS: no 30-50% table for R = {R}.")


def alice(R):
    """
    R_AA as the ratio of the spectra of Fig. 3b (Pb-Pb / <T_AA>, and pp), with the ML background correction, errors of the two in
    quadrature. Not the R_AA table of Fig. 4: for R = 0.4, 30-50% HEPData v1 has the values one pT bin too high (see
    analysis/RAA_jet_stage2.py). For the R_AA tables that are right, this ratio reproduces values and errors. No T_AA or luminosity
    error is tabulated separately; they are small next to the systematic errors (17 - 38%).
    """
    (_, _, aa), = hepdata_blocks(os.path.join(ALICE_DIR, f"Figure3btopR0{round(100 * R)}.csv"))
    pp, = [v for _, cols, v in hepdata_blocks(os.path.join(ALICE_DIR, "Figure3bbottom.csv"))
           if cols[1] == f"Jet production spectra R = {R:g}"]
    pp = pp[[list(pp[:, 0]).index(x) for x in aa[:, 0]]]
    # Columns: pT, spectrum, stat +, stat -, sys +, sys -
    rel = lambda t, k: 0.5 * (np.abs(t[:, k]) + np.abs(t[:, k + 1])) / t[:, 1]
    i = np.searchsorted(ALICE_EDGES, aa[:, 0]) - 1
    if not np.allclose((ALICE_EDGES[i] + ALICE_EDGES[i + 1]) / 2, aa[:, 0]):
        raise ValueError("ALICE: the pT of the table are not the centres of ALICE_EDGES.")
    zero = np.zeros(len(aa))
    return dict(lo=ALICE_EDGES[i], hi=ALICE_EDGES[i + 1], R=aa[:, 1] / pp[:, 1], stat=np.hypot(rel(aa, 2), rel(pp, 2)),
                sys=np.hypot(rel(aa, 4), rel(pp, 4)), taa=zero, lumi=zero, label=rf"ALICE 30-50%, $|\eta| < {0.9 - R:.1f}$")


def load(name, pT_min, pT_max):
    """Data set "<experiment>_<R>", e.g. "ATLAS_0.4", restricted to the bins inside [pT_min, pT_max]. Also returns (kind, R)."""
    experiment, R = name.split("_")
    R = float(R)
    kind, radii = SOURCES[experiment]
    if R not in radii:
        raise ValueError(f"{experiment} data are set up for R = {radii} only, not {R}.")
    data = {"ATLAS": atlas, "CMS": cms, "ALICE": alice}[experiment](R)
    keep = (data["lo"] >= pT_min - 1e-6) & (data["hi"] <= pT_max + 1e-6)
    if not keep.any():
        raise ValueError(f"{name}: no bins inside {pT_min} - {pT_max} GeV.")
    out = {key: value[keep] if isinstance(value, np.ndarray) else value for key, value in data.items()}
    return out, kind, R
