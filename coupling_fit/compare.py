"""
Compares two runs of the coupling fit that share their hard events, for example with different models (--ape-config of run.py).

    python coupling_fit/compare.py DIR_A DIR_B --labels "two loops" "one loop" --events 1200 --plot FILE.png

Both are fitted again with the same number of events and the same bootstrap replicas, so that the errors of the differences contain the correlation of
the simulations. The data are the same in both, so their errors nearly cancel in A - B and are left out there. The runs are only read.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
os.environ.setdefault("APE_CONFIG", os.path.join(HERE, "ape_config.yml"))  # fit_jets imports generate.py, only for the names of the jets

import numpy as np  # noqa: E402
import yaml  # noqa: E402

import fit as fitting  # noqa: E402


def load(directory, events, settings):
    with open(os.path.join(directory, "state.json")) as f:
        nodes = np.array(json.load(f)["couplings"])
    n_chunks = events // settings["generation"]["EVENTS_PER_CHUNK"]
    hadrons, plot = fitting.fit_all(directory, nodes, n_chunks, settings, os.path.join(HERE, settings["fit"]["DATA"]))
    jets, plots, _ = fitting.fit_jets(directory, nodes, n_chunks, settings)
    fits = {"hadrons": hadrons["main"], "hadrons > 48 GeV": hadrons["cross_check"], **{name: r["main"] for name, r in jets.items()}}
    return {"events": hadrons["simulation"]["events"], "fits": fits, "plots": {"hadrons": plot, **plots}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dirs", nargs=2)
    parser.add_argument("--labels", nargs=2, default=["A", "B"])
    parser.add_argument("--events", type=int, required=True)
    parser.add_argument("--plot")
    args = parser.parse_args()
    with open(os.path.join(HERE, "settings.yml")) as f:
        settings = yaml.safe_load(f)
    with ProcessPoolExecutor(2) as pool:
        a, b = pool.map(load, args.dirs, [args.events] * 2, [settings] * 2)
    print(f"Events: {a['events']} and {b['events']}")
    if a["events"] != b["events"]:
        print("Not the same events: the errors of A - B are too large or too small.")
    print(f"{'ALPHA_MAX':18s}{args.labels[0]:>28s}{args.labels[1]:>28s}      A - B (simulation)")
    text = lambda r: f"{r['alpha_max']:.3f} +- {r['error']:.3f}" + (" " if r["interpolated"] else "*")
    for name in a["fits"]:
        x, y = a["fits"][name], b["fits"][name]
        print(f"{name:18s}{text(x):>28s}{text(y):>28s}      {x['alpha_max'] - y['alpha_max']:+.3f} +- {np.std(x['replicas'] - y['replicas'], ddof=1):.3f}")
    print("* outside of the simulated couplings\n\nRelative to the hadrons of the same run, difference with the errors of data and simulation")
    for name in list(a["plots"])[1:]:
        d = [fitting.difference(run["fits"][name], run["fits"]["hadrons"]) for run in (a, b)]
        change = np.std((a["fits"][name]["replicas"] - a["fits"]["hadrons"]["replicas"]) - (b["fits"][name]["replicas"] - b["fits"]["hadrons"]["replicas"]), ddof=1)
        cells = [f"{x['difference']:+.3f} +- {x['error']:.3f} " for x in d]
        print(f"{name:18s}{cells[0]:>28s}{cells[1]:>28s}      {d[0]['difference'] - d[1]['difference']:+.3f} +- {change:.3f}")
    print("\nJet R_AA, model / data, mean of the bins, at the ALPHA_MAX of the hadrons of the same run (error: simulation, at this ALPHA_MAX)")
    for name in list(a["plots"])[1:]:
        cells = []
        for run in (a, b):
            data, surface = run["plots"][name]["data"], run["plots"][name]["surface"]
            alpha = run["fits"]["hadrons"]["alpha_max"]
            ratio = lambda theta: (np.exp(surface.ln_RAA(alpha, theta)[:, 0]) / data["R"]).mean(axis=1)
            cells.append(f"{ratio(surface.theta)[0]:.2f} +- {ratio(surface.replicas).std(ddof=1):.2f} ")
        print(f"{name:18s}{cells[0]:>28s}{cells[1]:>28s}")
    if args.plot:
        plot(args.plot, a, b, args.labels, args.events)


def plot(path, a, b, labels, events):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter, ScalarFormatter

    INK, MUTED, colors = "#191919", "#666666", ("#257de0", "#f47230")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2), layout="constrained")
    panels = (("hadrons", "CMS charged hadrons, 30-50%", None), ("ATLAS_0.4", "ATLAS jets, R = 0.4: own fit (solid), at the hadrons' value (dashed)", "hadrons"),
              ("ALICE_0.4", "ALICE charged-particle jets, R = 0.4: the same", "hadrons"))
    for ax, (name, title, other) in zip(axes.flat, panels):
        data = a["plots"][name]["data"]
        center = np.sqrt(data["lo"] * data["hi"])
        for run, label, color in zip((a, b), labels, colors):
            surface = run["plots"][name]["surface"]
            for key, style in ((name, "-"),) + (((other, "--"),) if other else ()):
                alpha = run["fits"][key]["alpha_max"]
                best, spread = surface.ln_RAA(alpha, surface.theta)[0, 0], surface.ln_RAA(alpha, surface.replicas)[:, 0].std(axis=0, ddof=1)
                ax.plot(center, np.exp(best), color=color, ls=style, lw=2, label=rf"{label}, $\alpha_{{max}}$ = {alpha:.3f}")
                if style == "-":
                    ax.fill_between(center, np.exp(best - spread), np.exp(best + spread), color=color, alpha=0.18, lw=0)
        ax.errorbar(center, data["R"], yerr=data["R"] * data["stat"], fmt="o", ms=5, color=INK, lw=1.5, zorder=5, label="data, stat. (box: syst.)")
        ax.bar(center, 2 * data["R"] * data["sys"], bottom=data["R"] * (1 - data["sys"]), width=0.5 * (data["hi"] - data["lo"]), fill=False, edgecolor=INK, lw=0.8)
        ax.set(xscale="log", xlabel=r"$p_T$ [GeV]", ylabel=r"$R_{AA}$", ylim=(0, 1.1))
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks([t for t in (20, 30, 50, 70, 100, 150, 200) if 0.95 * center[0] < t < 1.05 * center[-1]])
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.axhline(1, color=MUTED, lw=0.8)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax, names = axes.flat[3], list(a["fits"])
    y = np.arange(len(names))[::-1]
    for run, label, color, shift in zip((a, b), labels, colors, (0.13, -0.13)):
        ax.errorbar([run["fits"][n]["alpha_max"] for n in names], y + shift, xerr=[run["fits"][n]["error"] for n in names], fmt="o", ms=5, lw=1.5, color=color, label=label)
    ax.set_yticks(y, names, fontsize=8.5)
    ax.set(xlabel=r"$\alpha_{max}$ (error: data and simulation)")
    ax.set_title(f"Fitted values, {events} events each", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED, labelcolor=INK)
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main()
