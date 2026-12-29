"""
One HepMC3 stream of whole events from the output of evolve_jet.py (results/<run name>/hepmc/, see event_output.py), for Rivet or the
analysis scripts. Streams:

    aa      each hadronization of each hard event of m/, together with soft samples of its medium (s/<medium_id>):
            the collision as an experiment sees it
    truth   the hard events of m/ alone: the "truth level", without the soft particles
    pp      the pp references of v/
    soft    the soft events of s/ alone: minimum bias of the media, e.g. for a centrality calibration

The soft sample of a hard event in the aa stream:
    all     every oversample, each combination with 1 / (number of oversamples) of the hadronization's weight
    one     one oversample per hadronization, chosen in turn from an offset that depends on the hard event, so that
            different hard events start at different ones; full weight
Either way, each hard event counts once in all: its hadronizations share its weight (event_output.hard_events).

The output may be a named pipe, which Rivet reads as it is written, so that the combined events never take disk space:

    mkfifo /tmp/ape_aa.hepmc
    python combine_events.py results/<run name>/hepmc /tmp/ape_aa.hepmc --stream aa --centrality 40 &
    rivet -a ANALYSIS:cent=GEN /tmp/ape_aa.hepmc

--centrality sets the GenHeavyIon centrality [%] that Rivet's cent=GEN option reads; trento's events don't know theirs.
Rivet takes the event weights as they are; its statistical errors count every written event as independent, which the
hadronizations and soft samples of one hard event are not.

Every event but the soft ones gets the cross section of the hard process per pair of nucleons as GenCrossSection, from cross_section.json of the run
(cross_section.py). Without that file a stream has none, with a warning: Rivet's absolute normalizations are then meaningless, ratios are not affected.
"""
import argparse
import logging
import os
import sys

import numpy as np
import pyhepmc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cross_section  # noqa: E402
import event_output  # noqa: E402

STREAMS = ("aa", "truth", "pp", "soft")
PAIRINGS = ("all", "one")


def hepmc_files(directory):
    """The HepMC files of a directory of the output, sorted."""
    if not os.path.isdir(directory):
        return []
    return sorted(e.path for e in os.scandir(directory) if e.is_file() and not e.name.startswith(".")
                  and (e.name.endswith(".dat") or e.name.endswith(".dat.gz")))


def read_events(path):
    with pyhepmc.open(path) as f:
        for event in f:
            yield event


def attribute(event, name, type_=str):
    return event.attributes[name].astype(type_)


class SoftSamples:
    """The final particles of each oversample of a medium's soft event, read once per medium: arrays (px, py, pz, e, m, pid)."""

    def __init__(self, hepmc_dir):
        self.directory = os.path.join(hepmc_dir, "s")
        self.cache = {}

    def path(self, medium_id):
        for ext in (".dat", ".dat.gz"):
            path = os.path.join(self.directory, medium_id + ext)
            if os.path.exists(path):
                return path
        raise FileNotFoundError(f"No soft event for medium {medium_id} in {self.directory}.")

    def __call__(self, medium_id):
        if medium_id not in self.cache:
            samples = []
            for event in read_events(self.path(medium_id)):
                p = event.numpy.particles
                final = p.status == 1
                m = np.sqrt(np.maximum(p.e ** 2 - p.px ** 2 - p.py ** 2 - p.pz ** 2, 0.0))
                samples.append(tuple(np.array(a[final]) for a in (p.px, p.py, p.pz, p.e, m, p.pid)))
            self.cache = {medium_id: samples}  # hard events of one medium usually come together: keep the last one only
        return self.cache[medium_id]


def add_soft(event, sample):
    """Add the soft hadrons of a sample to a hard event: a pseudo-particle out of the end vertex of its beam along +z, that
    decays into them. See event_output.py."""
    beams = [p for p in event.particles if p.status == 4]
    beam = max(beams, key=lambda p: p.momentum.pz)
    vertex = beam.end_vertex
    if vertex is None:
        vertex = pyhepmc.GenVertex()
        vertex.add_particle_in(beam)
        event.add_vertex(vertex)
    ball, decay = event_output.fireball(*sample)
    vertex.add_particle_out(ball)
    event.add_vertex(decay)


def soft_choices(label, hadronization, n_samples, pairing):
    """Indices of the soft samples of one hadronization, and the factor of its weight."""
    if pairing == "all":
        return range(n_samples), 1.0 / n_samples
    return [(label + hadronization) % n_samples], 1.0


def aa_events(hepmc_dir, pairing="all", max_files=None):
    """The hard events of m/ with soft samples of their medium."""
    soft = SoftSamples(hepmc_dir)
    for path in hepmc_files(os.path.join(hepmc_dir, "m"))[:max_files]:
        first = next(read_events(path))
        samples = soft(attribute(first, "medium_id"))
        label = attribute(first, "hard_label", int)
        # Read the file again for every soft sample: a GenEvent can't be copied.
        for j in range(len(samples)):
            for event in read_events(path):
                chosen, factor = soft_choices(label, attribute(event, "hadronization", int), len(samples), pairing)
                if j not in chosen:
                    continue
                add_soft(event, samples[j])
                event.weights = [w * factor for w in event.weights]
                event.attributes["soft_sample"] = j + 1
                yield event


def stream(hepmc_dir, kind, pairing="all", max_files=None):
    if kind == "aa":
        yield from aa_events(hepmc_dir, pairing, max_files)
        return
    directory = {"truth": "m", "pp": "v", "soft": "s"}[kind]
    for path in hepmc_files(os.path.join(hepmc_dir, directory))[:max_files]:
        yield from read_events(path)


def pb_cross_section(sigma):
    xs = pyhepmc.GenCrossSection()
    xs.set_cross_section(sigma["sigma_mb"] * 1e9, sigma["error_mb"] * 1e9)  # mb -> pb
    return xs


def write_stream(events, out, centrality=None, sigma=None):
    """
    Write events to out (a path, or - for stdout), numbered from 0, with one run info. Returns their number. sigma: the content of the run's
    cross_section.json, or None. A cross section that the events have already is dropped: those of runs before 2026-12-29 are wrong.
    """
    info = None
    n = 0
    with pyhepmc.open(sys.stdout.buffer if out == "-" else out, "w") as f:
        for event in events:
            if info is None:  # the first event's weight name: pythia, or Default for soft events
                info = event_output.run_info(event.run_info.weight_names[0])
            event.run_info = info
            event.event_number = n
            if sigma is not None:
                event.cross_section = pb_cross_section(sigma)
            elif "GenCrossSection" in event.attributes:
                del event.attributes["GenCrossSection"]
            if centrality is not None:
                hi = event.heavy_ion or pyhepmc.GenHeavyIon()
                hi.centrality = centrality
                event.heavy_ion = hi
            f.write(event)
            n += 1
    return n


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("hepmc_dir", help="results/hepmc of a run")
    parser.add_argument("out", help="output file or named pipe, - for stdout; .gz compresses")
    parser.add_argument("--stream", choices=STREAMS, default="aa")
    parser.add_argument("--pairing", choices=PAIRINGS, default="all", help="soft samples of each hadronization (aa)")
    parser.add_argument("--centrality", type=float, default=None, help="GenHeavyIon centrality [%%] for Rivet's cent=GEN")
    parser.add_argument("--max-files", type=int, default=None, help="only the first hard-event (or soft) files")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, force=True)
    if args.stream == "pp" and args.centrality is not None:
        parser.error("--centrality is for nuclear streams")
    sigma = None
    if args.stream != "soft":
        run_dir = cross_section.run_dir_of(args.hepmc_dir)
        if (run_dir / cross_section.FILE_NAME).exists():
            sigma = cross_section.load(run_dir)  # Raises if it does not belong to these events
        else:
            logging.warning(f"No {cross_section.FILE_NAME} in {run_dir}: the events get no cross section. See cross_section.py.")
    n = write_stream(stream(args.hepmc_dir, args.stream, args.pairing, args.max_files), args.out, args.centrality, sigma)
    logging.info(f"Wrote {n} events.")


if __name__ == "__main__":
    main()
