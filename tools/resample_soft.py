"""
Resample the soft particles of a stored medium: new frzout (Cooper-Frye) oversamples of its freeze-out surface, each run
through UrQMD, without a new hydro evolution.

    python tools/resample_soft.py SOURCE_DIR OUT_DIR --samples 2000 [--workers 6] [--chunk 25] [--t-switch 0.151]
                                  [--ymax 2]

SOURCE_DIR is a stored event (stored_events/...): surface.dat, viscous_14_moments_evo.dat and observables.json. OUT_DIR,
which must not exist, becomes a new stored event:

    particles_in.dat, particles_out.dat   the new oversamples (frzout's sample and UrQMD's output)
    observables.json                      that of SOURCE_DIR, with the soft entries (collision.soft_observables) and
                                          n_cf_samples of the new oversamples; resample_* entries record the origin
    viscous_14_moments_evo.dat, surface.dat   symbolic links to those of SOURCE_DIR

Point mode.EVENT at OUT_DIR/viscous_14_moments_evo.dat to use it. Its medium id (the hash of particles_out.dat,
media.medium_id) differs from that of SOURCE_DIR: hard events made with SOURCE_DIR keep the old one.

--t-switch must be the switching temperature of the hydro run that made the surface (soft_transport.hydro.T_SWITCH),
which observables.json does not record; the default is the configured one. Compare the printed multiplicities with
those of SOURCE_DIR to check it. --ymax is the half-width of the momentum rapidity range that frzout samples, 2 as
collision.generate_event: the soft particles are flat in eta only up to |eta| ~ 1.75 (and have flow only there).
For a boost-invariant (2+1D) medium a larger ymax extends the plateau exactly; the cost is proportional to it. frzout seeds itself from system entropy; each worker gets its own UrQMD seed.
"""
import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import collision  # noqa: E402
import config  # noqa: E402

URQMD_CONF = """# calculate until a late time
# output only the final timestep
tim 8000 8000

# read initial state from file 10
cto 40 2

# random seed
rsd {seed}

# write to file 30, suppress all others
f13
f14
f15
f16
f18
f19
f20
#f30

# end of file
xxx
"""  # the afterburner's default urqmd.conf (urqmd-afterburner/afterburner), with a seed
SOFT_KEYS = ("dNch_deta", "dET_deta", "pT_fluct_", "flow_N", "psi_", "v_", "dN_dy_", "mean_pT_")
LINKS = ("viscous_14_moments_evo.dat", "surface.dat")


def is_soft_key(key):
    """Entries of observables.json that come from the soft particles (not psi_e_n: those are the initial state's)."""
    return key.startswith(SOFT_KEYS) and not key.startswith("psi_e")


def run_chunk(args):
    """frzout oversamples and UrQMD in a directory of their own. Returns (directory, frzout particles per oversample)."""
    surface_path, n_samples, t_switch, ymax, seed, workdir = args
    import frzout
    os.makedirs(workdir)
    surface = frzout.Surface(**collision.read_surface(surface_path), ymax=ymax)  # 2 in collision.generate_event
    hrg = frzout.HRG(t_switch, species="urqmd", res_width=True)
    sizes = []
    with open(os.path.join(workdir, "particles_in.dat"), "w") as f:
        while len(sizes) < n_samples:
            parts = frzout.sample(surface, hrg)
            if parts.size == 0:
                continue
            sizes.append(parts.size)
            print("#", parts.size, file=f)
            for p in parts:
                print(p["ID"], *p["x"], *p["p"], file=f)
    with open(os.path.join(workdir, "urqmd.conf"), "w") as f:
        f.write(URQMD_CONF.format(seed=seed))
    with open(os.path.join(workdir, "afterburner.log"), "w") as log:
        subprocess.run(["afterburner", "particles_in.dat", "particles_out.dat"], cwd=workdir, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    return workdir, sizes


def concatenate(paths, out):
    with open(out, "wb") as f:
        for path in paths:
            with open(path, "rb") as g:
                shutil.copyfileobj(g, f)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="stored event directory with surface.dat and observables.json")
    parser.add_argument("out", help="new directory for the resampled event")
    parser.add_argument("--samples", type=int, required=True, help="number of oversamples")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--chunk", type=int, default=25, help="oversamples per UrQMD run (one worker each)")
    parser.add_argument("--t-switch", type=float, default=config.soft_transport.hydro.T_SWITCH,
                        help="[GeV] switching temperature of the hydro run (default: the configured one)")
    parser.add_argument("--ymax", type=float, default=2.0,
                        help="rapidity half-width of the frzout sample (default 2, as collision.generate_event)")
    parser.add_argument("--seed", type=int, default=None, help="for the UrQMD seeds of the workers (default: random)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)

    source, out = Path(args.source).resolve(), Path(args.out).resolve()
    if out.exists():
        parser.error(f"{out} exists")
    if shutil.which("afterburner") is None:
        parser.error("UrQMD's afterburner is not in the PATH (see local/ubuntu_install_duke.sh)")
    with open(source / "observables.json") as f:
        meta = json.load(f)

    workers = max(1, min(args.workers, args.samples))
    counts = [len(c) for c in np.array_split(np.arange(args.samples), -(-args.samples // args.chunk))]
    seeds = np.random.SeedSequence(args.seed).generate_state(len(counts)) % 900000000  # UrQMD wants a positive int
    tmp = Path(tempfile.mkdtemp(prefix=".resample_", dir=out.parent))
    start = time.time()
    logging.info(f"{args.samples} oversamples of {source} at T_switch = {args.t_switch} GeV, "
                 f"{len(counts)} chunks on {workers} workers")
    try:
        jobs = [(str(source / "surface.dat"), n, args.t_switch, args.ymax, int(s), str(tmp / f"chunk_{i:04d}"))
                for i, (n, s) in enumerate(zip(counts, seeds))]
        results = {}
        with ProcessPoolExecutor(workers) as pool:
            futures = {pool.submit(run_chunk, job): i for i, job in enumerate(jobs)}
            for done, future in enumerate(as_completed(futures), 1):
                results[futures[future]] = future.result()
                elapsed = time.time() - start
                logging.info(f"chunk {done}/{len(jobs)} done, {elapsed:.0f} s, "
                             f"~{elapsed / done * (len(jobs) - done):.0f} s left")
        results = [results[i] for i in range(len(jobs))]
        dirs, sizes = [r[0] for r in results], [n for r in results for n in r[1]]
        staging = tmp / "event"
        staging.mkdir()
        concatenate([os.path.join(d, "particles_in.dat") for d in dirs], staging / "particles_in.dat")
        concatenate([os.path.join(d, "particles_out.dat") for d in dirs], staging / "particles_out.dat")

        parts = collision.read_urqmd_output(staging / "particles_out.dat")
        n_out = len(np.unique(parts["sample"]))
        if n_out != args.samples:
            raise RuntimeError(f"UrQMD gave {n_out} oversamples, not {args.samples}")
        soft = collision.soft_observables(parts, args.samples)
        new = {k: v for k, v in meta.items() if not is_soft_key(k)}
        new.update(soft)
        new.update(n_cf_samples=args.samples, resample_source=str(source), resample_t_switch=args.t_switch,
                   resample_ymax=args.ymax,
                   resample_n_source_samples=meta.get("n_cf_samples"))
        with open(staging / "observables.json", "w") as f:
            json.dump(new, f, default=float)
        for name in LINKS:
            if (source / name).exists():
                os.symlink(source / name, staging / name)
        staging.rename(out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    logging.info(f"done in {time.time() - start:.0f} s: {out}")
    logging.info(f"frzout particles per oversample: {np.mean(sizes):.1f} +- {np.std(sizes) / np.sqrt(len(sizes)):.1f}")
    for key in ("dNch_deta", "dN_dy_pion", "dN_dy_kaon", "dN_dy_proton", "mean_pT_pion", "v_2", "psi_2", "v_3"):
        logging.info(f"  {key:13s} new {new[key]:9.4f}   source ({meta.get('n_cf_samples')} oversamples) "
                     f"{meta.get(key, float('nan')):9.4f}")


if __name__ == "__main__":
    main()
