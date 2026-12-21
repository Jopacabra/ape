"""
The media that hard partons are evolved in, all plasma.plasma objects: make_medium(event) builds the one that mode.EVENT names,
for evolve_jet.py, the coupling fit and tests. The analytic media are also functions with their parameters as arguments.

The functions of a medium are only evaluated on its grid here: the medium holds plain arrays, so it stays picklable for the
worker processes. Unit tests that need exact values at every point use their own analytic stand-ins instead (e.g.
tests/test_tauf_radiation.BrickMedium).
"""
import hashlib
import json
import logging
import os
from pathlib import Path

import numpy as np

import collision
import config
import plasma

TAU0 = 0.5  # [fm] Initial proper time of the analytic media


def slab(T, u=0.0, gradT=0.0, gradu=0.0, rmax=5.0, resolution=10, tau0=TAU0):
    """
    Cylinder of radius rmax [fm] along z, in 3+1D, with temperature T + gradT x [GeV] and flow (u + gradu x, gradu x, gradu x)
    inside, and nothing outside. Grid: x, y in +-1.5 rmax with `resolution` points each, proper time tau0 - 1.5 rmax. The
    edge is smeared over one cell, 3 rmax / (resolution - 1).
    """
    def inside(x, y):
        return np.sqrt(x ** 2 + y ** 2) < rmax

    def temp_func(t, x, y, etas):
        return np.where(inside(x, y), T + gradT * x, 0.0)

    def x_vel_func(t, x, y, etas):
        return np.where(inside(x, y), u + gradu * x, 0.0) if (u or gradu) else 0.0

    def yz_vel_func(t, x, y, etas):
        return np.where(inside(x, y), gradu * x, 0.0) if gradu else 0.0

    return plasma.functional_plasma_3_1D(temp_func=temp_func, x_vel_func=x_vel_func, y_vel_func=yz_vel_func,
                                         z_vel_func=yz_vel_func, name=None, resolution=resolution, xmax=1.5 * rmax,
                                         time=1.5 * rmax, tau0=tau0, constant=True)


def brick(T=0.5, rmax=5.0, resolution=10, u=0.0, tau0=TAU0):
    """Uniform slab: a cylinder of radius rmax [fm] at temperature T [GeV], at rest or with flow u in the +x direction."""
    return slab(T, u=u, rmax=rmax, resolution=resolution, tau0=tau0)


def bi_brick(T=0.4, rmax=5.0, resolution=10, tau0=TAU0):
    """Boost-invariant (2+1D) static cylinder of radius rmax [fm] at temperature T [GeV]."""
    def temp_func(t, x, y):
        return np.where(np.sqrt(x ** 2 + y ** 2) < rmax, T, 0.0)

    def no_flow(t, x, y):
        return 0.0

    return plasma.functional_plasma_2_1D(temp_func=temp_func, x_vel_func=no_flow, y_vel_func=no_flow, name=None,
                                         resolution=resolution, xmax=1.5 * rmax, time=1.5 * rmax, tau0=tau0, constant=True)


def brick_settings(event):
    """The arguments of brick or bi_brick from mode.BRICK, for EVENT "brick" or "BI-brick"."""
    s = config.mode.BRICK
    settings = dict(rmax=s.RMAX, resolution=s.RESOLUTION, tau0=s.TAU0)
    if s.T is not None:  # The two have different default temperatures
        settings["T"] = s.T
    if event == "brick":
        settings["u"] = s.U
    elif s.U:
        raise ValueError("mode.BRICK.U needs EVENT 'brick': the 'BI-brick' has no transverse flow.")
    return settings


def stored_event(path):
    """A saved osu-hydro evolution, with the event's observables.json from the same directory as metadata, if there is one."""
    try:
        with open(os.path.join(Path(path).parent, "observables.json"), "r") as f:
            soft_dict = json.load(f)
    except FileNotFoundError:
        logging.error("No metadata found for this event.")
        soft_dict = {}
    medium = plasma.plasma(hydro_file_path=path)
    medium.meta = soft_dict
    return medium


# Analytic media by their name in mode.EVENT
ANALYTIC = {
    "ws": lambda: collision.woods_saxon_plasma(b=5.5, T0=0.30, A=208, a=0.546, alpha=1, name=None, resolution=5, rmax=10,
                                               tmin=0.5, tmax=None, umax=1, return_grids=False),
    "gaussian": lambda: collision.gaussian_plasma(b=5, T0=0.39, A=208, alpha=0.2, name=None, resolution=5, rmax=10, tmin=0.5,
                                                  tmax=None, umax=0.75, return_grids=False),
    "brick": lambda: brick(**brick_settings("brick")),
    "BI-brick": lambda: bi_brick(**brick_settings("BI-brick")),
    "slab": lambda: slab(T=0.350, u=0.25, resolution=25),  # flow in +x
    "flowgradslab": lambda: slab(T=0.4, u=0.7, gradu=0.05),
    "tempgradslab": lambda: slab(T=0.4, u=0.7, gradT=0.05),
    "fullgradslab": lambda: slab(T=0.25, u=0.9, gradT=0.05, gradu=-0.05),
}


def make_medium(event, working_dir=None, seed=None):
    """
    The medium that mode.EVENT names: an analytic one (see ANALYTIC), "Duke" or "Duke_avg" (a new hydro event made in
    working_dir with the given seed, slow), or the path of a saved hydro evolution (see stored_event).

    Its meta holds medium_id (see medium_id), which links the HepMC files of the hard events to the soft event.
    """
    if event in ANALYTIC:
        logging.info(f"Creating the analytic medium {event}...")
        medium = ANALYTIC[event]()
    elif event in ("Duke", "Duke_avg"):
        logging.info(f"Generating a new {event} event...")
        # Note that we need write permissions in the working directory
        medium = collision.generate_event(working_dir=working_dir, IC_type=event, seed=seed)
    else:
        logging.info(f"Loading Plasma from {event}...")
        try:
            medium = stored_event(os.path.expanduser(event))
        except Exception as e:
            logging.error("Invalid event type or path.")
            raise ValueError(f"Invalid event type: {event}") from e
    medium.meta = dict(medium.meta or {})
    medium.meta["medium_id"] = medium_id(event, particles_file(event, working_dir))
    logging.info(f"Medium id: {medium.meta['medium_id']}")
    return medium


def particles_file(event, working_dir=None):
    """
    The afterburner's output (the soft particles) of the medium that mode.EVENT names: particles_out.dat next to its hydro
    file, or in working_dir for a new hydro event. None for analytic media, or if there is no such file.
    """
    if event in ANALYTIC:
        return None
    if event in ("Duke", "Duke_avg"):
        path = Path(working_dir or os.getcwd()) / "particles_out.dat"
    else:
        path = Path(os.path.expanduser(event)).parent / "particles_out.dat"
    return str(path) if path.is_file() else None


def medium_id(event, particles_path=None):
    """
    A name for the medium in the output files: the first 12 hex digits of the SHA-1 of its soft particles, so that every run
    with the same saved event gives the same name. Without soft particles: the name of an analytic medium, else the name of
    the directory of the hydro file.
    """
    if particles_path is not None:
        with open(particles_path, "rb") as f:
            return hashlib.sha1(f.read()).hexdigest()[:12]
    if event in ANALYTIC:
        return event
    return Path(os.path.expanduser(event)).parent.name or event


def new_stored_event_dir(root, event):
    """
    For mode.KEEP_EVENT: a new directory root/stored_events/<event>/event_<nn>, with the lowest free nn of 00 - 99, for a
    generated hydro event.
    """
    parent = Path(root) / "stored_events" / event
    parent.mkdir(parents=True, exist_ok=True)
    used = set()
    for subdir in parent.iterdir():
        if subdir.is_dir() and subdir.name.startswith("event_"):
            try:
                used.add(int(subdir.name[6:]))
            except ValueError:  # Skip directories that don't match the expected format
                pass
    free = [i for i in range(100) if i not in used]
    if not free:
        raise FileExistsError(f"{parent}: event_00 - event_99 are all taken.")
    number = free[0]
    logging.info(f"Event saving as event_{number:02d}.")
    path = parent / f"event_{number:02d}"
    path.mkdir(parents=True, exist_ok=False)
    return f"{path}/"
