"""
The HepMC3 output of evolve_jet.py, in results/<run name>/hepmc/ (see run_setup.py):

    s/<medium_id>.dat      the soft event of the medium: one GenEvent per oversample of the afterburner (UrQMD) output
    m/<label>.dat          a hard event after the medium: one GenEvent per hadronization (jet.hadronization.REPEAT)
    v/vac_<label>.dat      its pp reference: one GenEvent per hadronization

and hepmc_<control>/ next to it, with its own m/, for each of jet.thermalization.CONTROLS (claude_docs/thermal_direction.md),
with .dat.gz instead of .dat if mode.HEPMC_GZIP. Each particle is stored once: the soft particles of a medium are shared by
all of its hard events. combine_events.py puts a soft and a hard event together into one collision for Rivet, at analysis time.

Every file can also be read alone, by Rivet or pyhepmc:
- s/ and m/ events have the colliding nuclei as beams (status 4), with A sqrt(s_NN) / 2 each, and a GenHeavyIon with the
  medium's impact parameter, Ncoll, Npart and eccentricities. v/ events keep Pythia's proton beams.
- In s/ events the beams meet in one vertex, out of which comes a pseudo-particle FIREBALL_ID with status FIREBALL_STATUS
  that decays into the soft hadrons (status 1). combine_events.py hangs it on a beam of the hard event. A vertex without
  incoming particles can't be written in HepMC3, and a pseudo-particle without one would count among the beams for Rivet.

Attributes (HepMC3 event attributes, read with event.attributes[name].astype(type)):
- every event: medium_id, and the scalar properties of the medium (medium.meta, from its observables.json) as medium_<key>.
  medium_v_n and medium_psi_n are those of collision.py: from the charged particles of all oversamples pooled, with
  medium_psi_n the event-plane angle Psi_n, in (-pi/n, pi/n]. (In the observables.json of media made before 2026-12, psi_n
  is n Psi_n, the angle of Q_n.)
- hard events: hard_label (a string: too large for an integer attribute), hadronization (index), n_hadronizations,
  pthat, hard_weight (Pythia's weight of the hard event), x0, y0 [fm] (production point). The weight "pythia" of each hadronization is hard_weight / n_hadronizations, so
  that every hard event counts once, however many hadronizations succeeded. A GenCrossSection holds Pythia's estimate. m/ events also have
  jet_flow (jet.FLOW): the flow that the partons saw. The soft event always has the flow of the medium.
- soft events: sample (from 1), n_samples, and sample_<key> of sample_properties.

Positions are in mm, the unit of HepMC3 (which has no fm): the production point of a hard event, in fm in the medium, is
scaled by MM_PER_FM. UrQMD gives no positions: the soft vertices are at the origin. GenHeavyIon's impact parameter is in fm,
as HepMC3 defines it.
"""
import functools
import logging
import math
import os
import socket
import time
from pathlib import Path

import numpy as np
import pyhepmc

import collision
import config
import pythia

FIREBALL_ID = 90  # Pythia's code for a system of particles
FIREBALL_STATUS = 11  # HepMC3: generator-specific, neither final nor a beam
MM_PER_FM = 1e-12
AMU = 0.931494  # [GeV] Mass of a nucleus of mass number A taken as A AMU
NUCLEI = {"p": (1, 1), "d": (1, 2), "O": (8, 16), "Cu": (29, 63), "Zr": (40, 96), "Ru": (44, 96), "Xe": (54, 129),
          "Au": (79, 197), "Pb": (82, 208), "U": (92, 238)}  # trento's projectile names (without variant number): (Z, A)
FLOW_HARMONICS = range(1, 8)


@functools.lru_cache(maxsize=None)
def _warn_once(message):
    logging.warning(message)


def extension():
    return ".dat.gz" if config.mode.HEPMC_GZIP else ".dat"


def nucleus(name):
    """(PDG id, A) of trento's projectile `name`, e.g. "Pb" or "Au2"."""
    z, a = NUCLEI[name.rstrip("0123456789")]
    if a == 1:
        return 2212, 1
    return 1000000000 + 10000 * z + 10 * a, a


def collision_system(meta):
    """(proj1, proj2, sqrt(s_NN) [GeV]) of the medium: from its metadata, else from the configuration."""
    if "proj1" in meta:
        return meta["proj1"], meta["proj2"], float(meta.get("root_s_nn", config.constants.ROOT_S))
    _warn_once("The medium's metadata names no projectiles: taking those of soft_transport.trento for the beams.")
    return config.soft_transport.trento.PROJ1, config.soft_transport.trento.PROJ2, config.constants.ROOT_S


def beam_particles(projectiles, root_s):
    """Beams of trento's projectiles (proj1, proj2) as GenParticles, along +z and -z, with A sqrt(s_NN) / 2 each."""
    beams = []
    for proj, sign in zip(projectiles, (1, -1)):
        pid, a = nucleus(proj)
        e, m = a * root_s / 2, (0.938272 if a == 1 else a * AMU)
        beam = pyhepmc.GenParticle(pyhepmc.FourVector(0.0, 0.0, sign * math.sqrt(e ** 2 - m ** 2), e), pid, 4)
        beam.generated_mass = m
        beams.append(beam)
    return beams


def nuclear_beams(meta):
    """The beams of the medium's collision."""
    proj1, proj2, root_s = collision_system(meta)
    if root_s != config.constants.ROOT_S:
        _warn_once(f"The medium is at sqrt(s_NN) = {root_s} GeV, the hard scattering at {config.constants.ROOT_S} GeV.")
    return beam_particles((proj1, proj2), root_s)


def set_beams(event, beams):
    """
    Give the beams (status 4) of a hard event, Pythia's protons, the identity and momenta of `beams`. A record without beams
    gets them, in a vertex out of which come the particles that had no mother.
    """
    old = [p for p in event.particles if p.status == 4]
    if len(old) == 2:
        for beam in old:
            new = beams[0 if beam.momentum.pz > 0 else 1]
            beam.pid, beam.momentum, beam.generated_mass = new.pid, new.momentum, new.generated_mass
        return
    if old:
        raise ValueError(f"Expected two beams, found {len(old)}.")
    roots = [p for p in event.particles if p.production_vertex is None or p.production_vertex.id == 0]
    vertex = pyhepmc.GenVertex()
    for beam in beams:
        vertex.add_particle_in(beam)
    for p in roots:
        vertex.add_particle_out(p)
    event.add_vertex(vertex)


def heavy_ion(meta):
    """GenHeavyIon from the medium's metadata (trento's), or None without an impact parameter. The centrality is unknown (-1)."""
    if "b" not in meta:
        return None
    hi = pyhepmc.GenHeavyIon()
    hi.impact_parameter = float(meta["b"])  # [fm]
    if "ncoll" in meta:
        hi.Ncoll = int(round(meta["ncoll"]))
    if "npart" in meta:  # trento gives the total only: split evenly
        npart = int(round(meta["npart"]))
        hi.Npart_proj, hi.Npart_targ = (npart + 1) // 2, npart // 2
    hi.eccentricities = {n: float(meta[f"e{n}"]) for n in range(2, 6) if f"e{n}" in meta}
    hi.participant_plane_angles = {n: float(meta[f"psi_e{n}"]) for n in range(2, 6) if f"psi_e{n}" in meta}
    hi.event_plane_angle = 0.0  # trento puts the impact parameter along x; Duke_avg aligns the participant planes with x
    return hi


def _attribute(value):
    """value as a HepMC3 attribute, or None if it isn't a scalar. Large integers become strings."""
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (int, np.integer)):  # HepMC3's integer attributes have 32 bits
        return int(value) if -2 ** 31 <= value < 2 ** 31 else str(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    if isinstance(value, str):
        return value
    return None


def medium_attributes(meta):
    """The attributes of every event: medium_id, and medium_<key> for the scalar entries of the medium's metadata."""
    attributes = {"medium_id": str(meta["medium_id"])}
    for key, value in meta.items():
        value = _attribute(value)
        if key != "medium_id" and value is not None:
            attributes[f"medium_{key}"] = value
    return attributes


def _set_attributes(event, attributes):
    for key, value in attributes.items():
        event.attributes[key] = value


def run_info(weight_name):
    info = pyhepmc.GenRunInfo()
    info.weight_names = [weight_name]
    return info


##############
# Soft event #
##############
def urqmd_momenta(parts):
    """(px, py, pz, E, m) of the particles of collision.read_urqmd_output."""
    m = np.sqrt(np.maximum(parts["mT"] ** 2 - parts["pT"] ** 2, 0.0))
    return (parts["pT"] * np.cos(parts["phi"]), parts["pT"] * np.sin(parts["phi"]), parts["mT"] * np.sinh(parts["y"]),
            parts["mT"] * np.cosh(parts["y"]), m)


def sample_properties(parts):
    """
    Properties of one oversample, with the cuts of collision.py: the number of particles, dNch/deta at |eta| < 0.5, and the
    flow vectors Q_n = sum exp(i n phi) of the charged particles at |eta| < 0.8, 0.2 < pT < 5 GeV (flow_N of them), with
    v_n = |Q_n| / flow_N.
    """
    charged = parts["charge"] != 0
    props = {"n_particles": int(parts.size),
             "dNch_deta": int(np.count_nonzero(charged & (np.abs(parts["eta"]) < 0.5)))}
    phi = parts["phi"][charged & (np.abs(parts["eta"]) < 0.8) & (parts["pT"] > 0.2) & (parts["pT"] < 5.0)]
    props["flow_N"] = int(phi.size)
    for n in FLOW_HARMONICS:
        q = np.exp(1j * n * phi).sum()
        props[f"Q{n}_re"], props[f"Q{n}_im"] = float(q.real), float(q.imag)
        props[f"v{n}"] = float(abs(q) / phi.size) if phi.size else 0.0
    return props


def fireball(px, py, pz, e, m, pid):
    """The pseudo-particle FIREBALL_ID and the vertex where it decays into the given soft hadrons (status 1)."""
    total = np.array([px.sum(), py.sum(), pz.sum(), e.sum()])
    ball = pyhepmc.GenParticle(pyhepmc.FourVector(*total), FIREBALL_ID, FIREBALL_STATUS)
    ball.generated_mass = math.sqrt(max(total[3] ** 2 - total[0] ** 2 - total[1] ** 2 - total[2] ** 2, 0.0))
    vertex = pyhepmc.GenVertex()
    vertex.add_particle_in(ball)
    for i in range(len(pid)):
        hadron = pyhepmc.GenParticle(pyhepmc.FourVector(px[i], py[i], pz[i], e[i]), int(pid[i]), 1)
        hadron.generated_mass = m[i]
        vertex.add_particle_out(hadron)
    return ball, vertex


def soft_events(parts, meta):
    """
    The soft event of the medium: one GenEvent per oversample of the afterburner output (collision.read_urqmd_output), each
    with weight 1.
    """
    info = run_info("Default")
    hi = heavy_ion(meta)
    medium = medium_attributes(meta)
    n_samples = int(parts["sample"].max())
    events = []
    for sample in range(1, n_samples + 1):
        sample_parts = parts[parts["sample"] == sample]
        event = pyhepmc.GenEvent()
        event.event_number = sample
        event.run_info = info
        event.weights = [1.0]
        collision_vertex = pyhepmc.GenVertex()
        for beam in nuclear_beams(meta):
            collision_vertex.add_particle_in(beam)
        ball, decay = fireball(*urqmd_momenta(sample_parts), sample_parts["ID"])
        collision_vertex.add_particle_out(ball)
        event.add_vertex(collision_vertex)
        event.add_vertex(decay)
        if hi is not None:
            event.heavy_ion = hi
        _set_attributes(event, medium)
        _set_attributes(event, {"sample": sample, "n_samples": n_samples})
        _set_attributes(event, {f"sample_{k}": v for k, v in sample_properties(sample_parts).items()})
        events.append(event)
    return events


SOFT_LOCK_STALE = 2 * 3600  # seconds: a lock of the soft file this old, with no file, is of a task that died


def write_soft_file(directory, particles_path, meta, stale_after=SOFT_LOCK_STALE):
    """
    Write the soft event of the medium, from its afterburner output, to directory/<medium_id>, unless it is there already:
    the name depends only on the soft particles (media.medium_id). Returns the path, also when another task writes it.

    Of the tasks of a run that start together on one medium, one claims the write with a lock file, directory/.<medium_id>.lock
    created exclusively, and the others skip it: the afterburner output can be ~1 GB. A lock older than stale_after with no
    file is taken over. The lock only saves work: two tasks writing at once (a stale lock taken over by both) write the same
    content through their own temporary files, and the file is whole either way.
    """
    path = os.path.join(directory, f"{meta['medium_id']}{extension()}")
    if os.path.exists(path):
        logging.info(f"Soft event {path} exists already.")
        return path
    lock = os.path.join(directory, f".{meta['medium_id']}.lock")
    if not _claim(lock, stale_after):
        logging.info(f"Soft event {path} is written by another task (lock {lock}). If no task is, and the file never "
                     f"appears, remove the lock and run a task again.")
        return path
    try:
        if os.path.exists(path):  # written by the task that held the lock before
            logging.info(f"Soft event {path} exists already.")
            return path
        events = soft_events(collision.read_urqmd_output(particles_path), meta)
        write_events(path, events)
        logging.info(f"Wrote the soft event, {len(events)} oversamples, to {path}.")
    finally:
        try:
            os.unlink(lock)
        except FileNotFoundError:
            pass
    return path


def _claim(lock, stale_after):
    """Create the file lock, if it does not exist or is older than stale_after seconds. Returns whether this process holds it."""
    for _ in range(3):
        try:
            handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                age = time.time() - os.path.getmtime(lock)
            except FileNotFoundError:
                continue  # released meanwhile
            if age < stale_after:
                return False
            logging.warning(f"Taking over the lock {lock}, {age / 3600:.1f} h old: its task seems to have died.")
            try:
                os.unlink(lock)
            except FileNotFoundError:
                pass
            continue
        with os.fdopen(handle, "w") as f:
            f.write(f"{socket.gethostname()} {os.getpid()}\n")
        return True
    return False


###############
# Hard events #
###############
def hard_events(pythia_events, record, weight, meta, label, nuclear=True):
    """
    GenEvents of the hadronizations of one hard event (Pythia events), with the production point of the hard scattering as
    event position. weight: Pythia's weight of the hard event. nuclear: the beams are the nuclei of the collision, with GenHeavyIon (medium), else Pythia's protons (pp
    reference; protons are added if the record has no beams). meta: the medium's metadata.
    """
    info = run_info("pythia")
    tau_0, etas_0 = record.event_tau0, record.event_etas0
    n = len(pythia_events)
    hard = {"hard_label": str(label), "n_hadronizations": n, "pthat": float(record.meta.get("pTHat", -1.0)),
            "hard_weight": float(weight), "x0": float(record.event_x0), "y0": float(record.event_y0)}
    if nuclear:
        hard["jet_flow"] = config.jet.FLOW
    hi = heavy_ion(meta) if nuclear else None
    events = []
    for i, pythia_event in enumerate(pythia_events):
        event = pythia.pythia_to_hepmc(pythia_event, event_no=i, vt=MM_PER_FM * tau_0 * np.cosh(etas_0),
                                       vx=MM_PER_FM * record.event_x0, vy=MM_PER_FM * record.event_y0,
                                       vz=MM_PER_FM * tau_0 * np.sinh(etas_0), weight=weight / n, run_info=info)
        if nuclear:
            set_beams(event, nuclear_beams(meta))
            if hi is not None:
                event.heavy_ion = hi
        elif not any(p.status == 4 for p in event.particles):
            set_beams(event, beam_particles(("p", "p"), config.constants.ROOT_S))
        if "sigmaGen" in record.meta:
            xs = pyhepmc.GenCrossSection()
            xs.set_cross_section(record.meta["sigmaGen"] * 1e9, record.meta["sigmaErr"] * 1e9)  # mb -> pb
            event.cross_section = xs
        _set_attributes(event, medium_attributes(meta))
        _set_attributes(event, hard)
        event.attributes["hadronization"] = i
        events.append(event)
    return events


def write_events(path, events):
    """
    Write events to path, through a temporary file in the same directory: an existing file is never left half written. The
    temporary name holds the host and process, which tasks on other nodes writing the same file do not share.
    """
    path = Path(path)
    suffix = "".join(path.suffixes)  # pyhepmc compresses by suffix
    stem = path.name[:-len(suffix)] if suffix else path.name
    tmp = path.with_name(f".{stem}.{socket.gethostname()}.{os.getpid()}.tmp{suffix}")
    with pyhepmc.open(tmp, "w") as f:
        for event in events:
            f.write(event)
    os.replace(tmp, path)
