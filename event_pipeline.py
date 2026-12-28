"""
The steps of one hard event, from the hard scattering to the hadrons, as plain functions of (event record, medium, rng,
options) in one process. evolve_jet.py adds the medium, the worker pool and the output. The coupling fit and tests call
them directly. Nothing happens at import.

    record, weight = make_hard_event(medium, pythia_seed)
    vacuum = pp_reference(record, medium.tau0, rng)    # before evolve_in_medium: needs the record without live copies
    evolve_in_medium(record, medium, rng)
    hadrons, success = hadronize(record)

Random numbers come from the rng passed, except for the production point and the colors of radiated gluons
(EventRecord.spawn_radiation), which use the module's generator utilities.rng: make_hard_event can restart it.

Read config at every call, never in default arguments: the coupling fit changes config.constants.ALPHA_MAX between events.
"""
import logging

import numpy as np
import pythia8

import collision
import config
import parton_evolution
import pythia
import utilities


def make_hard_event(medium, pythia_seed, vary_point=True, restart_rng=None, phi_axis=None):
    """
    A hard scattering at proper time jet.TAU_PROD, with Pythia's shower up to the medium's tau0. Returns (record, weight).
    The record holds Pythia's partons, with the colors of proximity_color if the string hadronization needs them, and no live
    copies yet (see evolve_in_medium).

    vary_point: production point sampled from T^6 at the medium's tau0, else at x = y = 0.
    pythia_seed: 0 goes on with the random numbers of the last event.
    restart_rng: if given, utilities.rng is first set to its state, which makes the production point and the colors of
        later radiated gluons reproducible.
    phi_axis: azimuth [rad] of the axis of the hard scattering (mode.HARD_AXIS), None for a random one. See pythia.scattering.
    """
    if restart_rng is not None:
        utilities.rng.bit_generator.state = restart_rng.bit_generator.state
    if vary_point:
        x, y = collision.generate_jet_seed_point(medium)[:2]
    else:
        x, y = 0, 0
    logging.info(f"Embedding hard scattering at ({config.jet.TAU_PROD}, {x}, {y}, 0.0)")
    record, weight = pythia.scattering(t=config.jet.TAU_PROD, x=x, y=y, z=0.0, seed=pythia_seed, quiet=True,
                                       tau0=medium.tau0, phi_axis=phi_axis)
    if config.jet.hadronization.STRING and not config.jet.hadronization.COLOR_FLOW:
        logging.debug('Color flow disabled, using proximity-based color reconnection.')
        record.proximity_color()
    return record, weight


def pp_reference(record, tau0, rng):
    """
    The same hard event in vacuum, as a new record. With jet.tauf.VACUUM, the radiation shells make the late part of the
    vacuum shower, so the same partons go through the same shells without medium-induced radiation or elastic scattering,
    and errors of the shower model largely cancel in medium / vacuum ratios. Otherwise it is a copy of Pythia's partons.

    tau0 [fm]: the medium's initial proper time, where Pythia's shower ends.
    """
    vacuum = record.copy()
    if config.jet.tauf.VACUUM:
        vacuum.spawn_child_particles()
        parton_evolution.evolve_event_in_vacuum(vacuum, tau0, rng)
    return vacuum


def should_evolve(particle):
    """Whether a parton of the record is evolved."""
    if particle.status < 0:
        return False
    if config.jet.tauf.VACUUM:
        # Everything showers in vacuum at least (if its generation radiates), except partons thermalized in the medium
        return (particle.isg or particle.isq) and not particle.thermalized
    if np.abs(particle.rap) > config.jet.RAP_MAX_EVOLVE:
        return False
    return particle.isg or particle.isq or particle.isEWB


def evolve_parton(particle, medium, rng, pT_min=0.0):
    """
    Evolve one parton. Returns (particle, emission momenta, emission coordinates); the particle is modified in place, and
    with jet.tauf.VACUUM, particle.emission_info describes the emissions.

    pT_min [GeV]: with jet.tauf.VACUUM, partons below it only shower in vacuum, like those at large rapidity.
    """
    if config.jet.tauf.VACUUM and (np.abs(particle.rap) > config.jet.RAP_MAX_EVOLVE or particle.pT < pT_min):
        momenta, coords = parton_evolution.evolve_in_vacuum(particle, medium.tau0, rng)
    else:
        momenta, coords, _ = parton_evolution.evolve_particle(particle, medium, rng=rng)
    return particle, momenta, coords


def evolve_in_medium(record, medium, rng, pT_min=0.0, evolve_round=None):
    """
    Spawn live copies of the partons of the hard event, and evolve them and everything they emit in the medium. Modifies
    the record in place. Call once, on a record from make_hard_event.

    Goes in rounds: round n + 1 evolves what was emitted in round n. Only partons of generation < jet.RAD_GENS radiate
    (Particle.generation, parton_evolution.radiates); later ones are evolved without radiation, with elastic scattering
    if COL_MODEL has it.

    rng: for the evolution, and for the thermalization.
    pT_min [GeV]: see evolve_parton. Saves most of the time if only hadrons far above pT_min matter, since nearly all
        partons are soft. Needs jet.tauf.VACUUM.
    evolve_round: a function that takes the partons of a round and returns the results of evolve_parton for each of them,
        in any order, for example from a pool of processes. The particles it returns replace those in the record, at the
        index given by their tag. Default: one after the other in this process, with rng and pT_min.
    """
    if pT_min and not config.jet.tauf.VACUUM:
        raise NotImplementedError("pT_min needs jet.tauf.VACUUM.")
    if pT_min and evolve_round is not None:
        raise ValueError("pT_min only applies to the default evolve_round.")
    if evolve_round is None:
        def evolve_round(partons):  # lazy: each parton's emissions are added before the next parton is evolved
            return (evolve_parton(p, medium, rng, pT_min) for p in partons)
    if config.jet.RAD_MODEL == "None":
        logging.warning("No radiation model enabled!")
    if config.jet.COL_MODEL == "None":
        logging.warning("No collisional model enabled!")

    record.spawn_child_particles()
    round_no, passed = 0, 0
    while True:
        logging.info(f'Evolving particles, round {round_no}...')
        n_round = len(record.particles) - passed
        partons = [p for p in record.particles[passed:] if should_evolve(p)]
        for particle, momenta, coords in evolve_round(partons):
            _add_emissions(record, particle, momenta, coords)
        passed += n_round
        logging.info(f'Evolution round {round_no} complete.')
        if passed == len(record.particles):
            logging.info('Particle evolution complete.')
            return
        round_no += 1


def _add_emissions(record, particle, momenta, coords):
    """Put an evolved parton back into the record and add its emissions, which the next round evolves."""
    live_tag = particle.tag
    record.particles[live_tag] = particle
    if config.jet.tauf.VACUUM:
        record.spawn_emissions(live_tag, momenta, coords)
        return
    og_tag = int(particle.mother1)  # The particle's vacuum parent
    for k, x in zip(momenta, coords):
        record.spawn_radiation(og_tag, live_tag, k, x)


def thermal_direction(record, direction, rng=None):
    """
    A copy of an evolved record with other directions of the partons that thermalized in the medium: a control for the flow
    they pick up there (parton_evolution.thermalize). Everything else is the same, also the pT of these partons, since they
    do not evolve any further. See claude_docs/thermal_direction.md.

    direction:
        "uniform"   a uniform azimuth, drawn from rng. The rapidity stays that of the flow.
        "keep"      the direction before the parton thermalized, azimuth and polar angle: none of the flow, but in the pT.
    """
    if direction not in ("uniform", "keep"):
        raise ValueError(f"Unknown direction '{direction}' of thermalized partons. Use 'uniform' or 'keep'.")
    changed = record.copy()
    for particle in changed.particles:
        if not particle.thermalized:
            continue
        if direction == "uniform":
            phi, pT = rng.uniform(0.0, 2.0 * np.pi), particle.pT
            particle.px, particle.py = float(pT * np.cos(phi)), float(pT * np.sin(phi))
        else:
            before = np.array(particle.p_unthermalized)
            particle.px, particle.py, particle.pz = (float(p) for p in before * particle.pT / np.hypot(before[0], before[1]))
    return changed


def hadronize(record, keep_partons=False):
    """
    String hadronization of the record, if jet.hadronization.STRING, with up to 1000 attempts. Returns (Pythia event,
    success). Without STRING, the event holds the partons if keep_partons, else it is None.
    """
    if config.jet.hadronization.STRING:
        return pythia.ape_to_pythia(record)
    if keep_partons:
        return pythia.ape_to_pythia(record, hadronize=False), True
    return None, True


def hadronize_n(record, n, keep_partons=False, max_attempts=1000, seed=0):
    """
    Up to n string hadronizations of the record, if jet.hadronization.STRING, within max_attempts attempts in all: returns
    the successful ones as a list of Pythia events (copies), empty if none succeeded. With n = 1, the same as hadronize.
    Without STRING, the list holds the partons once if keep_partons, else it is empty.

    seed: of the first attempt; 0 goes on with the random numbers of the last hadronization.
    """
    if not config.jet.hadronization.STRING:
        return [pythia.ape_to_pythia(record, hadronize=False)] if keep_partons else []
    events = []
    for _, (success, event) in zip(range(max_attempts), pythia.hadronizations(record, seed=seed)):
        if success:
            events.append(pythia8.Event(event))
            if len(events) == n:
                break
    if len(events) < n:
        logging.warning(f"{len(events)} of {n} hadronizations succeeded in {max_attempts} attempts.")
    return events


def hadronize_repeated(record, n, seed=0, give_up_after=3):
    """
    Hadronize the same partons n times, whatever jet.hadronization.STRING says: yields every successful hadronization.
    Much faster than n calls of hadronize, since the event record is built only once. Some records never succeed, because
    of their colors: stops if none of the first give_up_after attempts succeeded.

    The yielded event is overwritten by the next one: copy it to keep it, pythia8.Event(event).
    seed: of the first attempt; 0 goes on with the random numbers of the last hadronization.
    """
    n_ok = 0
    for i, (success, event) in zip(range(n), pythia.hadronizations(record, seed=seed)):
        if success:
            n_ok += 1
            yield event
        elif n_ok == 0 and i + 1 >= give_up_after:
            return


def fragment(record):
    """Fragmentation of every particle with the fragmentation functions: sets particle.fragz and particle.fragz0."""
    import fragmentation  # Loads LHAPDF: only when needed
    fragger = fragmentation.Fragger(seed=config.mode.SEED)
    for particle in record.particles:
        particle.fragz = fragger.frag(particle)
        particle.fragz0 = fragger.frag(particle, i=True)
