import bisect
import logging
import numpy as np
from scipy.special import keip_zeros, kerp_zeros
from typing_extensions import NoDefault

import plasma
import hard_particles
import plasma_interaction
import plasma_interaction as pi
import config
from plasma_interaction import NoMedium, rad_energy_integrand
import utilities
import time
import math

"""
This module takes a single hard_particles.Particle object and evolves it throughout the plasma phase of a
plasma.Plasma object.

Returns a list of emmitted particle momenta, plus
True if the particle was evolved the full t_evolve window requested or false if it was not.
"""


def _record_released(particle, released, emission_momenta_total, emission_coords_total):
    """Record released gluons at the point of the path where they appear. The shells have already applied the recoils."""
    for e in released:
        emission_momenta_total.append(e["k"])
        emission_coords_total.append(e["x"])


def _record_vacuum_released(particle, released, emission_momenta_total, emission_coords_total):
    """
    Same for shells that hold vacuum radiation. Keeps the emissions in order of time. A g -> q qbar ends the parton when it happens, so whatever the parton emitted later is dropped: the
    quarks start with the momentum from before those emissions, and radiate themselves from there on.
    """
    for e in released:
        info = {key: e[key] for key in ("id", "first", "vacuum", "q2_max", "xi_max")}
        n = bisect.bisect_right(emission_coords_total, e["x"][0], key=lambda x: x[0])
        if e["id"] != 21 and e["first"]:
            particle.rad_n_after_split += len(emission_coords_total) - n
            for entries in (emission_momenta_total, emission_coords_total, particle.emission_info):
                del entries[n:]
        emission_momenta_total.insert(n, e["k"])
        emission_coords_total.insert(n, e["x"])
        particle.emission_info.insert(n, info)


def evolve_in_vacuum(particle: hard_particles.Particle, tau0, rng):
    """
    Vacuum radiation of one parton, without any medium: fill its shells and release all of them in order of formation
    time. This is the same fill and release as in evolve_particle, with N_1 = 0 and no elastic scattering.

    tau0 [fm]: emissions that form before this proper time belong to Pythia. Returns (momenta, coords) like
    evolve_particle, with the properties of the emitted partons in particle.emission_info.
    """
    momenta, coords = [], []
    particle.emission_info = []
    if particle.isq or particle.isg:
        shells = pi.ShellAccumulator(particle, rng=rng, vacuum=True, tau0=tau0)
        _record_vacuum_released(particle, shells.release_all(particle), momenta, coords)
        shells.finalize(particle, discarded=shells.split)
    return momenta, coords


def evolve_event_in_vacuum(event: hard_particles.EventRecord, tau0, rng):
    """
    pp reference for jet.tauf.VACUUM: shower every live parton of the event, and everything they emit, in vacuum.
    Call after event.spawn_child_particles(). Modifies the event in place.
    """
    i = 0
    while i < len(event.particles):
        particle = event.particles[i]
        if particle.status > 0:
            momenta, coords = evolve_in_vacuum(particle, tau0, rng)
            event.spawn_emissions(i, momenta, coords)
        i += 1


def evolve_event_in_medium(event: hard_particles.EventRecord, medium: plasma.plasma, rng, pT_min=0.0):
    """
    Evolve every live parton of the event, and everything they emit, in the medium. Same steps as the event loop of evolve_jet.py with
    jet.tauf.VACUUM, but in one process. Call after event.spawn_child_particles(). Modifies the event in place.

    pT_min [GeV]: partons that start with less do not see the medium and only shower in vacuum, like those at large rapidity. Saves
    most of the time if only hadrons far above pT_min matter, since nearly all partons are soft.
    """
    if not config.jet.tauf.VACUUM:
        raise NotImplementedError("evolve_event_in_medium needs jet.tauf.VACUUM.")
    generation = {}  # of partons radiated in the medium or in vacuum. Not in there: 0
    i = 0
    while i < len(event.particles):
        particle = event.particles[i]
        if particle.status > 0 and (particle.isg or particle.isq) and not particle.thermalized:
            if np.abs(particle.rap) > config.jet.RAP_MAX_EVOLVE or particle.pT < pT_min:
                momenta, coords = evolve_in_vacuum(particle, medium.tau0, rng)
            else:
                momenta, coords, _ = evolve_particle(particle, medium, rng=rng)
            info = particle.emission_info
            spawned = event.spawn_emissions(i, momenta, coords)
            for p, emission in zip(spawned, info):
                generation[p.tag] = generation.get(i, 0) + 1
                if generation[p.tag] > config.jet.RAD_GENS and not emission["vacuum"]:
                    thermalize(p, medium, rng)
        i += 1


def thermalize(particle, medium, rng):
    """
    Make a parton part of the fluid: it moves with its fluid cell until the medium ends there (T < T_HRG, or the end of the
    stored evolution), and gets a thermal momentum in the rest frame of the cell. The momentum it had is lost with it.

    Returns whether it was done. A parton outside the medium keeps its momentum.
    """
    while particle.tau < medium.tau0:  # As in evolve_particle
        particle.prop(dt=config.jet.TAU_PROD)

    x, end = particle.coords_cart, None
    while True:
        t, z = x[0], x[3]
        point = np.array([np.sqrt(max(t ** 2 - z ** 2, 0.0)), x[1], x[2], np.arctanh(z / t)])
        T = medium.temp(point).item()
        if point[0] >= medium.tauf or not T >= config.jet.T_HRG:  # Also ends where T is nan
            break
        u = np.array([float(v(point).item()) for v in (medium.x_vel, medium.y_vel, medium.z_vel)])
        end = (x, T, u)
        x = x + config.jet.DT * np.concatenate([[1.0], u])
    if end is None:
        return False

    x, T, u = end
    particle.t, particle.x, particle.y, particle.z = (float(v) for v in x)
    p = pi.boost_momentum(plasma.sample_thermal_momentum(T, particle.id, rng), -u)
    particle.px, particle.py, particle.pz = (float(v) for v in p)
    particle.thermalized = True
    particle._log_state()
    return True


def evolve_particle(particle : hard_particles.Particle, plasma_object : plasma.plasma,
                    rng=np.random.default_rng()):
    # Create list of emitted particles to be tracked later
    emission_momenta_total = []
    emission_coords_total = []
    particle.emission_info = []

    #########################
    # Perform the evolution #
    #########################

    try:
        # Read settings and object properties
        dt = config.jet.DT

        # Freestream until thermalization of medium using very small steps
        # Note that the condition here is placed on the particle's MILNE time, not lab frame time.
        while particle.tau < plasma_object.tau0:
            """
            It is extremely important that our step size is very small in the early time, elsewise you get very
            upsetting zig-zagging numerical artifacts in the trajectory due to 1/tau being very large. Particles will
            "overshoot" their target rapidity (by a lot), then eventually saturate to their proper final trajectory.
            
            It is reasonable to make this value of order the hard scattering time config.jet.TAU_PROD, so that is what
            we lock it to. This avoids user error in setting the production time even smaller than this value.
            """
            particle.prop(dt=config.jet.TAU_PROD)

        # Check if evolution to be done
        if particle.tau >= plasma_object.tauf:
            if config.jet.tauf.VACUUM:  # Born after the medium: it still showers in vacuum
                emission_momenta_total, emission_coords_total = evolve_in_vacuum(particle, plasma_object.tau0, rng)
                return emission_momenta_total, emission_coords_total, True
            logging.warning("Particle already evolved to or beyond event tau_f. No evolution to perform.")
            return emission_momenta_total, emission_coords_total, False

        # Quarks and gluons have medium interaction
        if particle.isq or particle.isg:

            steps_complete = 0
            total_energy = 0  # Counter for storing expected energy of emissions

            # Formation-time ordered radiation keeps a per-parton shell accumulator for the whole evolution
            shells = None
            if config.jet.RAD_MODEL == "tauf_aniso_nn":
                shells = pi.ShellAccumulator(particle, rng=rng, vacuum=config.jet.tauf.VACUUM, tau0=plasma_object.tau0)
            # With vacuum radiation in the shells, the parton may end in g -> q qbar
            record = _record_vacuum_released if shells is not None and shells.vacuum else _record_released

            while particle.tau < plasma_object.tauf:
                ############################
                # Spacetime Rapidity Check #
                ############################
                if np.abs(particle.etas) > config.jet.RAP_MAX_EVOLVE:
                    logging.debug("Particle went to large rapidity.")
                    break

                ################
                # Medium Check #
                ################
                # Compute medium info for memory
                point = particle.coords_milne
                p = particle.p3
                temp = plasma_object.temp(point).item()
                mu = plasma_interaction.mu_DeBye(T=temp)
                u = np.array([float(plasma_object.x_vel(point).item()), float(plasma_object.y_vel(point).item()),
                              float(plasma_object.z_vel(point).item())])
                uperp_mag = np.linalg.norm(utilities.perp_vec(a=u, b=p))
                upar_mag = np.linalg.norm(utilities.par_vec(a=u, b=p))

                if temp < config.jet.T_HRG:
                    logging.debug("Particle escaped plasma.")
                    break

                # Optional. Below a few mu, the fixed-order elastic models are not valid, and static centres neither. See config.yml.
                if config.jet.thermalization.ENABLED:
                    p_dot_u = (np.linalg.norm(p) - np.dot(p, u)) / np.sqrt(1.0 - np.dot(u, u))
                    if p_dot_u < config.jet.thermalization.PU_OVER_MU * mu:
                        logging.debug("Parton became soft in the fluid's rest frame. Thermalizing...")
                        thermalize(particle, plasma_object, rng)
                        if shells is not None:
                            shells.finalize(particle, discarded=True)  # Unreleased probability is lost with the parton
                        return emission_momenta_total, emission_coords_total, False

                #############
                # Radiative #
                #############

                # Compute simple GLV energy loss
                try:
                    rad_t0 = time.time()
                    if config.jet.RAD_MODEL == "aniso_NN":
                        # Sample emissions from this step's spectrum
                        emission_momenta = pi.aniso_nn(particle=particle, plasma_object=plasma_object, dt=dt)

                        # Find the total momentum of the emitted particles
                        n = len(emission_momenta)
                        if n == 0:
                            # No emission, so set radiation momentum to zero
                            total_k = np.array([0, 0, 0])
                        else:
                            # Sum emission momenta from this step
                            total_k = np.sum(emission_momenta, axis=0)

                            # Append momenta and coords to complete evolution list
                            for i in np.arange(len(emission_momenta)):
                                emission_momenta_total.append(emission_momenta[i])

                        # Create particle delta opposite to the total emitted gluon momentum in the lab coord. system
                        rad_delta = hard_particles.ParticleDelta(dpx=-total_k[0], dpy=-total_k[1], dpz=-total_k[2])


                    elif config.jet.RAD_MODEL == "tauf_aniso_nn":
                        # Accumulate this step's spectrum into the shells. Release happens after propagation.
                        shells.accumulate(particle=particle, medium=plasma_object, dt=dt)
                        emission_momenta = []
                        rad_delta = hard_particles.ParticleDelta(dpx=0, dpy=0, dpz=0)

                    elif config.jet.RAD_MODEL == "iso_analytic":
                        rad_delta = pi.rad_delta(particle, plasma_object, dt)
                    elif config.jet.RAD_MODEL == "None":
                        rad_delta = hard_particles.ParticleDelta(dpx=0, dpy=0, dpz=0)
                    else:
                        logging.error("Unknown RAD_MODEL, defaulting to iso_analytic")
                        rad_delta = pi.rad_delta(particle, plasma_object, dt)
                except pi.HadronGas:
                    logging.debug("Particle escaped plasma.")
                    break
                except NoMedium:
                    logging.debug("Particle escaped plasma grid.")
                    break
                except Exception as e:
                    logging.debug("Exception occurred at time {}".format(particle.t))
                    logging.exception(e)
                    rad_delta = hard_particles.ParticleDelta(dpx=0, dpy=0, dpz=0)
                    break

                rad_dt = time.time() - rad_t0
                # logging.info(f"Radiation computed in {rad_dt}s")

                ###############
                # Collisional #
                ###############
                coll_t0 = time.time()
                try:
                    if config.jet.COL_MODEL == "flow":
                        coll_delta = pi.collisional_delta(particle, plasma_object, dt, moments="exact")
                    elif config.jet.COL_MODEL == "flow_lla":
                        coll_delta = pi.collisional_delta(particle, plasma_object, dt, moments="lla")
                    elif config.jet.COL_MODEL == "flow_sampled":
                        coll_delta = pi.sampled_collisional_delta(particle, plasma_object, dt, rng=rng)
                    elif config.jet.COL_MODEL == "flow_sampled_exact":
                        coll_delta = pi.sampled_collisional_delta(particle, plasma_object, dt, rng=rng, exact=True)
                    elif config.jet.COL_MODEL == "None":
                        coll_delta = hard_particles.ParticleDelta(dpx=0, dpy=0, dpz=0)
                    else:
                        logging.warning("Invalid collisional model choice. No collisional interactions.")
                        coll_delta = hard_particles.ParticleDelta(dpx=0, dpy=0, dpz=0)

                except pi.HadronGas:
                    logging.debug("Particle escaped plasma.")
                    break
                except NoMedium:
                    logging.debug("Particle escaped plasma grid.")
                    break
                except Exception as e:
                    logging.debug("Exception occurred at time {}".format(particle.t))
                    logging.exception(e)
                    coll_delta = hard_particles.ParticleDelta(dpx=0, dpy=0, dpz=0)
                    break
                coll_dt = time.time() - coll_t0
                # logging.debug(f"Collisional interaction computed in {coll_dt}s")

                #######################
                # Propagate particle  #
                #######################

                # Step forward with original momentum
                particle.prop(dt=dt, mu=mu, uperp=uperp_mag, upar=upar_mag)
                steps_complete += 1  # Mark step as complete -- particle has moved forward

                # Add interaction momentum
                particle.apply_deltap(coll_delta)
                particle.apply_deltap(rad_delta)

                # Set emission coordinates for this step to the position AFTER propagation, right where momentum changes
                try:
                    for i in np.arange(len(emission_momenta)):
                        emission_coords_total.append(particle.coords_cart)
                except:
                    pass

                # Formation-time ordered release of every shell whose window closed during this step
                if shells is not None:
                    record(particle, shells.release_due(particle), emission_momenta_total, emission_coords_total)
                    if shells.split:
                        shells.finalize(particle, discarded=True)
                        return emission_momenta_total, emission_coords_total, True

            # Flush the shells at medium exit, then record diagnostics on the particle
            if shells is not None:
                if config.jet.tauf.EXIT_RELEASE:
                    record(particle, shells.release_all(particle), emission_momenta_total, emission_coords_total)
                shells.finalize(particle, discarded=shells.split)

            # Freestream any remaining evolution time
            if particle.tau < plasma_object.tauf:
                logging.debug("Freestreaming remaining time...")
                # while particle.tau < plasma_object.tauf:
                #     particle.prop(dt=dt)

            # Notify of remaining radiation potential
            try:
                # logging.debug(f"{(total_number)} unradiated gluons remaining")
                pass
            except:
                pass

            return emission_momenta_total, emission_coords_total, True

        # EW Bosons have no medium interaction, so they should freestream through the medium
        elif particle.isEWB:
            logging.debug("Electroweak boson. Freestreaming...")
            # while particle.tau < plasma_object.tauf:
            #     particle.prop(dt=dt)

            return emission_momenta_total, emission_coords_total, True

        else:
            return emission_momenta_total, emission_coords_total, False


    except hard_particles.StopEvolve as e:
        logging.debug(e)
        return emission_momenta_total, emission_coords_total, False

    except Exception as e:
        logging.exception(e)
        logging.error(e)
        return emission_momenta_total, emission_coords_total, False


