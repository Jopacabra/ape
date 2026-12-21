import numpy as np

import config
import hard_particles
import plasma
import utilities
import bisect
import logging

from plasma import rho, gradrho
from utilities import zeta, perp_vec, rng
import formation
import vacuum_shower
from radiation import kinematic_domain, spectrum

class HadronGas(Exception):
    """
    Raise to end evolution while computing an interaction if there is no event data for the coordinates of the particle
    """


class NoMedium(Exception):
    """
    Raise to end evolution while computing an interaction if there is no event data for the coordinates of the particle
    """


# Function to return DeBye mass at a particular point
# Ref - https://inspirehep.net/literature/1725162
def mu_DeBye(T, g=None):
    Nf = 2  # Number of light quark flavors
    if g is None:
        g = config.constants.G
    debye_mass = g * T * np.sqrt(1 + Nf /6)
    return debye_mass


# Function to return total cross section at a particular point for parton and *gluon* in medium
# Total GW cross section, as per Sievert, Yoon, et. al.
# https://inspirehep.net/literature/1725162
def sigma(temp, hard_pid=21, soft_pid=21):
    """
    We select the appropriate cross-section for a known parton and
    known medium parton specified when called
    """
    coupling = config.constants.G

    mu2 = mu_DeBye(T=temp) ** 2
    sigma_gg_gg = (9/(32 * np.pi)) * coupling ** 4 / mu2
    sigma_qg_qg = (1/(8 * np.pi)) * coupling ** 4 / mu2
    sigma_qq_qq = (1/(18 * np.pi)) * coupling ** 4 / mu2

    if hard_pid == 21 and soft_pid == 21:
        # gg -> gg cross-section
        cross_section = sigma_gg_gg
    elif np.abs(hard_pid) < 7  and soft_pid == 21:
        # qg -> qg cross-section
        cross_section = sigma_qg_qg
    elif hard_pid == 21 and np.abs(soft_pid) < 7:
        # qg -> qg cross-section
        cross_section = sigma_qg_qg
    elif np.abs(hard_pid) < 7 and np.abs(soft_pid) < 7:
        # qq -> qq cross-section
        cross_section = sigma_qq_qq
    elif hard_pid in [22, 23, 24]:
        logging.debug('EW Boson... Using zero for scattering cross section')
        cross_section = 0
    else:
        logging.debug('Unknown particles... Using zero for scattering cross section')
        logging.debug("hard_pid:{}, soft_pid:{}".format(hard_pid, soft_pid))
        logging.debug("hard_pid == 21: {}".format(hard_pid == 21))
        logging.debug("np.abs(soft_pid) < 7: {}".format(np.abs(soft_pid) < 7))
        cross_section = 0

    return cross_section


# Function to return inverse QGP drift mean free path in units of GeV
# Total GW cross section, as per Sievert, Yoon, et. al.
def inv_lambda(T, hard_pid=21, soft_pid=None):
    """
    By default:
    We apply a reciprocal summation between the cross-section times density for medium gluons and for medium quarks
    to get the mean free path as in https://inspirehep.net/literature/1725162
    """

    if soft_pid is None:
        # Assumes two light quark flavors in the medium, including their antiparticles
        return (sigma(temp=T, hard_pid=hard_pid, soft_pid=21) * rho(temp=T, soft_pid=21)
                + sigma(temp=T, hard_pid=hard_pid, soft_pid=1) * rho(temp=T, soft_pid=1)
                + sigma(temp=T, hard_pid=hard_pid, soft_pid=-1) * rho(temp=T, soft_pid=-1)
                + sigma(temp=T, hard_pid=hard_pid, soft_pid=2) * rho(temp=T, soft_pid=2)
                + sigma(temp=T, hard_pid=hard_pid, soft_pid=-2) * rho(temp=T, soft_pid=-2))
    else:
        # Gives just the density of the pid you asked for.
        return sigma(temp=T, hard_pid=hard_pid, soft_pid=soft_pid) * rho(temp=T, soft_pid=soft_pid)

# Function to return inverse QGP drift mean free path in units of GeV
# Total GW cross section, as per Sievert, Yoon, et. al.
def inv_lambda_rhograd(T, gradtemp, hard_pid=21, soft_pid=None):
    """
    By default:
    We apply a reciprocal summation between the cross-section times density for medium gluons and for medium quarks
    to get the mean free path as in https://inspirehep.net/literature/1725162
    """

    if soft_pid is None:
        # Assumes two light quark flavors in the medium, including their antiparticles
        return (sigma(temp=T, hard_pid=hard_pid, soft_pid=21) * gradrho(temp=T, gradtemp=gradtemp, soft_pid=21)
                + sigma(temp=T, hard_pid=hard_pid, soft_pid=1) * gradrho(temp=T, gradtemp=gradtemp, soft_pid=1)
                + sigma(temp=T, hard_pid=hard_pid, soft_pid=-1) * gradrho(temp=T, gradtemp=gradtemp, soft_pid=-1)
                + sigma(temp=T, hard_pid=hard_pid, soft_pid=2) * gradrho(temp=T, gradtemp=gradtemp, soft_pid=2)
                + sigma(temp=T, hard_pid=hard_pid, soft_pid=-2) * gradrho(temp=T, gradtemp=gradtemp, soft_pid=-2))
    else:
        # Gives just the density of the pid you asked for.
        return sigma(temp=T, hard_pid=hard_pid, soft_pid=soft_pid) * rho(temp=T, soft_pid=soft_pid)

# Define integrand for mean q_drift (k=0 moment)
def drift_integrand(T, u_perp, u_par, E, hard_pid=21):
    FmGeV = 1/0.19732687

    # Compute inverse mfp and debye mass
    inv_lambda_val = inv_lambda(T, hard_pid=hard_pid, soft_pid=None)
    mu = mu_DeBye(T)

    # Compute Jacobian and gamma factor
    r"""
    The density we use here (in the MFP) is the fluid rest frame density. It is related to the lab frame density by
    $\rho_{lab frame} = \gamma \rho_{fluid rest frame}$. The $dz$ label used in the derivation by SSV is a labeling of
    scattering centers that does not correspond to the lab frame time $dt$ -- there is a Jacobian: $dz = (1 - u_z) dt$. 
    """
    u = np.sqrt(u_par**2 + u_perp**2)
    gamma = 1 / (np.sqrt(1 - u**2))
    flux = gamma # * (1 - u_par), but we drop it explicitly to avoid computing the ratio

    # Converts factor of fermi from integral to factor of GeV^{-1}
    r"""
    Notice that this is not the same as the mean $p_\perp$ that is expressly provided by SSV. This is instead now the 
    single particle average broadening rate per unit lab frame time.
    """
    return ((FmGeV) * (1 / E) * config.jet.K_F_DRIFT
            * ((1/2) * flux * np.maximum(np.log(E/mu), 0.0)  # Leading log: nothing left of it below mu
               * (u_perp)  # 1 / (1 - uz) cancelled by Jacobian
               * (mu**2)
               * inv_lambda_val))  # Units of (GeV / fm)


# Define integrand for mean collisional energy transfer
def cet_integrand(T, u_perp, u_par, E, hard_pid=21):
    FmGeV = 1/0.19732687

    # Compute inverse mfp and debye mass
    inv_lambda_val = inv_lambda(T, hard_pid=hard_pid, soft_pid=None)
    mu = mu_DeBye(T)

    # Compute Jacobian and gamma factor
    r"""
    The density we use here (in the MFP) is the fluid rest frame density. It is related to the lab frame density by
    $\rho_{lab frame} = \gamma \rho_{fluid rest frame}$. The $dz$ label used in the derivation by SSV is a labeling of
    scattering centers that does not correspond to the lab frame time $dt$ -- there is a Jacobian: $dz = (1 - u_z) dt$. 
    """
    u = np.sqrt(u_par**2 + u_perp**2)
    gamma = 1 / (np.sqrt(1 - u**2))
    flux = gamma # * (1 - u_par), but we drop it explicitly to avoid computing the ratio

    # Converts factor of fermi from integral to factor of GeV^{-1}
    return ((FmGeV) * (1 / E) * config.jet.K_F_DRIFT
            * (1/2) * flux * np.maximum(np.log(E/mu), 0.0)
               * (((u ** 2) - u_par) / (1 - u_par))
               * (mu**2)
               * inv_lambda_val)  # Units of (GeV / fm)


# Integrand for energy loss
def rad_energy_integrand(T, L, E, u_par=0.0, hard_pid=21, model='GLV'):
    """
    Compute the energy radiated in gluon spectrum per unit length of this step.

    Params:
        T : Temperature of plasma seen in this step
        L : The total pathlength traveled in plasma of this particle. Note that this should be total pathlength minus pathlength in fs.
        u_par : The parallel flow velocity of the medium
        hard_pid : The pdg hard parton id of the particle
        model : The energy loss model to use. Options are 'GLV' and 'BBMG'
    """
    FmGeV = 1/0.19732687

    # Average medium parameters
    mu = mu_DeBye(T)
    inv_lambda_val = inv_lambda(T, hard_pid=hard_pid, soft_pid=None)

    # Select radiation energy model and return appropriate energy per unit pathlength
    if model == 'BBMG':
        # Note that we apply FERMI GeV twice... Once for the t factor, once for the (int dt).
        return (config.jet.K_BBMG * ((FmGeV) ** 2) * L * (T ** 3)
                * zeta(q=-1) * (1 / np.sqrt(1 - (u_par ** 2)))
                * (1))
    elif model == 'GLV':
        # https://inspirehep.net/literature/539404
        # Note that we apply FERMItoGeV twice... Once for the t factor, once for the (int dt).
        # Set C_R, "quadratic Casimir of the representation R of SU(3) for the parton"
        if hard_pid == 21:
            # For a gluon it's the adjoint representation C_A = N_c = 3
            CR = 3
        elif np.abs(hard_pid) < 7:
            # For a quark it's the fundamental representation C_F = 4/3 in QCD
            CR = 4/3
        else:
            # Ill-defined for other partons
            logging.error("Ill-defined Casimir factor for radiative energy transfer!")
            CR = 0

        # Set alpha_s
        alphas = (config.constants.G**2) / (4*np.pi)

        # Calculate and return energy radiated per unit length of this step.
        return (CR * alphas / 2) * (((FmGeV) ** 2)
                                         * L
                                         * (mu**2)
                                         * inv_lambda_val
                                         * np.maximum(np.log(E / mu), 0.0))  # No energy loss below mu
    else:
        return 0


# Integrand for energy loss
# https://journals.aps.org/prd/pdf/10.1103/PhysRevD.44.R2625
def coll_energy_loss_integrand(T, tau, E, hard_pid=21):
    FmGeV = 1/0.19732687
    nf = 2  # Source?

    # Set C_R, "quadratic Casimir of the representation R of SU(3) for the parton"
    if hard_pid == 21:
        # For a gluon it's the adjoint representation C_A = N_c = 3
        CR = 3
    elif np.abs(hard_pid) < 7:
        # For a quark it's the fundamental representation C_F = 4/3 in QCD
        CR = 4 / 3
    else:
        # Ill-defined for other partons
        logging.error("Ill-defined Casimir factor for radiative energy transfer!")
        CR = 0

    # Set alpha_s
    ALPHAS = (config.constants.G**2) / (4*np.pi)

    # Calculate and return energy loss per unit length of this step.
    mg = (config.constants.G * T / np.sqrt(3)) * np.sqrt(1 + (nf / 6))  # Thermal gluon mass, see paper
    return (-1) * FmGeV * CR * (3 / 4) * (8 * np.pi * (ALPHAS ** 2) / 3) * (1 + (nf / 6)) * (T ** 2) * np.log(
        (2 ** (nf / (2 * (6 + nf)))) * 0.920 * (np.sqrt(E * T) / mg))


# The upper limit of the momentum transfer, for radiation and elastic scattering
def momentum_transfer_cutoff(E, mu, uperp, uz, Q_factor=None, frame=None):
    """
    Upper limit Q [GeV] of the momentum transfer from a scattering centre to a parton with lab energy E, where the fluid has the
    velocity (uperp, uz) relative to the parton. This is the only place where it is defined: the integral over q in the radiation
    (aniso_rad_dist) and all elastic models except "flow_lla" take it from here, so that both see the same medium.

        CUTOFF_FRAME    Q^2 = Q_FACTOR * mu * ...     limits in the elastic scattering       limits in the radiation
        "rest"          p . u (fluid's rest frame)    invariant transfer, sqrt(-t) < Q       transverse transfer, q_perp < Q
        "lab"           E (lab)                       q_perp < Q                             q_perp < Q

    "rest" does not depend on the rapidity of the parton in a boost-invariant medium, "lab" does. A boost along the parton does not
    change q_perp, so the value also holds in the frame of the spectrum, u_z = 0. "flow_sampled_exact" always limits sqrt(-t).
    Why the limits of "rest" are consistent although they differ: see "Tilt of the cutoff region" in the "flow_sampled" block.
    """
    Q_factor = config.jet.elastic.Q_FACTOR if Q_factor is None else Q_factor
    frame = config.jet.elastic.CUTOFF_FRAME if frame is None else frame
    if frame == "rest":
        E = rest_frame_boost(uperp, uz) * E
    elif frame != "lab":
        raise ValueError(f"Unknown CUTOFF_FRAME '{frame}'. Use 'rest' or 'lab'.")
    return np.sqrt(Q_factor * E * mu)


# Exact single-Born moments of the elastic kernel (COL_MODEL "flow")
r"""
Means of the sampled kernel (see the "flow_sampled" block below), per lab-frame length:

    rate                      = gamma (1 - u_z) / lambda                       (scatterings per length)
    <q_perp along u_perp>     = u_perp mu^2 / ((1 - u_z) E) * D(xi)            (per scattering)
    <q_perp^2>                = mu^2 * M2(xi)
    <q^0>                     = u_perp <q_par> / (1 - u_z) - u_z <q_perp^2> / (2 E (1 - u_z))

    M2(xi)     = ln(1 + xi) - xi / (1 + xi)
    D_lab(xi)  = (1/2) [ ln(1 + xi) - xi (2 xi + 1) / (1 + xi)^2 ]    cutoff q_perp < Q,                xi = Q_FACTOR E / mu
    D_rest(xi) = (1/2) [ ln(1 + xi) - xi / (1 + xi) ]                 cutoff -t < Q^2 to first order,     xi = Q_FACTOR E' / mu
The rest-frame cutoff edge moves with angle, q_edge = Q (1 + Delta(Q)/2E), which adds (1/2) xi^2/(1 + xi)^2 to D
(see "Tilt of the cutoff region" in the "flow_sampled" block).
Leading log: D -> (1/2) ln(xi), M2 -> ln(xi); drift_integrand / cet_integrand keep (1/2) ln(E/mu) ("flow_lla").
K_F_DRIFT scales the flow-induced kernel term (D), as in the sampler; the u_z <q_perp^2> term is kinematic.
"""


def _elastic_moment_factors(T, u_perp, u_par, E, hard_pid=21):
    """Return (gamma * inv_lambda [1/fm], mu, D, M2) for the cutoff that the radiation has too."""
    FmGeV = 1 / 0.19732687
    inv_lambda_val = inv_lambda(T, hard_pid=hard_pid, soft_pid=None)
    mu = mu_DeBye(T)
    gamma = 1 / np.sqrt(1 - u_par ** 2 - u_perp ** 2)
    xi = momentum_transfer_cutoff(E, mu, u_perp, u_par) ** 2 / mu ** 2
    if config.jet.elastic.CUTOFF_FRAME == "rest":
        D = 0.5 * (np.log1p(xi) - xi / (1 + xi))
    else:
        D = 0.5 * (np.log1p(xi) - xi * (2 * xi + 1) / (1 + xi) ** 2)
    M2 = np.log1p(xi) - xi / (1 + xi)
    return FmGeV * gamma * inv_lambda_val, mu, D, M2


def drift_integrand_exact(T, u_perp, u_par, E, hard_pid=21):
    """Mean transverse momentum transfer along u_perp per lab-frame length [GeV/fm], exact single-Born moment."""
    rate, mu, D, _ = _elastic_moment_factors(T, u_perp, u_par, E, hard_pid)
    # rate * (1 - u_z) * u_perp mu^2 D / ((1 - u_z) E): the (1 - u_z) Jacobian cancels
    return rate * config.jet.K_F_DRIFT * u_perp * mu ** 2 * D / E


def cet_integrand_exact(T, u_perp, u_par, E, hard_pid=21):
    """Mean energy (longitudinal momentum) transfer per lab-frame length [GeV/fm], exact single-Born moment."""
    rate, mu, D, M2 = _elastic_moment_factors(T, u_perp, u_par, E, hard_pid)
    flow = config.jet.K_F_DRIFT * u_perp ** 2 * mu ** 2 * D / ((1 - u_par) * E)
    kinematic = u_par * mu ** 2 * M2 / (2 * E)
    # rate * (1 - u_z) * [u_perp <q_par>/(1 - u_z) - u_z <q^2>/(2E(1 - u_z))]
    return rate * (flow - kinematic)


# Collisional interaction momentum transfer public API
def collisional_delta(particle: hard_particles.Particle, medium: plasma.plasma, dt: float,
                      moments: str = "exact") -> hard_particles.ParticleDelta:
    """
    Deterministic mean elastic momentum transfer over one step.
    moments="exact": drift_integrand_exact / cet_integrand_exact (COL_MODEL "flow").
    moments="lla":   leading-log drift_integrand / cet_integrand (COL_MODEL "flow_lla").
    """
    if moments == "exact":
        drift_fn, cet_fn = drift_integrand_exact, cet_integrand_exact
    elif moments == "lla":
        drift_fn, cet_fn = drift_integrand, cet_integrand
    else:
        raise ValueError(f"Unknown collisional moments '{moments}'. Use 'exact' or 'lla'.")
    # Start counters
    dpx = 0
    dpy = 0
    dpz = 0

    # Gather particle and medium properties.
    p = particle.p3
    point = particle.coords_milne
    temp = medium.temp(point).item()
    if np.isnan(temp):  # Cancel evolution if we exit the plasma space
        raise NoMedium()
    elif temp < config.jet.T_HRG:  # Cancel evolution if we exit the plasma phase
        raise HadronGas()
    u = np.array([float(medium.x_vel(point).item()), float(medium.y_vel(point).item()), float(medium.z_vel(point).item())])

    # Get perp and parallel medium flow velocity
    uperp = utilities.perp_vec(a=u, b=p)
    upar = utilities.par_vec(a=u, b=p)
    upar_scalar = np.sign(np.dot(upar, p)) * np.linalg.norm(upar)

    # Get pathlength traveled
    delta_t, delta_x, delta_y, delta_z = particle.next_pathlength(dt, cart=True)
    pathlength = np.sqrt(delta_x**2 + delta_y**2 + delta_z**2)

    # Compute flow-induced broadening, add to momentum transfer.
    drift = drift_fn(T=temp, u_perp=np.linalg.norm(uperp), u_par=upar_scalar,
                                               E=particle.E, hard_pid=particle.id) * pathlength
    uperp_mag = np.linalg.norm(uperp)
    if uperp_mag > 0.0:
        uperp_hat = uperp / uperp_mag  # Unit vector in direction of u_perp
    else:
        uperp_hat = np.array([0, 0, 0])
    drift_vec = drift * uperp_hat

    dpx += float(drift_vec[0])
    dpy += float(drift_vec[1])
    dpz += float(drift_vec[2])

    # Compute longitudinal momentum transfer, add to momentum transfer
    cet = cet_fn(T=temp, u_perp=np.linalg.norm(uperp), u_par=upar_scalar,
                                               E=particle.E, hard_pid=particle.id) * pathlength
    p_mag = np.linalg.norm(p)
    p_hat = p / p_mag  # Unit vector in direction of p
    cet_vec = cet * p_hat

    dpx += float(cet_vec[0])
    dpy += float(cet_vec[1])
    dpz += float(cet_vec[2])

    return hard_particles.ParticleDelta(dpx=dpx, dpy=dpy, dpz=dpz)


##########################################################################################
# Sampled elastic broadening in a flowing medium: COL_MODEL "flow_sampled"               #
# Sadofyev, Sievert, Vitev, arXiv:2104.09513, Eqs. (12), (13a), (B18), (21)              #
##########################################################################################
r"""
Single-Born kernel for a parton with a definite momentum (see "Local Single Particle Drift Rate" notes).

In a Markov Monte Carlo each step starts from a definite parton momentum. In the parton's own frame (z along p), the
source is one on-shell particle: dN0/(d^2k dk0) = delta^2(k_perp) delta(k0 - E). Starting from SSV (B18) with the
source kept unexpanded in energy, and converting the invariant distribution E dN/d^3p to a number distribution
(the factor E_0 / E_f = 1 - Delta/E), the kick density per scattering is

    P(q) d^2q = sigma(q)/sigma_0 [ 1 - Delta/E - (Delta/E) q^2 d ln(sigma)/dq^2 ] d^2q,     Delta = u_perp.q_perp / (1 - u_z)
              = sigma(q)/sigma_0 [ 1 + a(q) cos(phi_q) ] d^2q,
    a(q)      = u_perp q (q^2 - mu^2) / ((1 - u_z) E (q^2 + mu^2))          (Gyulassy-Wang)

with phi_q measured from u_perp. a(q) changes sign at q = mu: soft kicks lean against the flow, hard kicks along it.
The cos(phi) term integrates to zero over angle, so the scattering probability is unchanged (unitarity). The
double-Born term carries no net momentum transfer; it is the no-scattering probability, which the Poisson number of
scatterings supplies.

Momentum transfer per kick. The scattering centre is static in the fluid rest frame, so q^0 = u . q, and the parton
stays on shell. To first sub-eikonal order:
    q^0 = Delta - u_z q_perp^2 / (2 E (1 - u_z))         (energy given to the parton)
    q_z = Delta - q_perp^2 / (2 E (1 - u_z))             (longitudinal momentum along p)
At u = 0 the parton's energy is unchanged (q_z = -q_perp^2 / 2E). The mean transverse kick per lab length is
    (u_perp gamma mu^2 / 2 E lambda) [ln(1 + xi) - xi(2 xi + 1)/(1 + xi)^2]  ->  (u_perp gamma mu^2 / 2 E lambda) ln(xi / e^2),
xi = Q^2/mu^2 (lab cutoff; see drift_integrand_exact for the rest-frame cutoff). The means of this kernel are
drift_integrand_exact and cet_integrand_exact (COL_MODEL "flow"). Q_FACTOR = e^2 with the lab cutoff reproduces the
leading-log drift_integrand ("flow_lla") up to O(mu/E).

UV cutoff Q (momentum_transfer_cutoff, the same as in the radiation):
- CUTOFF_FRAME "rest" (default): applied to the momentum transfer in the rest frame of the scattering centres,
      |Q'|^2 = -t = q_perp^2 (1 - Delta/E) < Q^2 = Q_FACTOR * E' * mu,     E' = gamma (1 - u_z) E,
  i.e. -t < s with s evaluated where the centres are static. Like the kernel, the edge is expanded to first order:
      q_perp < Q (1 + Delta(Q)/2E) = Q (1 + (b/2) cos(phi_q)),     b = u_perp Q / ((1 - u_z) E).
  Do not use the unexpanded condition: Delta/E grows with q, so for b > 2/(3 sqrt(3)) = 0.38 it has no upper end along the flow, and
  the mean kick gets too large (until 2026-12-17, by 10 - 50% at p . u = 3 - 10 mu and u_perp = 0.5 - 0.7). With the expanded edge it is
  within 3% of the exact one for p . u > 3 mu (checked up to u_perp = 0.7). The exact one, "flow_sampled_exact", is equal to the moment "flow" at any energy.
- "lab": q_perp < Q = sqrt(Q_FACTOR * E * mu), as in SSV.
The two agree at leading log in E/mu up to the ln(gamma (1 - u_z)) shift of the cutoff.

Tilt of the cutoff region ("rest"). The potential depends on -t = q_perp^2 + q_z^2 - q_0^2 (arXiv:2104.09513, Eq. 82), not on q_perp
alone. The cutoff is part of the potential, so it limits -t. In the rest frame of the centres this region is centred on the parton's
direction. In the lab it is a disk |q_perp| < Q whose centre is moved along the flow by
    delta = Q^2 u_perp / (2 (1 - u_z) E) = (Q_FACTOR / 2) gamma u_perp mu.
A disk centred in the lab would instead give a mean sideways kick in the rest frame, where the medium is isotropic.
Size of the effect on the mean kick along the flow:
- Without flow the kicks cancel over angle. The mean kick is what is left, u_perp mu^2 / ((1 - u_z) E) * D, of order mu^2/E.
- Moving the disk adds hard kicks, q ~ Q, along the flow and removes them against it. Such kicks are rare, but large: together they give
      pi Q^2 sigma(Q)/sigma_0 * delta = delta mu^2/Q^2 = u_perp mu^2 / ((1 - u_z) E) * 1/2.
  Q cancels. This is of the same order, mu^2/E, as the mean kick itself: 1/2 out of D ~ (1/2) ln(xi) - 1/2, about a third of it at 10 GeV.
  The tilt is therefore not a small correction to the drift. It does not change <q_perp^2> at this order.
- In the radiation the region also moves, by a term ~ 1/(x E) like the flow corrections of the spectrum. But there a q ~ Q has no large
  weight: the q integral converges at q ~ mu, k, and the edge gives only a fraction ~ mu^2/Q^2 of the flow corrections (about 2% of the
  gluons' mean k_perp). It is left out, and the radiation has q_perp < Q.

Sampling (exact for the kernel above): |q| from the Gyulassy-Wang form truncated at an upper bound Q_hi that
contains the whole cutoff region; phi from 1 + a cos(phi) by rejection; then kicks outside the cutoff region are
discarded. Discarding thins the Poisson process, so the number of kicks kept stays Poisson with mean
rate * integral over the region of sigma (1 + a cos phi). Where |a(q)| > 1, the first-order-in-(u q / E) expansion
has broken down: a is clipped to +-1 and the clip is counted on the particle (el_n_clipped).

Validity: at p . u = Q_FACTOR * mu, the cutoff (frame "rest") reaches Q = p . u, and transfers are no longer small. Below, the
expanded q_z puts partons off the mass shell and they gain energy, also in a medium at rest: use jet.thermalization there.
"""


def _elastic_cutoff(E, mu, uperp, uz, Q_factor, frame):
    """Return (Q, Q_hi): the cutoff scale and an upper bound on |q_perp| that contains the whole cutoff region."""
    Q = momentum_transfer_cutoff(E, mu, uperp, uz, Q_factor, frame)
    if frame == "lab":  # q_perp < Q
        return Q, Q
    # q_perp < Q (1 + (b/2) cos(phi)): the largest q_perp is along u_perp.
    b = uperp * Q / ((1.0 - uz) * E)
    return Q, Q * (1.0 + 0.5 * b)


def sample_elastic_kicks_core(n, E, mu, uperp, uz, rng, Q_factor=1.0, frame="lab", K=1.0):
    """
    Vectorized sampler: n trial scatterings drawn at rate * c(Q_hi); returns the kicks kept inside the cutoff region.

    Parameters: n trials, E (GeV, scalar or array of length n), mu (GeV), uperp = |u_perp| >= 0, uz = u . p_hat (signed),
    rng, Q_factor, frame ('rest' or 'lab'), K (scale of the flow terms).
    Returns dict with arrays q (|q_perp|), phi (from u_perp), q_z, q0 for the kept kicks, the boolean mask `keep`
    over the n trials, counts n_kept and n_clipped, and c_hi = Q_hi^2 / (Q_hi^2 + mu^2), the fraction of the total
    cross section the trials were drawn from.
    """
    E = np.broadcast_to(np.asarray(E, dtype=float), (n,)).copy()
    Q, Q_hi = _elastic_cutoff(E, mu, uperp, uz, Q_factor, frame)
    Q = np.broadcast_to(Q, (n,))
    Q_hi = np.broadcast_to(Q_hi, (n,))
    c_hi = Q_hi ** 2 / (Q_hi ** 2 + mu ** 2)

    r = rng.uniform(0.0, 1.0, n) * c_hi
    q = mu * np.sqrt(r / (1.0 - r))  # Gyulassy-Wang |q_perp| truncated at Q_hi

    a = K * uperp * q * (q ** 2 - mu ** 2) / ((1.0 - uz) * E * (q ** 2 + mu ** 2))
    clipped = np.abs(a) > 1.0
    a = np.clip(a, -1.0, 1.0)

    phi = np.empty(n)
    todo = np.arange(n)
    while todo.size:
        trial = rng.uniform(0.0, 2.0 * np.pi, todo.size)
        bound = 1.0 + np.abs(a[todo])
        ok = rng.uniform(0.0, 1.0, todo.size) * bound < 1.0 + a[todo] * np.cos(trial)
        phi[todo[ok]] = trial[ok]
        todo = todo[~ok]

    delta = uperp * q * np.cos(phi) / (1.0 - uz)
    if frame == "rest":
        keep = q < Q * (1.0 + 0.5 * uperp * Q * np.cos(phi) / ((1.0 - uz) * E))  # -t < Q^2 to first order
    else:
        keep = q < Q

    q, phi, delta, Ek = q[keep], phi[keep], delta[keep], E[keep]
    q_z = delta - q ** 2 / (2.0 * Ek * (1.0 - uz))
    q0 = delta - uz * q ** 2 / (2.0 * Ek * (1.0 - uz))
    return {"q": q, "phi": phi, "q_z": q_z, "q0": q0, "keep": keep, "n_kept": int(keep.sum()),
            "n_clipped": int(np.sum(clipped & keep)), "c_hi": c_hi}


##########################################################################################
# Sampled elastic scattering without expansion in q / E: COL_MODEL "flow_sampled_exact"  #
##########################################################################################
r"""
The same scattering centres, to all orders in q / E. In the fluid's rest frame, where the centres are static, a scattering rotates
the parton's momentum and leaves its energy p . u unchanged. The kernel is the Gyulassy-Wang cross section in the momentum transfer,

    d sigma / d|q|^2  ~  1 / (|q|^2 + mu^2)^2,     |q|^2 = -t = 2 (p . u)^2 (1 - cos theta) < min(Q^2, 4 (p . u)^2),

with a uniform azimuth. Q is the cutoff of the other models and the radiation, and the second limit is backward scattering. Every
scattering is done by a boost to the rest frame, a rotation, and the boost back. So the parton stays on shell and p . u is
conserved, also below a few mu. The spin-dependent factors at large angles are not included.

All effects of the flow follow from the boost. The mean momentum transfer per scattering (of any angle) is

    <Delta p^mu> = mu^2 M2 / (2 (p . u)^2) [(p . u) u^mu - p^mu],         M2 = ln(1 + xi) - xi / (1 + xi),   xi = max|q|^2 / mu^2.

To first order in q / E the kernel is that of "flow_sampled", and while Q < 2 p . u, this mean is the one of "flow" with
CUTOFF_FRAME "rest". The radiation is only known to first sub-eikonal order, so this model goes beyond its accuracy.

There is no energy loss in the rest frame, and no approach to the temperature: static centres only make the momentum isotropic.
"""


def boost_momentum(p, u):
    """Massless 3-momenta p, shape (..., 3), in the frame that moves with velocity u. Use -u to go back."""
    p, u = np.asarray(p, dtype=float), np.asarray(u, dtype=float)
    gamma = 1.0 / np.sqrt(1.0 - np.dot(u, u))
    along = p @ u
    E = np.linalg.norm(p, axis=-1)
    return p + (gamma ** 2 / (gamma + 1.0) * along - gamma * E)[..., None] * u


def scatter_at_rest(p, mu, rng, Q):
    """
    Scatter each of the momenta p, shape (n, 3), once, in the rest frame of the scattering centres, with |q| < Q (a number
    or an array). Returns the new momenta and the |q|^2 of each scattering.
    """
    E = np.linalg.norm(p, axis=1)
    q2_max = np.minimum(np.square(Q), 4.0 * E ** 2)
    r = rng.uniform(0.0, 1.0, len(p)) * q2_max / (q2_max + mu ** 2)
    q2 = mu ** 2 * r / (1.0 - r)
    phi = rng.uniform(0.0, 2.0 * np.pi, len(p))

    p_hat = p / E[:, None]
    seed = np.eye(3)[np.argmin(np.abs(p_hat), axis=1)]
    e1 = np.cross(p_hat, seed)
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    e2 = np.cross(p_hat, e1)
    one_minus_cos = np.minimum(q2 / (2.0 * E ** 2), 2.0)
    sin = np.sqrt(one_minus_cos * (2.0 - one_minus_cos))
    new = (1.0 - one_minus_cos)[:, None] * p_hat + (sin * np.cos(phi))[:, None] * e1 + (sin * np.sin(phi))[:, None] * e2
    return new * (E / np.linalg.norm(new, axis=1))[:, None], q2


def _ssv_scatterings(particle, p, u, mu, scatterings, rng):
    """Momentum transfer of one step in the model "flow_sampled". scatterings: their mean number, without cutoff."""
    E = float(np.linalg.norm(p))
    p_hat = p / E
    u_perp_vec = utilities.perp_vec(a=u, b=p)
    uperp = float(np.linalg.norm(u_perp_vec))
    uz = float(np.dot(u, p_hat))

    s = config.jet.elastic
    _, Q_hi = _elastic_cutoff(E, mu, uperp, uz, s.Q_FACTOR, s.CUTOFF_FRAME)
    n = int(rng.poisson(scatterings * (Q_hi ** 2 / (Q_hi ** 2 + mu ** 2))))
    if n == 0:
        return np.zeros(3)
    k = sample_elastic_kicks_core(n, E, mu, uperp, uz, rng, Q_factor=s.Q_FACTOR, frame=s.CUTOFF_FRAME, K=config.jet.K_F_DRIFT)
    particle.el_n_scatter += k["n_kept"]
    particle.el_n_clipped += k["n_clipped"]
    if k["n_kept"] == 0:
        return np.zeros(3)
    q, phi = k["q"], k["phi"]
    particle.el_sum_q2 += float(np.sum(q ** 2))

    # Transverse basis: e1 along u_perp (phi = 0), e2 completes it around p_hat
    if uperp > 0.0:
        e1 = u_perp_vec / uperp
    else:
        e1, _ = utilities.transverse_basis(p_hat)
    e2 = np.cross(p_hat, e1)
    return np.sum(q * np.cos(phi)) * e1 + np.sum(q * np.sin(phi)) * e2 + np.sum(k["q_z"]) * p_hat


def _exact_scatterings(particle, p, u, mu, scatterings, rng):
    """Momentum transfer of one step in the model "flow_sampled_exact". scatterings: their mean number, without cutoff."""
    E = float(np.linalg.norm(p))
    uz = float(np.dot(u, p / E))
    uperp = float(np.linalg.norm(utilities.perp_vec(a=u, b=p)))
    Q = float(momentum_transfer_cutoff(E, mu, uperp, uz))
    p_rest = boost_momentum(p, u)[None, :]
    q2_max = min(Q ** 2, 4.0 * float(np.sum(p_rest ** 2)))
    n = int(rng.poisson(scatterings * q2_max / (q2_max + mu ** 2)))
    if n == 0:
        return np.zeros(3)
    for _ in range(n):
        p_rest, q2 = scatter_at_rest(p_rest, mu, rng, Q)
        particle.el_sum_q2 += float(q2[0])
    particle.el_n_scatter += n
    return boost_momentum(p_rest[0], -u) - p


def sampled_collisional_delta(particle: hard_particles.Particle, medium: plasma.plasma, dt: float, rng=None,
                              exact: bool = False) -> hard_particles.ParticleDelta:
    """
    Sum of sampled elastic kicks over one lab-frame step. Records diagnostics on the particle.
    exact=False: kernel to first order in q / E (COL_MODEL "flow_sampled"). exact=True: COL_MODEL "flow_sampled_exact".
    """
    rng = rng if rng is not None else utilities.rng
    p = np.asarray(particle.p3, dtype=float)
    point = particle.coords_milne
    temp = medium.temp(point).item()
    if np.isnan(temp):
        raise NoMedium()
    if temp < config.jet.T_HRG:
        raise HadronGas()
    u = np.array([float(medium.x_vel(point).item()), float(medium.y_vel(point).item()),
                  float(medium.z_vel(point).item())])

    _, dx, dy, dz = particle.next_pathlength(dt, cart=True)
    pathlength = float(np.sqrt(dx ** 2 + dy ** 2 + dz ** 2))  # fm
    inv_lambda_fm = inv_lambda(temp, hard_pid=particle.id, soft_pid=None) / 0.1973269804  # 1/fm
    uz = float(np.dot(u, p / float(np.linalg.norm(p))))
    gamma = 1.0 / np.sqrt(1.0 - float(np.dot(u, u)))
    scatterings = gamma * (1.0 - uz) * pathlength * inv_lambda_fm

    model = _exact_scatterings if exact else _ssv_scatterings
    dp = model(particle, p, u, mu_DeBye(T=temp), scatterings, rng)
    return hard_particles.ParticleDelta(dpx=float(dp[0]), dpy=float(dp[1]), dpz=float(dp[2]))


# Radiative interaction momentum transfer public API
def rad_delta(particle: hard_particles.Particle, medium: plasma.plasma, dtau: float) -> hard_particles.ParticleDelta:
    # Start counters
    dpx = 0
    dpy = 0
    dpz = 0

    # Gather particle and medium properties.
    p = particle.p3
    point = particle.coords_milne
    temp = medium.temp(point).item()
    if temp == np.nan:  # Cancel evolution if we exit the plasma space
        raise NoMedium()
    elif temp < config.jet.T_HRG:  # Cancel evolution if we exit the plasma phase
        raise HadronGas()

    # Get total pathlength traveled in the plasma
    pathlength = particle.pathlength_since(medium.tau0)

    # Get pathlength traveled in this step
    delta_t, delta_x, delta_y, delta_z = particle.next_pathlength(dtau, cart=True)
    delta_pathlength = np.sqrt(delta_x ** 2 + delta_y ** 2 + delta_z ** 2)

    # Compute radiative longitudinal energy loss -- Note particle LOSES the energy radiated, so we have (-1) factor
    E_change = float((-1) * rad_energy_integrand(temp, pathlength, particle.E, hard_pid=particle.id,
                                      model='GLV') * delta_pathlength)
    E_change = max(E_change, -max(particle.E - mu_DeBye(temp), 0.0))  # The loss ~ ln(E / mu) ends at mu. Don't step past it.

    # Add energy change to momentum parallel to particle motion (unit vector in direction of p)
    # Radiated energy does only comes from momentum of particle, not from mass.
    p_hat = p / np.linalg.norm(p)
    dpx += float(E_change * p_hat[0])
    dpy += float(E_change * p_hat[1])
    dpz += float(E_change * p_hat[2])


    return hard_particles.ParticleDelta(dpx=dpx, dpy=dpy, dpz=dpz)


def rest_frame_boost(uperp, uz):
    """
    (p . u) / E for a massless parton in a fluid with velocity (uperp, uz) relative to its direction: the parton's energy in
    the fluid's rest frame over its energy in the lab.
    """
    return (1.0 - uz) / np.sqrt(1.0 - uperp ** 2 - uz ** 2)


# Radiation distribution summoner
def aniso_rad_dist(E: float, temp:float, t: float, uperp: float, uz: float,
                   x_values: np.ndarray, k_perp_values: np.ndarray, phi_values: np.ndarray,
                   dt: float, CR=3.0):
    """
    Function that generates a 3D numpy array of the number distribution of emitted gluons over the current step in the
    medium.

    E, uperp, uz (along the parton) and t, the path in fm since the parton's birth, are given in the lab frame.

    Returns in the parton frame organized (kperp, phi, x)
    """
    hbarc = 0.1973269804  # GeV * fm
    mu = mu_DeBye(T=temp)

    # Perform longitudinal boost to longitudinal rest frame of the fluid
    """
    The spectrum (https://arxiv.org/abs/2406.14628) was derived in the frame where the fluid does not move along the hard
    particle, u_z = 0. Every input has to be given in that frame, which is reached from the lab by a boost along the
    particle with the local u_z. With boost = gamma (1 - u_z) and gamma = 1 / sqrt(1 - u_z^2):

    E' = boost * E              massless particle, p_perp = 0
    z' = boost * z              production and scattering are both on the particle's light-like path, Delta t = Delta z
    u_perp' = gamma * u_perp    velocity transformation, for u_z' = 0
    rho' = rho / sqrt(1 - u_perp'^2)    rho(T) is the density in the fluid's own rest frame, which still moves with u_perp'.
                                        It enters through inv_lambda = rho * sigma.

    x and k_perp do not change (if k_z || p_z). The LPM phase k_perp^2 z / (2 x E) is then the same in both frames. Only the
    local flow enters z': at first order in opacity there is a single scattering.

    Every E in the spectrum is E'. The limits on k_perp, x and q are not part of the derivation. radiation.py applies those on
    k_perp and x at p . u = E' / sqrt(1 - u_perp'^2), the parton's energy in the fluid's rest frame, so that they do not depend
    on the frame. The one on q is that of the elastic scattering, with the frame chosen by CUTOFF_FRAME.

    Note: The density and DeBye mass are derived from the Lorentz-invariant local temperature, which is defined
          for all hydro codes consistently -- not from T^{00} of the energy-momentum tensor, but from the Lorentz
          invariant energy density defined by the full contraction epsilon = u_{mu} u_{nu} T^{mu nu}.
    """
    gamma = 1 / np.sqrt(1 - uz**2)
    boost = gamma * (1 - uz)
    E_prime = boost * E
    uperp_prime = gamma * uperp
    to_rest = 1 / np.sqrt(1 - uperp_prime**2)  # from E' to the fluid's rest frame

    # Distribution of the radiation generated in this step -- still unnormalized at this point. Zero outside kinematic bounds.
    dt_rad_dist = spectrum(x=x_values, k_perp=k_perp_values, phi=phi_values, E=E_prime, mu=mu, u_perp=uperp_prime,
                           z0=boost * t / hbarc, dz=boost * dt / hbarc,  # dz = dt for a massless particle
                           q_max=momentum_transfer_cutoff(E, mu, uperp, uz))

    # Multiply by constants and the scattering rate to get dN/dxd2k properly normalized, including Casimir factor
    """
    The derivation has rho * g^4 / (q^2 + mu^2)^2 for quark scattering centers. In terms of the total cross section of the
    radiated gluon on a quark, sigma_qg = g^4 / (8 pi mu^2), this is rho * sigma_qg * 8 pi mu^2 / (q^2 + mu^2)^2.
    The color of the center only changes sigma, so rho * sigma summed over quarks and gluons is the inverse mean free path.
    It is the one of the radiated gluon, whatever the parent is: the parent's color charge is in CR.
    """
    inv_lambda_val = inv_lambda(T=temp, hard_pid=21) * to_rest  # rho'
    norm = CR * (config.constants.G ** 2) * (8 * np.pi * mu ** 2) * inv_lambda_val / (2 * ((2 * np.pi) ** 3))
    dt_rad_dist = norm * dt_rad_dist

    # Correlated to the original x_values, this is the distribution in the frame with nonzero longitudinal velocity
    return dt_rad_dist


def lf_emission_momentum(k: np.ndarray, particle, medium: plasma.plasma):
    """
    Function to transform the 3-momentum of an emission from the jet frame to the lab frame
    """

    # Gather particle and medium properties.
    p = particle.p3
    point = particle.coords_milne
    u = np.array([float(medium.x_vel(point).item()), float(medium.y_vel(point).item()), float(medium.z_vel(point).item())])
    uperp = perp_vec(a=u, b=p)
    uperp_mag = np.linalg.norm(uperp)

    # By construction, the gluon kinematics correspond to:
    k_z_hat = p / np.linalg.norm(p)  # Direction of k_z is parallel to the hard particle
    if uperp_mag > 0.0:
        k_x_hat = uperp / uperp_mag  # Direction of k_x is parallel to the transverse flow
        k_y_hat = np.cross(k_z_hat, k_x_hat)  # Direction of k_y is perp to both of the above, k_x x k_y = k_z, permute to k_z x k_x = k_y
    else:
        # Direction of transverse flow uncertain... Orthonormal basis perp to k_z_hat, spectrum should be symmetric.
        logging.warning("Exactly zero uperp. Radiation using default orthonormal basis.")
        k_x_hat, k_y_hat = utilities.transverse_basis(k_z_hat)

    # Return transformed momentum 3-vector
    return np.array(k[0]*k_x_hat + k[1]*k_y_hat + k[2]*k_z_hat)


def E_gluons(particle: hard_particles.Particle, medium: plasma.plasma, dtau: float):
    """
    This function returns the analytically computed energy of emitted gluons at first order in opacity with infinite
    kinematic bounds, as in https://arxiv.org/pdf/nucl-th/0012092 Eq. 9, for a single step.
    """
    # Gather particle and medium properties.
    HBARC = 0.197327  # GeV·fm
    ALPHAS = (config.constants.G**2) / (4*np.pi)
    if particle.isq:
        CR = 4 / 3
    elif particle.isg:
        CR = 3
    else:
        # Default to quark CF
        CR = 4 / 3
    E = particle.E
    point = particle.coords_milne
    temp = medium.temp(point).item()
    if temp == np.nan:  # Cancel evolution if we exit the plasma space
        raise NoMedium()
    elif temp < config.jet.T_HRG:  # Cancel evolution if we exit the plasma phase
        raise HadronGas()

    # Get pathlength traveled in this step
    delta_t, delta_x, delta_y, delta_z = particle.next_pathlength(dtau, cart=True)
    delta_L = np.sqrt(delta_x ** 2 + delta_y ** 2 + delta_z ** 2)

    # The (z-z0) factor should be identified with the current pathlength in the plasma, particle.tau. This retains the
    # overall L^2 behavior of the function. The $\int dz$ factor gives us the pathlength in this step.
    intdz = delta_L / HBARC
    L0 = (max(particle.tau - medium.tau0, 0) / HBARC)  # Pathlength already traversed in the plasma at beginning of step
    L = (L0 + L0 + intdz) / 2  # Average pathlength in plasma of step, preventing 0.
    mu = mu_DeBye(T=temp)

    return ((2 * CR * ALPHAS/np.pi) * intdz * (mu ** 2) * inv_lambda(T=temp, hard_pid=particle.id)
            * L * np.log(E / mu))


def N_gluons(particle: hard_particles.Particle, medium: plasma.plasma, tau: float, dtau: float):
    """
    This function returns the analytically computed number of emitted gluons at first order in opacity with infinite
    kinematic bounds, as in https://arxiv.org/pdf/nucl-th/0012092 Eq. 7

    We take the opposite limit as they do to arrive at Eq. 9, assuming small x << x_c = (L mu^2 / (2 E)).
    Then, we can apply a factor of (1/(xE)) and integrate over x from x_{min} = mu/E to x_{max} = x_c. We need
    a minimum value of x here because, while dI/dx propto log(1/x) is integrable to zero,
    dN/dx propto log(1/x)/x is not.
    """
    # Gather particle and medium properties.
    HBARC = 0.197327  # GeV·fm
    ALPHAS = (config.constants.G**2) / (4*np.pi)
    if particle.isq:
        CR = 4 / 3
    elif particle.isg:
        CR = 3
    else:
        # Default to quark CF
        CR = 4 / 3
    E = particle.E
    point = particle.coords_milne
    temp = medium.temp(point).item()
    if temp == np.nan:  # Cancel evolution if we exit the plasma space
        raise NoMedium()
    elif temp < config.jet.T_HRG:  # Cancel evolution if we exit the plasma phase
        raise HadronGas()

    # Get pathlength traveled in this step
    delta_t, delta_x, delta_y, delta_z = particle.next_pathlength(dtau, cart=True)
    delta_L = np.sqrt(delta_x ** 2 + delta_y ** 2 + delta_z ** 2)

    # The (z-z0) factor should be identified with the current pathlength in the plasma, particle.tau. This retains the
    # overall L^2 behavior of the function. The $\int dz$ factor gives us the pathlength in this step.
    intdz = delta_L / HBARC
    L0 = (max(tau, 0) / HBARC)
    L = (L0 + L0 + intdz) / 2  # Average pathlength in plasma of step, preventing 0.
    mu = mu_DeBye(T=temp)
    xmin = mu / E
    inv_lambda_val = inv_lambda(T=temp, hard_pid=particle.id)
    log_factor = np.log(L * (mu ** 2) / (2 * E * xmin))

    # Note here that the 1/2 inside the log is scheme dependent. It also is a constant, so leading log approximations
    # often drop it. Don't be too perturbed by its presence or absence in different works.
    return ((CR * ALPHAS/np.pi) * intdz * inv_lambda_val
            * log_factor**2)


def sample_rad_dist(rad_dist, k_perp_values, phi_values,
                    x_values, N_samples=1, mu=0.3, E=10.0, rng=np.random.default_rng()):
    """
    Function to sample radiation distribution for kx, ky, kz.
    Treat dI/(dx d^2 k) as an (unnormalized) 3D probability density and draw N_samples points (k_perp, phi, x).
    Then, convert to cartesian coordinate vector (kx, ky, kz) and return.
    """
    # Compute kinematic bounds
    x_min = mu / E
    x_max = 1.0 - mu / E
    kperp_min = mu
    kperp_max = lambda x : np.sqrt((E ** 2) * np.minimum(x ** 2, (1.0 - x) ** 2) - mu ** 2)

    # Build a normalized flat PDF, then a CDF
    # Compute bin widths using gradient (handles non-uniform spacing)
    dkperp = np.gradient(k_perp_values)  # shape: (len(k_perp_values),)
    dphi = np.full_like(phi_values, 2 * np.pi / len(phi_values))  # shape: (len(phi_values),) -- phi periodic!
    dx = np.gradient(x_values)  # shape: (len(x_values),)

    # Build 3D volume element array via outer products -- includes Jacobian factor for the angular differential
    dV = (k_perp_values * dkperp)[:, None, None] * dphi[None, :, None] * dx[None, None, :]  # shape: (Nkperp, Nphi, Nx)

    # Flatten the 3D intensity array into a 1D array of probabilities (note multiplication by bin volume)
    I_flat = (rad_dist * dV).ravel()
    I_flat_pos = np.clip(I_flat, 0, None)  # ensure non-negative  # ensure non-negative
    pdf = I_flat_pos / I_flat_pos.sum()  # normalize to sum to 1
    cdf = np.cumsum(pdf)  # build CDF
    cdf[-1] = 1.0  # Force exact upper bound — removes all floating point slop

    # Draw uniform samples and find where they land in the CDF
    uniform_samples = 1.0 - rng.uniform(size=N_samples)
    flat_indices = np.searchsorted(cdf, uniform_samples, side="right")  # shape: (N_samples,)

    # Convert flat indices back to 3D grid indices
    ikperp, iphi, ix = np.unravel_index(flat_indices, rad_dist.shape)

    # Look up the corresponding coordinate valuesand add jitter about the bin, so we don't sample exactly on the points
    success = False
    for i in np.arange(0, 1000):
        # Iteratively attempt to jitter around the selected coordinates
        sampled_k_perp = k_perp_values[ikperp] + rng.uniform(-0.5, 0.5, size=N_samples) * dkperp[ikperp]
        sampled_phi = phi_values[iphi] + rng.uniform(-0.5, 0.5, size=N_samples) * dphi[iphi]
        sampled_x = x_values[ix] + rng.uniform(-0.5, 0.5, size=N_samples) * dx[ix]

        # Re-enforce kinematic cuts -- the jitter can take us into unphysical regime -- resample jitter if failed
        if sampled_x < x_min:
            continue
        elif sampled_x > x_max:
            continue
        elif sampled_k_perp < kperp_min:
            continue
        elif sampled_k_perp > kperp_max(sampled_x):
            continue
        else:
            success = True
            break

    # If we failed to successfully sample a momentum, we return nans.
    if not success:
        return np.array([np.nan, np.nan, np.nan])

    # Convert to cartesian momenta
    sampled_kx = sampled_k_perp * np.cos(sampled_phi)
    sampled_ky = sampled_k_perp * np.sin(sampled_phi)
    # Invert $x = omega / E$ for massless particles
    sampled_kz = np.sqrt((sampled_x ** 2) * (E ** 2) - (sampled_k_perp ** 2))

    # Stack cartesian values
    emission_momentum = np.column_stack([sampled_kx, sampled_ky, sampled_kz])

    # Return in appropriate shape
    if N_samples == 1:
        return np.reshape(emission_momentum, 3)
    else:
        return emission_momentum


def sample_from_pdf(pdf_func, xmin, xmax, n_samples=1, n_grid=1_000, rng=None):
    """Rejection-sample from a PDF proportional to pdf_func on [xmin, xmax]."""
    rng = rng or np.random.default_rng()

    # Estimate the max of the PDF over the domain (for the envelope)
    x_grid = np.linspace(xmin, xmax, n_grid)
    y_grid = pdf_func(x_grid)
    pdf_max = np.nanmax(y_grid[np.isfinite(y_grid)])

    samples = np.empty(n_samples)
    count = 0
    while count < n_samples:
        # draw a batch at a time for speed
        batch = n_samples - count
        x_candidates = rng.uniform(xmin, xmax, size=batch * 2)
        y_candidates = rng.uniform(0, pdf_max, size=batch * 2)
        accepted = x_candidates[y_candidates < pdf_func(x_candidates)]
        n_take = min(len(accepted), batch)
        samples[count:count + n_take] = accepted[:n_take]
        count += n_take

    return samples[0:n_samples]


# Function to return the current emission rate and a sampled emission
def iso_an_Ng_and_k(particle: hard_particles.Particle, medium: plasma.plasma, tau: float, dtau: float,
                    rng=np.random.default_rng()):
    # Particle and medium props
    if particle.isq:
        CR = 4 / 3
    elif particle.isg:
        CR = 3
    else:
        logging.error("Invalid particle ID for aniso_nn radiation module!")
        raise Exception
    p = particle.p3
    E = np.linalg.norm(p) # Feed massless energy, since using massless derivation
    point = particle.coords_milne
    temp = medium.temp(point).item()
    mu = mu_DeBye(temp)

    # kinematic bounds
    # gamma = 1 / np.sqrt(1 - uz ** 2)
    # E_prime = gamma * (1 - uz) * E
    x_min, x_max, k_perp_min, k_perp_max_sq, valid = kinematic_domain(0.5, E, mu, u_perp=0.0)  # x=0.5 maximizes k_perp_max
    k_perp_max = np.sqrt(k_perp_max_sq)

    if not valid:
        return 0, None

    # https://arxiv.org/pdf/nucl-th/0006010 -- ballpark shape
    kperpfunc = lambda x: 1 / (x ** 2)
    xfunc = lambda x: (1 / x - 1 + x / 2)

    kperp = sample_from_pdf(pdf_func=kperpfunc, xmin=k_perp_min, xmax=k_perp_max, rng=rng).item()
    x = sample_from_pdf(pdf_func=xfunc, xmin=x_min, xmax=x_max, rng=rng).item()
    phi = rng.uniform(0, 2*np.pi, 1).item()

    k = np.array([kperp * np.cos(phi), kperp * np.sin(phi),
                  np.sqrt((x ** 2) * (E ** 2) - (kperp ** 2))])
    if k is None:
        return 0, None
    else:
        if np.isnan(np.amax(k)):
            print(x)
            print(k)
            return 0, None
        return N_gluons(particle=particle, medium=medium, tau=tau, dtau=dtau), k


def _direct_aniso_nn_Ng_and_k(E: float, temp: float, uperp: float, uz: float, t: float, dt: float,
                              CR: float=3.0):
    """
        Direct entry to compute the radiation number distribution and sample an emission

        Params:
            particle: hard_particles.Particle
                The particle to compute the radiation for.
            medium: plasma.plasma
                The surrounding plasma environment.
            dt: float
                Step size for the evolution in lab frame cartesian time.

        Returns:
            tuple: Ng (float), k (list)
            - Ng is the total integrated number of gluons expected in the macrostep.
            - k is the sampled kinematics (k_perp, phi, x) of gluon emissions.
        """
    mu = mu_DeBye(temp)
    #############################################################################################################
    # Compute the extrema of kinematic boundaries on gluon emission and create arrays of the coordinate values. #
    #############################################################################################################
    num_x_points = 20  # number of log-spaced points in kz to compute
    num_k_perp_points = 10  # num of points in kx & ky to compute
    num_phi_points = 32

    # Compute radiation kinematic bounds -- see https://arxiv.org/abs/nucl-th/0112071
    # Note that the energy going into the bounds is the energy in the rest frame of the fluid (u_perp = 0), as in radiation.py.
    E_rest = rest_frame_boost(uperp, uz) * E
    x_min, x_max, k_perp_min, k_perp_max_sq, valid = kinematic_domain(0.5, E_rest, mu, u_perp=0.0)  # x=0.5 maximizes k_perp_max
    k_perp_max = np.sqrt(k_perp_max_sq)

    # Break if there is no valid radiation regime
    if not valid:
        Ng = 0
        k = np.array([np.nan, np.nan, np.nan])
        return Ng, k

    # Create array of points in x
    x_min_pow = np.log10(x_min)  # minimum power of 10 in x to compute
    x_max_pow = np.log10(x_max)  # maximum power of 10 in x to compute
    x_values = np.logspace(x_min_pow, x_max_pow, num_x_points)

    # Create array of points in k_perp
    k_perp_values = np.linspace(k_perp_min, k_perp_max, num_k_perp_points)

    # Create array of points in phi
    phi_values = np.linspace(0, 2 * np.pi, num_phi_points, endpoint=False)  # does not include 2pi -- Overlap w/ 0

    # Create the 3D meshgrid coordinates based on t
    k_perp_grid, _, x_grid = np.meshgrid(k_perp_values, phi_values, x_values, indexing='ij')

    ##########################################################
    # Compute the radiation distribution on our desired grid #
    ##########################################################
    dt_rad_dist = aniso_rad_dist(E=E, t=t, temp=temp, uperp=uperp, uz=uz,
                                   x_values=x_values, k_perp_values=k_perp_values, phi_values=phi_values,
                                   dt=dt, CR=CR)

    #################################################################################
    # Integrate the distribution to find the expected number of gluons in this step #
    #################################################################################
    # (np.trapezoid handles integration of arbitrary spacing via coordinates)
    # Note the Jacobian applied to integrate over k_perp and phi as opposed to kx and ky.
    # Integrate over x with trapezoidal method
    integrand_x = np.trapezoid(k_perp_grid * dt_rad_dist, x_values, axis=2)  # shape: (n_k_perp, n_phi)

    # Integrate over phi via exact uniform Riemann sum (periodic domain,
    # NOT closed at 2*pi -- trapezoid drops the wrap-around segment).
    # This is exact for a truncated Fourier series in cos(phi), cos(2*phi) (our spectrum)
    # as long as num_phi_points is not a multiple of 2 (any N > 2 here is fine).
    dphi = 2 * np.pi / num_phi_points
    integrand_x_phi = dphi * np.sum(integrand_x, axis=1)  # shape: (n_k_perp,)

    # Integrate over k_perp (trapezoid appropriate -- non-periodic, linear spacing)
    Ng = np.trapezoid(integrand_x_phi, k_perp_values, axis=0)  # scalar

    ##############################################################################################
    # Sample the distribution for a gluon emission coordinate based on this step's distribution. #
    ##############################################################################################
    if Ng > 0.0:
        k = sample_rad_dist(dt_rad_dist, N_samples=1,
                            k_perp_values=k_perp_values, phi_values=phi_values,
                            x_values=x_values, mu=mu, E=E)
    else:
        k = np.array([np.nan, np.nan, np.nan])

    # Return your hard earned values, with warnings if something went wrong with the sampling.
    if Ng == 0:
        pass
    elif np.amax(np.isnan(k)):
        logging.warning("Nans in emission momentum!")
        logging.warning(k)
    elif k[2] < 0:
        logging.warning("!\n!\n!\nEmitted gluon is backward facing!!! Not good!\n!\n!\n!")
    return Ng, k


# Function to return the current emission rate and a sampled emission
def aniso_nn_Ng_and_k(particle: hard_particles.Particle, medium: plasma.plasma, t: float, dt: float):
    """
    Compute the radiation number distribution and sample an emission from it.

    Params:
        particle: hard_particles.Particle
            The particle to compute the radiation for.
        medium: plasma.plasma
            The surrounding plasma environment.
        dt: float
            Step size for the evolution in lab frame coordinates

    Returns:
        tuple: Ng (float), k (list)
        - Ng is the total integrated number of gluons expected in the macrostep.
        - k is the sampled kinematics (k_perp, phi, x) of gluon emissions.
    """
    #########################################
    # Gather particle and medium properties #
    #########################################
    if particle.isq:
        CR = 4 / 3
    elif particle.isg:
        CR = 3
    else:
        logging.error("Invalid particle ID for aniso_nn radiation module!")
        raise Exception
    p = particle.p3
    E = np.linalg.norm(p) # Feed massless energy, since using massless derivation
    point = particle.coords_milne
    temp = medium.temp(point).item()
    # mu = mu_DeBye(temp)
    u = np.array(
        [float(medium.x_vel(point).item()), float(medium.y_vel(point).item()), float(medium.z_vel(point).item())])
    uperp = np.linalg.norm(utilities.perp_vec(a=u, b=p))
    uz = np.linalg.norm(utilities.par_vec(a=u, b=p))

    return _direct_aniso_nn_Ng_and_k(E=E, temp=temp, uperp=uperp, uz=uz, t=t, dt=dt, CR=CR)


def aniso_nn(particle: hard_particles.Particle, plasma_object: plasma.plasma, dt: float):
    """
    Compute the radiation spectrum (radiation.py) for this particle in this macrostep.

    Perform a simplified Ogata thinning, assuming a constant rate between emissions (within this step).

    Then, sample the kinematics of the emitted particles from the distribution.

    Params:
        particle: hard_particles.Particle
            The particle to compute emissions for.
        plasma_object: plasma.plasma
            The surrounding plasma environment.
        dt: float
            Macrostep size for evolution in lab frame coordinates

    Returns:
        list: Emitted particle momenta for the macrostep.
    """
    # Check if we should compute the radiation at all
    point = particle.coords_milne
    temp = plasma_object.temp(point).item()
    if temp == np.nan:  # Cancel evolution if we exit the plasma space
        raise NoMedium()
    elif temp < config.jet.T_HRG:  # Cancel evolution if we exit the plasma phase
        raise HadronGas()

    # Storage array for emissions
    emission_momenta = []

    # Create a subdivision counter to march through this step, sampling the position of the next emission based on the
    # radiation rate. Exit when we either finish the step or the particle reaches our desired medium scale.
    t_0 = particle.t
    t_f = t_0 + dt
    t = t_0
    total_kz = 0
    particle_p_norm = np.linalg.norm(particle.p3)
    u = np.array([float(plasma_object.x_vel(point).item()), float(plasma_object.y_vel(point).item()),
                  float(plasma_object.z_vel(point).item())])
    boost = float((1.0 - np.dot(u, particle.p3) / particle_p_norm) / np.sqrt(1.0 - np.dot(u, u)))  # (p . u) / E
    E_left = np.sqrt(2.0) * mu_DeBye(T=temp) / boost  # What the parton keeps at least, as in radiation.kinematic_domain
    while particle_p_norm - total_kz > 2.0 * E_left:  # Enough for another emission
        # Compute radiation distribution from this macrostep, integrated number of expected gluons, and a sampled k
        # distribution returned in (k_perp, phi, x) in parton frame,
        t_since_em = t - particle.t_em
        Ng, k = aniso_nn_Ng_and_k(particle=particle, medium=plasma_object, t=t_since_em, dt=dt)
        # Ng, k = iso_an_Ng_and_k(particle=particle, medium=plasma_object, t=t_since_em, dtau=dtau)

        # If Ng invalid or zero, break
        if Ng == 0:  # No valid kinematics or rare case caused by net cancellation of positive and negative intensities
            break
        elif np.isnan(Ng):  # Reflects a numerical error
            logging.warning(f"NaN expected number of emissions: {Ng}")
            break
        elif Ng < 0.0:  # Negative intensities overwhelm the positive intensities... Poorly handled by quitting.
            """
            It is important to note that this case means something -- by quitting here we have included some
            "suppression" by simply not allowing an emission for the rest of this macrostep. However, we are throwing
            away the shape and magnitude of the suppression of the vacuum radiation.

            Negative values in the spectra are not treated well by layering them on top of a complete vacuum shower.
            """
            logging.warning(f"Negative expected number of emissions: {Ng}")
            break

        # Approximate radiation rate
        rate = Ng / dt
        # logging.debug(f"Ratio over analytic: {rate / (N_gluons(particle=particle, medium=plasma_object, dt=dt) / dt)}")

        # Survival probability style sample for next emission position -- no thinning for constant known rate
        t_to_emit = rng.exponential(1.0 / rate)
        next_t = t + t_to_emit

        # If the next emission lies outside this macro timestep, break and stop emitting in this step
        if next_t > t_f:
            break

        # The distribution is that of the energy at the start of the step: the parton may not have enough left
        if total_kz + np.linalg.norm(k) > particle_p_norm - E_left:
            break

        # Otherwise, accept the emission
        particle.t_em = next_t  # Set time of last emission to this emission time!
        logging.debug(f"Emitting gluon! Radiation frame momentum:")

        # If we rescale energies, do it!
        # Compute expected energy of emitted gluons
        logging.debug(f"k = {k} GeV")

        # Transform emission momentum to lab frame
        k = lf_emission_momentum(k=k, particle=particle, medium=plasma_object)
        logging.debug(f"Lab frame momentum:")
        logging.debug(f"k = {k} GeV")
        logging.debug(f"p = {particle.p3} GeV")

        # Append momenta to list for this step
        emission_momenta.append(k)
        total_kz += np.linalg.norm(k)

        # Step forward in time and reiterate
        t = next_t

    # Return all of the emissions for this macrostep
    return emission_momenta

#####################################################
# Formation-time ordered radiation: "tauf_aniso_nn" #
#####################################################
r"""
Shell accumulator for formation-time ordered sampling of the first-order-in-opacity spectrum.

Each parton carries the cumulative medium-induced spectrum since its birth (its production point, or the point where
it was itself emitted), binned in fixed shells of (k_perp, phi, omega). The binning lives in the parton's *birth frame*:
e_z is the parent's direction at birth, and (e_x, e_y) is a fixed transverse basis.

Every step, the spectrum (radiation.py) for this step [z, z + dz] (z = lab-frame distance since birth) is added to every
shell. At first order in opacity the cumulative spectrum is a sum over scattering centres along the path, so a
running sum is exact. The spectrum's phi is measured from the local u_perp. Its harmonics are evaluated directly at
phi_step = phi_fixed - psi, where psi is the angle of u_perp in the fixed basis, so no regridding is needed.

A shell (k_perp, omega) is released whenever the path since birth crosses a multiple of
    RELEASE_PHASE  * tau_f,      tau_f = 2 omega / k_perp^2.
At release, the probability the shell has accumulated since its last release is sampled, Poisson in the number of
gluons, and the shell is zeroed. It keeps accumulating afterwards. At leading log in q/k, the per-shell cumulative
bracket F(a) = a (1 + cos a) - 2 sin a gains exactly +4 pi between consecutive multiples of 2 pi. With
RELEASE_PHASE = 2 pi (the default), every released window is therefore non-negative at leading log. Windows of
length pi are not: they alternate in sign.

The release only decides THAT there is an emission. It is the earliest time at which the probability is well defined, not
the time of the emission. Every gluon is placed
    FSR_TAUF_C1 * tau_f after its window opened,      at t_birth + 2 pi (n - 1) tau_f + c_1 tau_f for window n,
on the parton's recorded path (ParentPath). c_1 is the same as in the seam with Pythia, so N_0 appears where the seam says
that it forms. A gluon can appear before the scattering that contributed to it: GLV contains emission before and after the
scattering, and their interference. This holds only within a window. Further away, the interference averages out.
Between the emission and the release, the parton is scattered and radiates with the momentum it had without the emission,
an error of order x.

Recoil. A medium-induced emission conserves the energy p . u in the fluid's rest frame, as the elastic scatterings do: the static
centres take up momentum, but no energy. There, the parent keeps E - omega and the direction of p - k, and the centres take up
    |q| = |p - k| - (E - omega)  ~  k_perp^2 / (2 x (1 - x) E)  =  1 / tau_f  up to a factor 1 / (1 - x),
the smallest momentum that keeps all partons on shell. This is the longitudinal transfer that GLV needs for an emission. See
medium_recoil. A vacuum emission (N_0) has no centres to take up anything. It conserves the three-momentum, and the energy of the
on-shell partons grows.

Emissions do NOT reset the clock. This is independent (Poisson) emission. The parent only recoils.

At medium exit (T < T_HRG, leaving the grid, or |eta_s| too large), every shell is flushed: its positive part is
released and its negative part is recorded. That negative residual is the coherent suppression of vacuum radiation
(the probability readjustment), which cannot be sampled. It is stored on the particle as `rad_neg_exit` for later
use, for example to reweight the vacuum shower.

Vacuum radiation (jet.tauf.VACUUM, claude_docs/tauf_vacuum_shower.md): each shell is also filled once, at birth, with the
leading-order vacuum spectrum N_0, inside the parton's inherited limits. N_0 + N_1 are released together when the first window
closes, so negative N_1 suppresses real vacuum radiation instead of being clipped.

Negative probability in any in-medium window is clipped and stored as `rad_neg_clipped`. It should stay small
compared with `rad_N_released`.
"""

_HBARC = 0.1973269804  # GeV fm


def _casimir(particle):
    if particle.isq:
        return 4 / 3
    elif particle.isg:
        return 3.0
    raise ValueError(f"No Casimir factor for pid {particle.id}")


def _rotation_between(a, b):
    """Minimal rotation matrix taking unit vector a onto unit vector b (Rodrigues)."""
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c < -1.0 + 1e-12:  # Antiparallel: rotate by pi about any axis perpendicular to a
        e1, _ = utilities.transverse_basis(a)
        return 2.0 * np.outer(e1, e1) - np.eye(3)
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + vx + vx @ vx / (1.0 + c)


def medium_recoil(p, k, u):
    """
    Momenta p, shape (..., 3), of a parton after the medium-induced emission of k, where the fluid has the velocity u. Conserves the
    energy in the rest frame of the fluid: the parton keeps E - omega and the direction of p - k there. Needs E > omega.
    """
    p_rest, k_rest = boost_momentum(p, u), boost_momentum(k, u)
    left = p_rest - k_rest
    E_left = np.linalg.norm(p_rest, axis=-1) - np.linalg.norm(k_rest)
    return boost_momentum((E_left / np.linalg.norm(left, axis=-1))[..., None] * left, -np.asarray(u, dtype=float))


class ParentPath:
    """
    Where a parton has been, and with which momentum, since the start of its shells. Emissions are placed on it after the
    fact. p[i] is the momentum held from the point x[i] = (t, x, y, z) on.
    """
    def __init__(self, particle):
        self.x = [np.asarray(particle.coords_cart, dtype=float)]
        self.p = [np.asarray(particle.p3, dtype=float)]

    def update(self, particle):
        """Add the parton's current state. Replaces the last momentum if the parton has not moved since."""
        x, p = np.asarray(particle.coords_cart, dtype=float), np.asarray(particle.p3, dtype=float)
        if x[0] > self.x[-1][0]:
            self.x.append(x)
            self.p.append(p)
        else:
            self.p[-1] = p

    def _index(self, t):
        return max(bisect.bisect_right(self.x, t, key=lambda x: x[0]) - 1, 0)

    def at(self, t):
        """Position and momentum at time t. Later than the last point: straight on."""
        i = self._index(t)
        x, p = self.x[i], self.p[i]
        if i + 1 < len(self.x):
            return x + (t - x[0]) / (self.x[i + 1][0] - x[0]) * (self.x[i + 1] - x), p
        return x + (t - x[0]) * np.concatenate([[1.0], p / np.linalg.norm(p)]), p

    def momenta_since(self, t):
        """All momenta held from time t on, shape (n, 3). The last one is the current one."""
        return np.array(self.p[self._index(t):])

    def recoil(self, t, change):
        """Replace the momenta p from time t on by change(p), and in any case the current one. Positions are kept, an error of order x."""
        i = self._index(t)
        if i + 1 < len(self.x) and t > self.x[i][0]:
            self.x.insert(i + 1, self.at(t)[0])
            self.p.insert(i + 1, self.p[i])
            i += 1
        self.p[i:] = list(change(np.array(self.p[i:])))


class ShellAccumulator:
    """
    Cumulative first-order-in-opacity radiation spectrum of a single parton, binned in fixed
    (k_perp, phi, omega) shells in the parton's birth frame. See the block comment above.

    Arrays are ordered (k_perp, phi, omega), matching the spectrum's (k_perp, phi, x) layout.
    `counts` holds the expected (signed) number of gluons per cell accumulated since that shell's last release.
    """

    def __init__(self, particle, rng=None, n_kperp=None, n_phi=None, n_omega=None,
                 release_phase=None, mu_floor=None, frame=None, vacuum=False, tau0=None):
        s = config.jet.tauf
        self.n_kperp = int(n_kperp if n_kperp is not None else s.N_KPERP)
        self.n_phi = int(n_phi if n_phi is not None else s.N_PHI)
        self.n_omega = int(n_omega if n_omega is not None else s.N_OMEGA)
        self.release_phase = float(release_phase if release_phase is not None else s.RELEASE_PHASE)
        mu_floor = float(mu_floor if mu_floor is not None else s.MU_FLOOR)
        self.frame = str(frame if frame is not None else s.FRAME)
        if self.frame not in ("birth", "current"):
            raise ValueError(f"Unknown tauf FRAME '{self.frame}'. Use 'birth' or 'current'.")
        self.rng = rng if rng is not None else utilities.rng

        # Birth frame
        p = np.asarray(particle.p3, dtype=float)
        E = float(np.linalg.norm(p))
        self.t_birth = float(particle.t_em)  # equals t_0 unless something reset it before evolution
        self.E_birth = E
        self.e_z = p / E
        self.e_x, self.e_y = utilities.transverse_basis(self.e_z)
        self.sin_theta = max(float(np.hypot(self.e_z[0], self.e_z[1])), 1e-6)  # p_T / E

        # g -> g g: the two gluons are identical, and the parton that goes on as the emitter is by definition the harder one. So the
        # emitted gluon has x < 1/2, in N_0 and N_1 alike. See claude_docs/tauf_vacuum_shower.md, section 3.
        self.is_gluon = bool(particle.isg)
        self.x_end = 0.5 if self.is_gluon else 1.0

        # Fixed shell grid. omega is the lab-frame gluon energy, so parent recoil never moves a shell.
        w_lo = np.sqrt(2.0) * mu_floor
        w_hi = max(E, 1.001 * w_lo)
        self.w_edges = np.geomspace(w_lo, w_hi, self.n_omega + 1)
        self.w = np.sqrt(self.w_edges[:-1] * self.w_edges[1:])
        self.dw = np.diff(self.w_edges)

        k_lo = mu_floor
        k_hi = max(E / 2.0, 1.001 * k_lo)
        self.k_edges = np.geomspace(k_lo, k_hi, self.n_kperp + 1)
        self.k = np.sqrt(self.k_edges[:-1] * self.k_edges[1:])
        self.kdk = 0.5 * np.diff(self.k_edges ** 2)  # integral of k dk over each k_perp bin

        # k_perp sub-slices: each shell's density is evaluated at the k^2-midpoint of N_KSUB equal slices in k^2, and
        # each slice carries its own exactly allowed volume. This resolves the hard edges k > mu and k < kmax(x),
        # where the spectrum is largest, without changing the shell grid.
        self.n_ksub = int(getattr(s, 'N_KSUB', 3))
        k2e = self.k_edges ** 2
        self.ks_edges = (k2e[:-1, None] + np.diff(k2e)[:, None] * np.linspace(0.0, 1.0, self.n_ksub + 1)[None, :])
        self.ks_edges = np.sqrt(self.ks_edges)  # (n_kperp, n_ksub + 1) slice edges in k_perp
        self.ks2_lo, self.ks2_hi = self.ks_edges[:, :-1] ** 2, self.ks_edges[:, 1:] ** 2
        self.ks = np.sqrt(0.5 * (self.ks2_lo + self.ks2_hi))  # (n_kperp, n_ksub)

        # omega sub-slices over the allowed part of each shell (density and allowed k_perp fraction per sub-slice)
        self.n_wsub = int(getattr(s, 'N_WSUB', 2))

        self.phi_edges = np.linspace(0.0, 2.0 * np.pi, self.n_phi + 1)
        self.phi = 0.5 * (self.phi_edges[:-1] + self.phi_edges[1:])
        self.dphi = 2.0 * np.pi / self.n_phi

        # Formation time (fm) and release window of every (k_perp, omega) shell
        self.tauf = 2.0 * self.w[None, :] / (self.k[:, None] ** 2) * _HBARC
        self.window = self.release_phase * self.tauf
        # The shells start with the medium, not at birth: windows that closed before are over
        self.path = ParentPath(particle)
        self.opened = np.floor((particle.t - self.t_birth) / self.window) * self.window  # when the current window opened
        self.next_release = self.opened + self.window
        self.c1 = config.jet.pythia.FSR_TAUF_C1

        self.counts = np.zeros((self.n_kperp, self.n_phi, self.n_omega))
        self.last_mu = np.nan
        self.flow = []          # (time, velocity of the fluid) at the start of every step in the medium
        self.max_boost = 0.0    # largest (p . u) / E so far: the widest kinematic window that has filled the shells

        # Diagnostics
        self.N_released = 0.0   # expected number released (positive part) in medium
        self.N_exit = 0.0       # expected number released (positive part) at medium exit
        self.neg_clipped = 0.0  # |negative part| of in-medium released windows (should be small)
        self.neg_exit = 0.0     # |negative part| left at exit: coherent suppression of vacuum radiation
        self.n_kin_lost = 0     # sampled gluons rejected by kinematics at release
        self.turn_angle = 0.0   # max angle between current parent direction and birth axis (rad)

        self.split = False      # True once the parton has ended in g -> q qbar (vacuum radiation only)
        self.vacuum = bool(vacuum)
        if self.vacuum:
            self._fill_vacuum(particle, tau0)

    ####################
    # Vacuum radiation #
    ####################
    def _fill_vacuum(self, particle, tau0):
        """
        Put the expected number of vacuum branchings N_0 into every (k_perp, omega) shell, once, at birth.
        tau0 [fm]: emissions that form before this proper time were already made by Pythia.
        """
        s = config.jet.tauf
        self.kt_min = float(s.N0_KT_MIN)
        if self.kt_min < vacuum_shower.KT_FLOOR:
            raise ValueError(f"N0_KT_MIN must be at least {vacuum_shower.KT_FLOOR} GeV.")
        self.kappa = float(s.N0_KAPPA)
        self.tau0 = float(tau0) if tau0 is not None else 0.0
        self.birth = (particle.t_0, particle.x_0, particle.y_0, particle.z_0)
        self.pid = int(particle.id)
        self.angular_ordering = bool(s.N0_ANGULAR_ORDERING)

        # Limits at birth. The virtuality ceiling may be lowered later by the parton's own releases (particle.q2_max).
        self.kt_max, self.q2_birth = float(particle.kt_max), float(particle.q2_max)
        self.theta_max = float(np.arccos(np.clip(1.0 - particle.xi_max, -1.0, 1.0)))

        # Channels: gluon emission, and g -> q qbar for each flavour
        pairs = self.is_gluon and s.N0_GTOQQ
        self.channels = [("g", 21)] + ([("qq", f) for f in vacuum_shower.FLAVOURS] if pairs else [])
        E, q2, ao = self.E_birth, self.q2_birth, self.angular_ordering
        self.n0 = self._fill(E, q2, ao)  # (channel, k_perp, omega)

        # What the limits removed
        no_ao = self._fill(E, q2, False) if ao else self.n0
        free = self._fill(E, None, False) if np.isfinite(q2) or np.isfinite(self.kt_max) else no_ao
        self.n0_filled = float(self.n0.sum())
        self.n0_removed_ao = float(no_ao.sum()) - self.n0_filled
        self.n0_removed_ceiling = float(free.sum() - no_ao.sum())
        self.emptied = (free.sum(axis=0) > 0.0) & (self.n0.sum(axis=0) == 0.0)

        self.neg_ceiling = 0.0      # |negative N_1| clipped in shells that the limits emptied of N_0
        self.n_ceil_cont = 0        # emissions cut off by the ceiling from this parton's own releases

    def _fill(self, E, q2_max, angular_ordering):
        """vacuum_counts for every channel. d and u quarks have the same mass, so they share one evaluation."""
        done = {}
        for channel, flavour in self.channels:
            key = (channel, vacuum_shower.MASSES[flavour])
            if key not in done:
                done[key] = self.vacuum_counts(E, channel, flavour, q2_max, angular_ordering)
        return np.array([done[c, vacuum_shower.MASSES[f]] for c, f in self.channels])

    def vacuum_kt2_max(self, omega, E, channel, flavour, q2_max, angular_ordering):
        """
        Upper limit on k_perp^2 for vacuum radiation at gluon (or quark) energy omega off a parton with energy E: the
        smallest of the kinematic edge, the Pythia scale and virtuality ceiling, angular ordering, and the seam.
        q2_max=None drops the Pythia scale and the ceiling. Negative or zero where nothing is allowed.

        The kinematic edge k_perp < min(x, 1 - x) E keeps emissions in the parton's forward hemisphere, which depends on the
        frame. It is taken in the frame where the parton has rapidity 0: E -> p_T. N_0 is then the same at every rapidity.
        """
        x = omega / E
        _, _, _, k2, ok = kinematic_domain(x, E * self.sin_theta, self.kt_min, u_perp=0.0)
        k2 = np.where(ok, k2, 0.0)
        if q2_max is not None:
            k2 = np.minimum(np.minimum(k2, self.kt_max ** 2), x * (1.0 - x) * q2_max)
        if angular_ordering:
            k2 = np.minimum(k2, (x * (1.0 - x) * E * self.theta_max) ** 2)
        m_b, m_c = self.channel_masses(channel, flavour)
        return np.minimum(k2, formation.seam_kt2_max(omega, E, self.e_z[2], self.birth, self.tau0, self.c1, m_b, m_c))

    def channel_masses(self, channel, flavour):
        """Masses of the daughter with energy omega and of the other one, as in the seam."""
        mass = vacuum_shower.MASSES
        return (0.0, mass.get(abs(self.pid), 0.0)) if channel == "g" else (mass[flavour], mass[flavour])

    def vacuum_kt2_min(self, omega, E, channel, flavour):
        """Infrared cutoff, plus the quark pair's mass threshold k_perp^2 / (x (1 - x)) > 4 m^2, as in Pythia."""
        k2 = np.full(np.shape(omega), self.kt_min ** 2)
        if channel == "qq":
            x = omega / E
            k2 = np.maximum(k2, 4.0 * vacuum_shower.MASSES[flavour] ** 2 * x * (1.0 - x))
        return k2

    def vacuum_omega_range(self, E, channel):
        """Allowed range of omega: the GLV kinematic window at rapidity 0 (see vacuum_kt2_max), up to x_end = 1/2 for g -> g g."""
        w_min = np.sqrt(2.0) * self.kt_min / self.sin_theta
        return w_min, (self.x_end * E if channel == "g" and self.is_gluon else E - w_min)

    def vacuum_counts(self, E, channel, flavour, q2_max, angular_ordering, n_nodes=8):
        """
        Expected number of vacuum branchings in every (k_perp, omega) shell. The k_perp integral, including its limits, is
        exact (integrated running coupling); the omega integral uses n_nodes points over the allowed part of each shell.
        """
        out = np.zeros((self.n_kperp, self.n_omega))
        w_min, w_max = self.vacuum_omega_range(E, channel)
        lo, hi = np.maximum(self.w_edges[:-1], w_min), np.minimum(self.w_edges[1:], w_max)
        cols = np.nonzero(hi > lo)[0]
        if cols.size == 0:
            return out
        dl = np.log(hi[cols] / lo[cols]) / n_nodes
        omega = np.exp(np.log(lo[cols])[:, None] + dl[:, None] * (np.arange(n_nodes) + 0.5))  # (col, node)
        k2_hi = np.minimum(self.k_edges[1:, None, None] ** 2,
                           self.vacuum_kt2_max(omega, E, channel, flavour, q2_max, angular_ordering))
        k2_lo = np.maximum(self.k_edges[:-1, None, None] ** 2, self.vacuum_kt2_min(omega, E, channel, flavour))
        integral = np.where(k2_hi > k2_lo, vacuum_shower.alpha_s_integral(np.maximum(k2_hi, k2_lo))
                            - vacuum_shower.alpha_s_integral(k2_lo), 0.0)
        kernel = vacuum_shower.x_kernel(omega / E, self.is_gluon, channel)
        out[:, cols] = (kernel * integral).sum(axis=2) * dl / (2.0 * np.pi)
        return out

    def vacuum_allowed(self, omega, kperp, E, channel, flavour, q2_max):
        """Whether a vacuum branching (omega, k_perp) lies inside the region allowed for energy E and ceiling q2_max."""
        w_min, w_max = self.vacuum_omega_range(E, channel)
        if not w_min < omega < w_max:
            return False
        return bool(self.vacuum_kt2_min(omega, E, channel, flavour) < kperp ** 2
                    < self.vacuum_kt2_max(omega, E, channel, flavour, q2_max, self.angular_ordering))

    def sample_vacuum(self, ik, iw, channel, flavour):
        """Draw (omega, k_perp) from the vacuum spectrum that was filled into shell (ik, iw) at birth."""
        E, q2_max = self.E_birth, self.q2_birth
        w_min, w_max = self.vacuum_omega_range(E, channel)
        w_lo, w_hi = max(self.w_edges[iw], w_min), min(self.w_edges[iw + 1], w_max)
        k_lo, k_hi = max(self.k_edges[ik], self.kt_min), min(self.k_edges[ik + 1], 0.5 * E, 0.5 * np.sqrt(q2_max))
        if w_hi <= w_lo or k_hi <= k_lo:
            return None
        bound = vacuum_shower.x_kernel_bound(self.is_gluon, channel) * vacuum_shower.alpha_s(k_lo ** 2)
        for n in (32, 512, 4096, 65536):  # Nearly all shells succeed in the first batch
            omega = np.exp(self.rng.uniform(np.log(w_lo), np.log(w_hi), n))
            k2 = np.exp(2.0 * self.rng.uniform(np.log(k_lo), np.log(k_hi), n))
            density = vacuum_shower.x_kernel(omega / E, self.is_gluon, channel) * vacuum_shower.alpha_s(k2)
            ok = ((self.rng.random(n) * bound < density)
                  & (k2 < self.vacuum_kt2_max(omega, E, channel, flavour, q2_max, self.angular_ordering))
                  & (k2 > self.vacuum_kt2_min(omega, E, channel, flavour)))
            if ok.any():
                i = int(np.argmax(ok))
                return float(omega[i]), float(np.sqrt(k2[i]))
        return None

    def cell_rule(self, E, E_rest, mu):
        """
        Quadrature rule that maps the spectrum to expected counts per shell for one step.

        Each shell is split into N_KSUB slices in k_perp^2 and N_WSUB slices in log(omega), the latter spanning
        only the allowed omega range of the shell (x_min < x < x_max, at the energy E_rest in the fluid's rest frame, and x < x_end).
        The density is evaluated at each slice midpoint and multiplied by the slice volume and by the exactly
        allowed k_perp^2 fraction mu^2 < k^2 < min(kmax^2(x, E_rest), (x p_T)^2), averaged over 4 nodes in the omega
        slice. This resolves the hard kinematic edges, where the spectrum is largest. k < x p_T keeps the gluon on shell in
        the frame where the parton has rapidity 0, and therefore also in the lab.

        Returns (cols, x_eval, weight):
            cols    omega shells with a non-empty allowed range, (n_cols,)
            x_eval  x values for the spectrum, (n_cols * n_wsub,), ordered (col, wslice)
            weight  (n_k, n_ksub, n_cols * n_wsub) -- multiply dN/(dx d^2k) by this, sum over the
                    k_perp slices and the omega slices of each column, and by dphi per phi bin
        """
        x_min, x_max, _, _, valid = kinematic_domain(0.5, E_rest, mu, u_perp=0.0)
        if not bool(valid):
            return np.array([], dtype=int), np.array([]), np.zeros((self.n_kperp, self.n_ksub, 0))
        lo = np.maximum(self.w_edges[:-1], float(x_min) * E)
        hi = np.minimum(self.w_edges[1:], min(float(x_max), self.x_end) * E)
        cols = np.nonzero(hi > lo)[0]
        if cols.size == 0:
            return cols, np.array([]), np.zeros((self.n_kperp, self.n_ksub, 0))

        # omega slices (log-uniform) over the allowed range of each column
        nw = self.n_wsub
        llo, lhi = np.log(lo[cols]), np.log(hi[cols])
        edges = np.exp(llo[:, None] + (lhi - llo)[:, None] * np.linspace(0.0, 1.0, nw + 1)[None, :])  # (n_cols, nw+1)
        w_mid = np.sqrt(edges[:, :-1] * edges[:, 1:])  # (n_cols, nw)
        dw = np.diff(edges, axis=1)  # (n_cols, nw)

        # allowed k^2 fraction of each k slice, averaged over 4 log-nodes inside each omega slice
        f4 = (np.arange(4) + 0.5) / 4
        le = np.log(edges)
        w_nodes = np.exp(le[None, :, :-1] + np.diff(le, axis=1)[None, :, :] * f4[:, None, None])  # (4, n_cols, nw)
        _, _, _, kmax2, ok = kinematic_domain(w_nodes / E, E_rest, mu, u_perp=0.0)
        k2_hi_allowed = np.where(ok, np.minimum(kmax2, (w_nodes * self.sin_theta) ** 2), -np.inf)  # (4, n_cols, nw)
        lo2 = np.maximum(self.ks2_lo, mu ** 2)[:, :, None, None]
        hi2 = np.minimum(self.ks2_hi[:, :, None, None], k2_hi_allowed[:, None, None, :, :])
        frac = np.maximum(hi2 - lo2, 0.0).mean(axis=0) / (self.ks2_hi - self.ks2_lo)[:, :, None, None]
        # (n_k, n_ksub, n_cols, nw)

        weight = frac * (self.kdk / self.n_ksub)[:, None, None, None] * (dw / E)[None, None, :, :]
        return cols, (w_mid / E).ravel(), weight.reshape(self.n_kperp, self.n_ksub, cols.size * nw)

    ##############
    # Accumulate #
    ##############
    def accumulate(self, particle, medium, dt):
        """Add this step's spectrum [z, z + dt] to every shell. Call BEFORE propagating the particle."""
        point = particle.coords_milne
        temp = medium.temp(point).item()
        if np.isnan(temp):
            raise NoMedium()
        if temp < config.jet.T_HRG:
            raise HadronGas()
        mu = mu_DeBye(T=temp)
        self.last_mu = mu

        p = np.asarray(particle.p3, dtype=float)
        E = float(np.linalg.norm(p))
        p_hat = p / E
        self.turn_angle = max(self.turn_angle, float(np.arccos(np.clip(np.dot(p_hat, self.e_z), -1.0, 1.0))))

        u = np.array([float(medium.x_vel(point).item()), float(medium.y_vel(point).item()),
                      float(medium.z_vel(point).item())])
        self.flow.append((particle.t, u))
        u_perp_vec = perp_vec(a=u, b=p)
        uperp = float(np.linalg.norm(u_perp_vec))
        uz = float(np.dot(u, p_hat))  # signed: flow along (+) or against (-) the parton

        # Angle of u_perp in the fixed birth-frame basis. The spectrum's phi = 0 points along u_perp.
        psi = float(np.arctan2(np.dot(u_perp_vec, self.e_y), np.dot(u_perp_vec, self.e_x))) if uperp > 0.0 else 0.0

        # Kinematic window at the parton's energy in the fluid's rest frame, as in radiation.py
        boost = rest_frame_boost(uperp, uz)
        self.max_boost = max(self.max_boost, boost)
        cols, x_eval, weight = self.cell_rule(E, boost * E, mu)
        if cols.size == 0:
            return

        dist = aniso_rad_dist(E=E, temp=temp, t=particle.t - self.t_birth, uperp=uperp, uz=uz,
                              x_values=x_eval, k_perp_values=self.ks.ravel(), phi_values=self.phi - psi,
                              dt=dt, CR=_casimir(particle))  # dN/(dx d^2k) over this step, (k, phi, x)

        # Expected number per shell: sum over k_perp and omega sub-slices of density x slice weight, times dphi
        dist = dist.reshape(self.n_kperp, self.n_ksub, self.n_phi, x_eval.size)
        binned = (dist * weight[:, :, None, :]).sum(axis=1).reshape(self.n_kperp, self.n_phi, cols.size, self.n_wsub)
        self.counts[:, :, cols] += sum(binned[..., i] for i in range(self.n_wsub)) * self.dphi

    ###########
    # Release #
    ###########
    def release_due(self, particle):
        """Release every shell whose window closed by the particle's current time. Call AFTER propagating."""
        self.path.update(particle)
        L = particle.t - self.t_birth
        due = L >= self.next_release
        if not due.any():
            return []
        released = self._release(due, particle, at_exit=False)
        self.opened[due] = np.floor(L / self.window[due]) * self.window[due]
        self.next_release[due] = self.opened[due] + self.window[due]
        return released

    def release_all(self, particle):
        """Flush every shell at medium exit."""
        return self._release(np.ones((self.n_kperp, self.n_omega), dtype=bool), particle, at_exit=True)

    def _emission_time(self, ik, iw, point=None, channel="g", flavour=21):
        """
        Time [fm] at which an emission from the current window of shell (ik, iw) appears: c_1 tau_f after the window opened.

        point = (omega, k_perp) of a vacuum emission: c_1 tau_f is then the formation time of the seam with Pythia, from the
        same function, so that everything from N_0 appears after tau_0. Medium-induced emissions use the tau_f of the shell,
        like the window itself. They never appear before the shells start: that region belongs to Pythia.
        """
        if point is None:
            wait = self.c1 * self.tauf[ik, iw] * max(1.0 - self.w[iw] / self.E_birth, 1e-3)
        else:
            (omega, kperp), E = point, self.E_birth
            kz = np.sqrt(omega ** 2 - kperp ** 2)
            m_b, m_c = self.channel_masses(channel, flavour)
            b = (np.sqrt(omega ** 2 + m_b ** 2), kperp, 0.0, kz)
            c = (np.sqrt((E - kz) ** 2 + kperp ** 2 + m_c ** 2), -kperp, 0.0, E - kz)
            wait = formation.formation_point((0.0, 0.0, 0.0, 0.0), b, c, self.c1)[0]
        return max(float(self.t_birth + self.opened[ik, iw] + wait), float(self.path.x[0][0]))

    def _sample_medium(self, ik, iphi, iw, E_now, mu):
        """
        Sample (omega, phi, k_perp) within a shell of the medium-induced spectrum: log-uniform in omega, then uniform in
        k_perp^2 (d^2k measure) over the part of the shell's k_perp range that is kinematically allowed at this omega,
        uniform in phi. E_now: parent energy after earlier recoils. Returns None if nothing is allowed. The kinematic limits
        leave the parent at least sqrt(2) mu in the fluid's rest frame, and a gluon at least half of its energy.
        """
        E_rest = E_now * (self.max_boost if self.max_boost > 0.0 else 1.0)
        x_lo, x_hi, _, _, ok_E = kinematic_domain(0.5, E_rest, mu, u_perp=0.0)
        w_lo = max(self.w_edges[iw], float(x_lo) * E_now)
        w_hi = min(self.w_edges[iw + 1], min(float(x_hi), self.x_end) * E_now)
        if (not bool(ok_E)) or w_hi <= w_lo:
            return None
        omega = float(np.exp(self.rng.uniform(np.log(w_lo), np.log(w_hi))))
        phi = float(self.rng.uniform(self.phi_edges[iphi], self.phi_edges[iphi + 1]))
        _, _, kperp_min, kperp_max_sq, ok = kinematic_domain(omega / E_now, E_rest, mu, u_perp=0.0)
        k2_lo = max(self.k_edges[ik] ** 2, float(kperp_min) ** 2)
        k2_hi = min(self.k_edges[ik + 1] ** 2, float(kperp_max_sq), (omega * self.sin_theta) ** 2)
        if (not ok) or k2_hi <= k2_lo:
            return None
        return omega, phi, float(np.sqrt(self.rng.uniform(k2_lo, k2_hi)))

    def _flow_at(self, t):
        """Velocity of the fluid where the parton was at time t, or the nearest one that it has seen."""
        if not self.flow:
            return np.zeros(3)
        return self.flow[max(bisect.bisect_right(self.flow, t, key=lambda f: f[0]) - 1, 0)][1]

    def _can_afford(self, t, k, u, mu):
        """
        Whether a medium-induced emission of k at time t leaves the parton sqrt(2) mu in the fluid's rest frame, then and at all
        later times up to now. _sample_medium has the same limit, but it neglects the angles between p, k and u.
        """
        p_dot_u = lambda p: np.linalg.norm(p, axis=-1) - p @ u
        left = (p_dot_u(self.path.momenta_since(t)) - p_dot_u(k)) / np.sqrt(1.0 - u @ u)
        return bool(left.min() >= np.sqrt(2.0) * mu * (1.0 - 1e-9))

    def _recoil(self, particle, t, change):
        """Apply a recoil at time t to the history of the parton, and to the parton itself. Not with jet.tauf.RECOIL False."""
        if not config.jet.tauf.RECOIL:
            return
        self.path.recoil(t, change)
        particle.px, particle.py, particle.pz = (float(v) for v in self.path.p[-1])

    def _release(self, mask2d, particle, at_exit):
        """
        Release the given shells and apply the recoils to the particle. Returns a list of dicts with the gluons' momentum "k" and
        position "x" = (t, x, y, z). With vacuum radiation, see _release_vacuum.
        """
        self.path.update(particle)
        if self.vacuum:
            return self._release_vacuum(mask2d, particle, at_exit)
        mask3d = np.broadcast_to(mask2d[:, None, :], self.counts.shape)
        block = np.where(mask3d, self.counts, 0.0)
        self.counts = np.where(mask3d, 0.0, self.counts)

        pos = np.clip(block, 0.0, None)
        N = float(pos.sum())
        neg = float(-np.clip(block, None, 0.0).sum())
        if at_exit:
            self.N_exit += N
            self.neg_exit += neg
        else:
            self.N_released += N
            self.neg_clipped += neg

        if N <= 0.0:
            return []
        n = int(self.rng.poisson(N))
        if n == 0:
            return []

        idx = self.rng.choice(pos.size, size=n, p=(pos / N).ravel())
        ik, iphi, iw = np.unravel_index(idx, pos.shape)

        mu = self.last_mu if np.isfinite(self.last_mu) else mu_DeBye(T=config.jet.T_HRG)

        emissions = []
        for a, b, c in zip(ik, iphi, iw):
            drawn = self._sample_medium(a, b, c, float(np.linalg.norm(particle.p3)), mu)
            if drawn is None:
                self.n_kin_lost += 1
                continue
            omega, phi, kperp = drawn

            kz = np.sqrt(omega ** 2 - kperp ** 2)
            k = kperp * np.cos(phi) * self.e_x + kperp * np.sin(phi) * self.e_y + kz * self.e_z
            t_em = self._emission_time(a, c)
            x_em, p_em = self.path.at(t_em)
            if self.frame == "current":
                k = _rotation_between(self.e_z, p_em / np.linalg.norm(p_em)) @ k
            u = self._flow_at(t_em)
            if not self._can_afford(t_em, k, u, mu):
                self.n_kin_lost += 1
                continue
            self._recoil(particle, t_em, lambda q: medium_recoil(q, k, u))
            emissions.append({"k": np.asarray(k, dtype=float), "x": x_em})

        return emissions

    def _release_vacuum(self, mask2d, particle, at_exit):
        """
        Release N_0 + N_1 from the given shells, in order of emission time: every emission changes the kinematics and the
        ceiling of the next one. N_0 conserves the three-momentum, N_1 the energy in the fluid's rest frame.

        Each branching uses the parton's momentum at the time of the emission. The momentum between then and now is corrected
        for the recoil (self.path). A g -> q qbar ends the parton in the past: the caller has to drop what it emitted later.

        Returns a list of dicts: "k" (3-momentum), "x" (position), "id", "first" (first of the two quarks of a
        splitting), "vacuum" (drawn from N_0), and the new parton's limits "q2_max" and "xi_max".
        """
        n1 = np.where(mask2d[:, None, :], self.counts, 0.0)
        n0 = np.where(mask2d[None, :, :], self.n0, 0.0)
        self.counts = np.where(mask2d[:, None, :], 0.0, self.counts)
        self.n0 = np.where(mask2d[None, :, :], 0.0, self.n0)

        # Gluon channel: the two spectra interfere, so only their sum has to be positive
        total = n1 + n0[0][:, None, :] / self.n_phi
        pos, neg = np.clip(total, 0.0, None), -np.clip(total, None, 0.0)
        neg_ceiling = float(neg.sum(axis=1)[self.emptied].sum())
        self.neg_ceiling += neg_ceiling
        if at_exit:
            self.N_exit += float(pos.sum())
            self.neg_exit += float(neg.sum()) - neg_ceiling
        else:
            self.N_released += float(pos.sum())
            self.neg_clipped += float(neg.sum()) - neg_ceiling

        # Draw the emissions: (emission time, ik, iphi, iw, channel index, (omega, k_perp) or None if medium-induced).
        # sample_vacuum fails only in shells with a vanishing allowed sliver; that emission is lost.
        draws = []
        n = int(self.rng.poisson(pos.sum()))
        if n:
            idx = self.rng.choice(pos.size, size=n, p=(pos / pos.sum()).ravel())
            for ik, iphi, iw in zip(*np.unravel_index(idx, pos.shape)):
                a, b = n0[0, ik, iw] / self.n_phi, max(n1[ik, iphi, iw], 0.0)
                from_vacuum = self.rng.random() * (a + b) < a
                point = self.sample_vacuum(ik, iw, *self.channels[0]) if from_vacuum else None
                if from_vacuum and point is None:
                    self.n_kin_lost += 1
                    continue
                draws.append((self._emission_time(ik, iw, point), ik, iphi, iw, 0, point))
        qq = n0[1:]
        n = int(self.rng.poisson(qq.sum())) if qq.size else 0
        if n:
            idx = self.rng.choice(qq.size, size=n, p=(qq / qq.sum()).ravel())
            for ic, ik, iw in zip(*np.unravel_index(idx, qq.shape)):
                point = self.sample_vacuum(ik, iw, *self.channels[ic + 1])
                if point is None:
                    self.n_kin_lost += 1
                    continue
                t_em = self._emission_time(ik, iw, point, *self.channels[ic + 1])
                draws.append((t_em, ik, int(self.rng.integers(self.n_phi)), iw, ic + 1, point))
        draws.sort(key=lambda d: d[0])

        mu = self.last_mu if np.isfinite(self.last_mu) else mu_DeBye(T=config.jet.T_HRG)
        emissions = []
        for t_em, ik, iphi, iw, ic, point in draws:
            x_em, p = self.path.at(t_em)
            E = float(np.linalg.norm(p))
            channel, flavour = self.channels[ic]
            from_vacuum = point is not None
            # The parton has to be able to afford the emission when it happens, and still now, after what was released
            # before. A parton that ends at t_em has no "now".
            energies = [E] if channel == "qq" else [E, float(np.linalg.norm(particle.p3))]
            if from_vacuum:
                # The number of emissions was set by the region allowed at birth. Where recoil or the parton's own
                # releases have closed part of it since, that part of the number has to go too.
                def allowed(q2_max):
                    return all(self.vacuum_allowed(*point, e, channel, flavour, q2_max) for e in energies)
                if not allowed(min(self.q2_birth, particle.q2_max)):
                    if allowed(self.q2_birth):
                        self.n_ceil_cont += 1
                    else:
                        self.n_kin_lost += 1
                    continue
                drawn = (point[0], self.rng.uniform(self.phi_edges[iphi], self.phi_edges[iphi + 1]), point[1])
            else:
                drawn = self._sample_medium(ik, iphi, iw, min(energies), mu)
                if drawn is None:
                    self.n_kin_lost += 1
                    continue
            omega, phi, kperp = drawn
            k = kperp * np.cos(phi) * self.e_x + kperp * np.sin(phi) * self.e_y + np.sqrt(omega ** 2 - kperp ** 2) * self.e_z
            # N_0 is always emitted around the parent's direction at the emission: its k_perp sets the virtuality of the
            # branching, which an axis from before the last recoil would spoil.
            if from_vacuum or self.frame == "current":
                k = _rotation_between(self.e_z, p / E) @ k

            if from_vacuum:
                recoil = lambda q: q - k
            else:
                u = self._flow_at(t_em)
                if not self._can_afford(t_em, k, u, mu):
                    self.n_kin_lost += 1
                    continue
                recoil = lambda q: medium_recoil(q, k, u)

            # Limits from the invariant mass of the released pair (massless, on-shell daughters)
            rest = recoil(p)
            E_rest = float(np.linalg.norm(rest))
            q2_split = max(2.0 * (omega * E_rest - float(np.dot(k, rest))), 0.0)
            xi_split = 1.0 - float(np.dot(k, rest)) / max(omega * E_rest, 1e-12)
            z = omega / E
            new = {"k": k, "x": x_em, "id": flavour, "first": True, "vacuum": bool(from_vacuum),
                   "q2_max": self.kappa * z * q2_split, "xi_max": xi_split}
            emissions.append(new)
            if channel == "qq":  # The gluon ends here, with whatever it had left in its shells
                emissions.append(dict(new, k=rest, id=-flavour, first=False, q2_max=self.kappa * (1.0 - z) * q2_split))
                self.split = True
                break
            particle.q2_max = min(particle.q2_max, self.kappa * (1.0 - z) * q2_split)  # xi_max stays, see the docs
            self._recoil(particle, t_em, recoil)
        return emissions

    def finalize(self, particle, discarded=False):
        """Write diagnostics to the particle. If discarded (thermalized, or ended in g -> q qbar), remaining positive probability is lost."""
        if discarded:
            left = self.counts + self.n0[0][:, None, :] / self.n_phi if self.vacuum else self.counts
            particle.rad_N_discarded = float(np.clip(left, 0.0, None).sum())
        particle.rad_N_released = float(self.N_released)
        particle.rad_N_exit = float(self.N_exit)
        particle.rad_neg_clipped = float(self.neg_clipped)
        particle.rad_neg_exit = float(self.neg_exit)
        particle.rad_n_kin_lost = int(self.n_kin_lost)
        particle.rad_turn_angle = float(self.turn_angle)
        if self.vacuum:
            particle.rad_n0_filled = float(self.n0_filled)
            particle.rad_n0_removed_ceiling = float(self.n0_removed_ceiling)
            particle.rad_n0_removed_ao = float(self.n0_removed_ao)
            particle.rad_ceil_cont_active = int(self.n_ceil_cont)
            particle.rad_neg_ceiling = float(self.neg_ceiling)
