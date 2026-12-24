import numpy as np

import config
import hard_particles
import plasma
import coupling
import utilities
import bisect
import logging
from functools import lru_cache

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
def mu_DeBye(T):
    """
    mu = g T sqrt(1 + N_f / 6), with g^2 = 4 pi alpha_s at the scale 2 pi T, at most ALPHA_MAX (coupling.debye). For ALPHA_MAX = 0.27 it is ALPHA_MAX up to
    T = 0.75 GeV. For large ALPHA_MAX the temperature limits it: else more coupling would mean more screening, and in the end less energy loss.
    """
    Nf = 2  # Number of light quark flavors
    return np.sqrt(4 * np.pi * coupling.debye(T) * (1 + Nf / 6)) * T


# Function to return total cross section at a particular point for parton and *gluon* in medium
# Total GW cross section, as per Sievert, Yoon, et. al.
# https://inspirehep.net/literature/1725162
def sigma(temp, hard_pid=21, soft_pid=21):
    """
    We select the appropriate cross-section for a known parton and
    known medium parton specified when called

    It is the cross section for the largest coupling, ALPHA_MAX, at both vertices. The coupling runs with the momentum transfer, so this is only an upper
    bound: the elastic models weight it with exchange_weight, and the radiation only takes the colour factors from here (scattering_density).
    """
    g4 = (4 * np.pi * config.constants.ALPHA_MAX) ** 2

    mu2 = mu_DeBye(T=temp) ** 2
    sigma_gg_gg = (9/(32 * np.pi)) * g4 / mu2
    sigma_qg_qg = (1/(8 * np.pi)) * g4 / mu2
    sigma_qq_qq = (1/(18 * np.pi)) * g4 / mu2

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


def scattering_density(T, hard_pid=21):
    """
    Density of scattering centres [GeV^3], weighted with their colour factor relative to a gluon scattering on a quark: rho_quarks + 9/4 rho_gluons
    for a gluon, 4/9 of it for a quark. d sigma / d^2q = 2 alpha_ex^2(q^2) / (q^2 + mu^2)^2 per centre of weight 1.
    """
    return inv_lambda(T, hard_pid) * 8 * np.pi * mu_DeBye(T) ** 2 / (4 * np.pi * config.constants.ALPHA_MAX) ** 2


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

# The upper limit of the momentum transfer, for radiation and elastic scattering
def momentum_transfer_cutoff(E, mu, uperp, uz, Q_factor=None, frame=None):
    """
    Upper limit Q [GeV] of the momentum transfer from a scattering centre to a parton with lab energy E, where the fluid has the
    velocity (uperp, uz) relative to the parton. This is the only place where it is defined: the integral over q in the radiation
    (aniso_rad_dist) and all elastic models take it from here, so that both see the same medium.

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


def exchange_weight(q2):
    """
    Cross section at the momentum transfer q^2 over the one with the coupling ALPHA_MAX, (alpha_ex(q^2) / ALPHA_MAX)^2 <= 1, and its slope
    d ln / d ln(q^2). sigma and inv_lambda contain ALPHA_MAX.
    """
    alpha2, slope = coupling.exchange_squared(q2)
    return alpha2 / config.constants.ALPHA_MAX ** 2, slope


# Exact single-Born moments of the elastic kernel (COL_MODEL "flow")
r"""
Means of the sampled kernel (see the "flow_sampled" block below), per lab-frame length:

    rate                      = gamma (1 - u_z) / lambda                       (trials per length: scatterings if alpha_s were ALPHA_MAX)
    <q_perp along u_perp>     = u_perp mu^2 / ((1 - u_z) E) * D                (per trial)
    <q_perp^2>                = mu^2 * M2
    <q^0>                     = u_perp <q_par> / (1 - u_z) - u_z <q_perp^2> / (2 E (1 - u_z))

With the weight w(q^2) = (alpha_ex(q^2) / ALPHA_MAX)^2 of a scattering (exchange_weight):

    M2     = int_0^{Q^2} dq^2 w q^2 / (q^2 + mu^2)^2
    D_rest = M2 / 2                                             cutoff -t < Q^2 to first order
    D_lab  = M2 / 2 - (1/2) w(Q^2) Q^4 / (Q^2 + mu^2)^2         cutoff q_perp < Q
D_lab is the integral of the kernel (with d ln(w) / dq^2) over a disk. The rest-frame cutoff edge moves with angle, q_edge = Q (1 + Delta(Q)/2E), which
adds the last term back (see "Tilt of the cutoff region" in the "flow_sampled" block). D_rest = M2 / 2 for any cross section that depends on -t only: in
the rest frame of the centres, energy is conserved.
Where the coupling is frozen (w = 1), with xi = Q^2 / mu^2: M2 = ln(1 + xi) - xi / (1 + xi).
K_F_DRIFT scales the flow-induced kernel term (D), as in the sampler; the u_z <q_perp^2> term is kinematic.
"""


@lru_cache
def _gauss_legendre(n):
    return np.polynomial.legendre.leggauss(n)


def _weighted_transfer(mu, Q):
    """M2 = int_0^{Q^2} dq^2 w q^2 / (q^2 + mu^2)^2: closed form where the coupling is frozen, Gauss-Legendre in ln(q^2) above."""
    Q0 = min(Q, coupling.freezing_scale())
    xi = Q0 ** 2 / mu ** 2
    M2 = np.log1p(xi) - xi / (1 + xi)
    if Q > Q0:
        t, w = _gauss_legendre(24)
        half = np.log(Q / Q0)
        q2 = Q0 ** 2 * np.exp(half * (t + 1.0))
        M2 += half * np.dot(w, exchange_weight(q2)[0] * (q2 / (q2 + mu ** 2)) ** 2)
    return M2


def _elastic_moment_factors(T, u_perp, u_par, E, hard_pid=21):
    """Return (gamma * inv_lambda [1/fm], mu, D, M2) for the cutoff that the radiation has too."""
    FmGeV = 1 / 0.19732687
    inv_lambda_val = inv_lambda(T, hard_pid=hard_pid, soft_pid=None)
    mu = mu_DeBye(T)
    gamma = 1 / np.sqrt(1 - u_par ** 2 - u_perp ** 2)
    Q = float(momentum_transfer_cutoff(E, mu, u_perp, u_par))
    M2 = _weighted_transfer(mu, Q)
    D = 0.5 * M2
    if config.jet.elastic.CUTOFF_FRAME == "lab":
        D -= 0.5 * exchange_weight(Q ** 2)[0] * (Q ** 2 / (Q ** 2 + mu ** 2)) ** 2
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
def collisional_delta(particle: hard_particles.Particle, medium: plasma.plasma, dt: float) -> hard_particles.ParticleDelta:
    """Deterministic mean elastic momentum transfer over one step (COL_MODEL "flow"): drift_integrand_exact and cet_integrand_exact."""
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
    drift = drift_integrand_exact(T=temp, u_perp=np.linalg.norm(uperp), u_par=upar_scalar,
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
    cet = cet_integrand_exact(T=temp, u_perp=np.linalg.norm(uperp), u_par=upar_scalar,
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
    a(q)      = u_perp q / ((1 - u_z) E) [(q^2 - mu^2) / (q^2 + mu^2) - d ln(alpha_ex^2) / d ln(q^2)],     sigma ~ alpha_ex^2(q^2) / (q^2 + mu^2)^2

with phi_q measured from u_perp (Gyulassy-Wang with the running coupling of the exchange, coupling.py). The last term is positive, and zero where the
coupling is frozen. a(q) changes sign near q = mu: soft kicks lean against the flow, hard kicks along it.
The cos(phi) term integrates to zero over angle, so the scattering probability is unchanged (unitarity). The
double-Born term carries no net momentum transfer; it is the no-scattering probability, which the Poisson number of
scatterings supplies.

Momentum transfer per kick. The scattering centre is static in the fluid rest frame, so q^0 = u . q, and the parton
stays on shell. To first sub-eikonal order:
    q^0 = Delta - u_z q_perp^2 / (2 E (1 - u_z))         (energy given to the parton)
    q_z = Delta - q_perp^2 / (2 E (1 - u_z))             (longitudinal momentum along p)
At u = 0 the parton's energy is unchanged (q_z = -q_perp^2 / 2E). With a frozen coupling, the mean transverse kick per lab length is
    (u_perp gamma mu^2 / 2 E lambda) [ln(1 + xi) - xi(2 xi + 1)/(1 + xi)^2]  ->  (u_perp gamma mu^2 / 2 E lambda) ln(xi / e^2),
xi = Q^2/mu^2 (lab cutoff; see drift_integrand_exact for the rest-frame cutoff). The means of this kernel are
drift_integrand_exact and cet_integrand_exact (COL_MODEL "flow"). Q_FACTOR = e^2 with the lab cutoff gives the leading log
(1/2) ln(E/mu) up to O(mu/E).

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

Sampling (exact for the kernel above): trials with the coupling ALPHA_MAX, whose |q| is from the Gyulassy-Wang form truncated at an upper bound Q_hi that
contains the whole cutoff region; phi from 1 + a cos(phi) by rejection; then kicks outside the cutoff region are discarded, and the others are
kept with the probability (alpha_ex(q^2) / ALPHA_MAX)^2. Discarding thins the Poisson process, so the number of kicks kept stays Poisson with mean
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
    Vectorized sampler: n trial scatterings drawn at rate * c(Q_hi), the rate for the coupling ALPHA_MAX; returns the scatterings that happen: those
    inside the cutoff region that survive the thinning to the running coupling.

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

    weight, slope = exchange_weight(q ** 2)
    a = K * uperp * q / ((1.0 - uz) * E) * ((q ** 2 - mu ** 2) / (q ** 2 + mu ** 2) - slope)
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
    keep &= rng.uniform(0.0, 1.0, n) < weight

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
the parton's momentum and leaves its energy p . u unchanged. The kernel is the Gyulassy-Wang cross section in the momentum transfer, with the running
coupling of the exchange (thinning as in "flow_sampled"),

    d sigma / d|q|^2  ~  alpha_ex^2(|q|^2) / (|q|^2 + mu^2)^2,     |q|^2 = -t = 2 (p . u)^2 (1 - cos theta) < min(Q^2, 4 (p . u)^2),

with a uniform azimuth. Q is the cutoff of the other models and the radiation, and the second limit is backward scattering. Every
scattering is done by a boost to the rest frame, a rotation, and the boost back. So the parton stays on shell and p . u is
conserved, also below a few mu. The spin-dependent factors at large angles are not included.

All effects of the flow follow from the boost. The mean momentum transfer per trial (of any angle) is

    <Delta p^mu> = mu^2 M2 / (2 (p . u)^2) [(p . u) u^mu - p^mu],         M2 as for "flow", up to max|q|^2.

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
    One trial scattering of each of the momenta p, shape (n, 3), in the rest frame of the scattering centres, with |q| < Q (a number or an array).
    Trials are for the coupling ALPHA_MAX: one with the transfer |q|^2 happens with the probability (alpha_ex(|q|^2) / ALPHA_MAX)^2, else the
    momentum stays. Returns the new momenta and the |q|^2 of each trial, zero if it does not happen.
    """
    E = np.linalg.norm(p, axis=1)
    q2_max = np.minimum(np.square(Q), 4.0 * E ** 2)
    r = rng.uniform(0.0, 1.0, len(p)) * q2_max / (q2_max + mu ** 2)
    q2 = mu ** 2 * r / (1.0 - r)
    q2 = np.where(rng.uniform(0.0, 1.0, len(p)) < exchange_weight(q2)[0], q2, 0.0)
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
    """Momentum transfer of one step in the model "flow_sampled". scatterings: mean number of trials, without cutoff."""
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
    """Momentum transfer of one step in the model "flow_sampled_exact". scatterings: mean number of trials, without cutoff."""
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
        particle.el_n_scatter += int(q2[0] > 0.0)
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

    # Multiply by constants and the density of scattering centres to get dN/dxd2k properly normalized, including Casimir factor
    """
    The derivation has g^2 rho g^4 / (q^2 + mu^2)^2 for quark scattering centers. The couplings g^2 = 4 pi alpha_s are part of the spectrum, because they
    run with k_perp and q. The color of the center only changes the size of the cross section, by 9/4 for a gluon. What is needed is therefore
    rho_quarks + 9/4 rho_gluons, whatever the parent is: it is the radiated gluon that scatters, and the parent's color charge is in CR.
    """
    centres = scattering_density(temp, hard_pid=21) * to_rest  # rho'
    norm = CR * (4 * np.pi) ** 3 * centres / (2 * ((2 * np.pi) ** 3))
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
it was itself emitted), binned in fixed shells of (k_perp, phi, omega). e_z is the parent's direction at birth, and (e_x, e_y) a transverse basis.
What the shells do when the parton turns is set by jet.tauf.FRAME (radiation_shells):
    "birth"    LabShellAccumulator: the cells stay fixed in the lab, around the direction at birth. What every step adds is turned into them with the
               parton's direction in that step, with its sign. N_0 follows the parton until it forms. See the comment above that class.
    "current"  ShellAccumulator: the shells turn with the parton, and all gluons are emitted around its direction at the emission.
For a parton that does not turn, the two are the same. The rest of this comment holds for both.

Every step, the spectrum (radiation.py) for this step [z, z + dz] (z = lab-frame distance since birth) is added to every
shell. At first order in opacity the cumulative spectrum is a sum over scattering centres along the path, so a
running sum is exact. The spectrum's phi is measured from the local u_perp. Its harmonics are evaluated directly at
phi_step = phi_fixed - psi, where psi is the angle of u_perp in the basis at birth, turned with the parton (_axes).

A shell (k_perp, omega) is released whenever the path since birth crosses a multiple of
    RELEASE_PHASE  * tau_f,      tau_f = 2 omega / k_perp^2.
At release, the probability the shell has accumulated since its last release is sampled, Poisson in the number of
gluons, and the shell is zeroed. It keeps accumulating afterwards. At leading log in q/k, the per-shell cumulative
bracket F(a) = a (1 + cos a) - 2 sin a gains exactly +4 pi between consecutive multiples of 2 pi. With
RELEASE_PHASE = 2 pi (the default), every released window is therefore non-negative at leading log. Windows of
length pi are not: they alternate in sign.

The release only decides THAT there is an emission. It is the earliest time at which the probability is well defined, not
the time of the emission. Every gluon is placed
    c_1 tau_f after its source,      at t_birth + opened + share * (centre - opened) + c_1 tau_f,       share = N_1 / (N_0 + N_1) in its cell,
on the parton's recorded path (ParentPath), with the tau_f of its own omega and k_perp, not that of the shell. c_1 = 0.6 (jet.tauf.C1) replaces the
weight 1 - cos(z / tau_f) with which GLV lets a gluon be scattered by a step, see claude_docs/emission_position.md. After Pythia's shower, c_1 and tau_f are those of
the seam (jet.pythia.FSR_TAUF_C1), so N_0 appears where the seam says that it forms. The source of N_0 is the
creation of the parton, where the first window opens. That of N_1 are the scattering centres of the window, and `centre` is their mean time: about pi tau_f after the
opening in a full window (_source). N_0 and N_1 interfere, so the gluon gets the mean of the two, whichever it was drawn from, as for the recoil. Single
gluons can still appear before the scattering that made them, since all of a window have the same mean.
Between the emission and the release, the parton is scattered and radiates with the momentum it had without the emission,
an error of order x.

Recoil. On-shell partons cannot conserve energy and momentum in an emission. What is left over goes to what made the emission
possible, which takes up momentum, but no energy in its own rest frame. There, the parent keeps E - omega and the direction of
p - k, and the other side takes up
    |q| = |p - k| - (E - omega)  ~  k_perp^2 / (2 x (1 - x) E)  =  1 / tau_f,
the smallest momentum that keeps all partons on shell. This is the longitudinal transfer that GLV needs for an emission. See
medium_recoil. For medium-induced radiation the other side is the static centres, at rest in the fluid, as in the elastic
scattering. For vacuum radiation (N_0) it is the hard scattering that the parton comes from (Particle.source_frame). N_0 and N_1
interfere, so an emission has no definite origin: both take up the recoil together, see recoil_frame.
claude_docs/recoil_schemes.md has the physics and the alternatives.

What recoil closes is dropped, for N_0 and N_1 alike. The expected numbers in the shells are those of the whole phase space open to
the parton when they were filled: N_0 at birth, N_1 in every step. An emission is drawn from that region, and dropped if the parton
cannot make it any more. What is left is a Poisson number with the mean of the region that is still open, with the spectrum
unchanged there (thinning, as in a veto algorithm). Drawing again instead would raise the spectrum in the open region.

Emissions do NOT reset the clock. This is independent (Poisson) emission. The parent only recoils.

At medium exit (T < T_HRG, leaving the grid, or |eta_s| too large), every shell is flushed: its positive part is
released and its negative part is recorded. That negative residual is the coherent suppression of vacuum radiation
(the probability readjustment), which cannot be sampled. It is stored on the particle as `rad_neg_exit` for later
use, for example to reweight the vacuum shower.

Vacuum radiation (jet.tauf.VACUUM, claude_docs/tauf_vacuum_shower.md): each shell is also filled once, at birth, with the
leading-order vacuum spectrum N_0, inside the parton's inherited limits. N_0 + N_1 are released together when the first window
closes, so negative N_1 suppresses real vacuum radiation instead of being clipped.
The two have the same lower limit of k_perp: N0_KT_MIN outside of the medium, and max(mu, N0_KT_MIN) inside, where the plasma screens what is
softer. N_0 below mu is not lost, it waits: a shell that is screened before its gluons have formed starts its clock again when mu(T) has
fallen below its k_perp, or when the parton leaves the medium (screen). Until then these gluons do not exist: they do not interact with the medium.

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
    Momenta p, shape (..., 3), of a parton after the emission of k, if what takes up the recoil has the velocity u: the fluid for
    medium-induced radiation, see recoil_frame for the other cases. Conserves the energy in its rest frame: the parton keeps
    E - omega and the direction of p - k there. Needs E > omega in that frame.
    """
    p_rest, k_rest = boost_momentum(p, u), boost_momentum(k, u)
    left = p_rest - k_rest
    E_left = np.linalg.norm(p_rest, axis=-1) - np.linalg.norm(k_rest)
    return boost_momentum((E_left / np.linalg.norm(left, axis=-1))[..., None] * left, -np.asarray(u, dtype=float))


def recoil_frame(source, u, medium_share):
    """
    Velocity of what takes up the recoil of an emission drawn from N_0 + N_1: the hard scattering (velocity source) and the
    scattering centres (at rest in the fluid, velocity u) together. It is that of the mean of their four-velocities, weighted with
    their parts of the spectrum: medium_share = N_1 / (N_0 + N_1). 0 is a vacuum emission, 1 is the recoil of GLV in the medium.
    A prescription: first order in opacity does not say how they share it. The recoil does not depend on which of the two spectra
    the gluon is attributed to.
    """
    source, u = np.asarray(source, dtype=float), np.asarray(u, dtype=float)
    a = (1.0 - medium_share) / np.sqrt(1.0 - source @ source)
    b = medium_share / np.sqrt(1.0 - u @ u)
    return (a * source + b * u) / (a + b)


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
    Cumulative first-order-in-opacity radiation spectrum of a single parton, binned in fixed (k_perp, phi, omega) shells that turn with the
    parton (FRAME "current"). See the block comment above.

    Arrays are ordered (k_perp, phi, omega), matching the spectrum's (k_perp, phi, x) layout.
    `counts` holds the expected (signed) number of gluons per cell accumulated since that shell's last release.
    """

    def __init__(self, particle, rng=None, n_kperp=None, n_phi=None, n_omega=None,
                 release_phase=None, mu_floor=None, vacuum=False, tau0=None):
        s = config.jet.tauf
        self.n_kperp = int(n_kperp if n_kperp is not None else s.N_KPERP)
        self.n_phi = int(n_phi if n_phi is not None else s.N_PHI)
        self.n_omega = int(n_omega if n_omega is not None else s.N_OMEGA)
        self.release_phase = float(release_phase if release_phase is not None else s.RELEASE_PHASE)
        mu_floor = float(mu_floor if mu_floor is not None else s.MU_FLOOR)
        self.rng = rng if rng is not None else utilities.rng

        # Birth frame
        p = np.asarray(particle.p3, dtype=float)
        E = float(np.linalg.norm(p))
        self.t_birth = float(particle.t_em)  # equals t_0 unless something reset it before evolution
        self.E_birth = E
        self.e_z = p / E
        self.e_x, self.e_y = utilities.transverse_basis(self.e_z)

        # omega and k_perp of an emission are those in the rest frame of the hard scattering, which takes up its recoil, up to the
        # factor in the energy: omega / E is the same fraction in both frames. See _momentum.
        self.source_frame = np.array(particle.source_frame, dtype=float)
        axis = boost_momentum(self.e_z, self.source_frame)
        self.energy_ratio = float(np.linalg.norm(axis))  # energy of the parton in that frame / in the lab
        turn = _rotation_between(self.e_z, axis / self.energy_ratio)
        self.source_basis = (turn @ self.e_x, turn @ self.e_y, axis / self.energy_ratio)
        self._last_axes = None  # see _axes
        # Edge of k_perp: p_T / E, or the energy in that frame if that is smaller (it can be, by a little, with a transverse velocity)
        self.sin_theta = min(max(float(np.hypot(self.e_z[0], self.e_z[1])), 1e-6), self.energy_ratio)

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

        self.log_ks = np.log(self.ks.ravel())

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
        self.clock = np.zeros_like(self.window)  # when the clock of the shell started, since birth. Later than 0 after screening
        # Formation: c_1 tau_f. With a seam, both are those by which Pythia's emissions were kept or vetoed (formation.py). Without one, tau_f = 2 omega / k_perp^2
        # everywhere, the time of the LPM phase. claude_docs/emission_position.md
        self.seam = bool(vacuum) and tau0 is not None and tau0 > 0.0
        self.c1 = config.jet.pythia.FSR_TAUF_C1 if self.seam else config.jet.tauf.C1

        self.counts = np.zeros((self.n_kperp, self.n_phi, self.n_omega))
        # |N_1| added to every (k_perp, omega) shell since its last release, and the same times the parton's energy at the time
        self.filled, self.filled_E = np.zeros((2, self.n_kperp, self.n_omega))
        self.last_mu = np.nan
        self.flow = []          # (time, velocity of the fluid) at the start of every step in the medium
        # Scattering centres that N_1 comes from: time since birth of every step, and running sums of their weight and of weight * time. See _source
        self.centre_t, self.centre_sums = [], [(0.0, 0.0)]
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
        # Screening goes shell by shell. It compares mu with the centre of the part of the shell that can hold N_0
        self.k_screened = np.sqrt(np.maximum(self.k_edges[:-1], self.kt_min) * self.k_edges[1:])
        self.waiting = np.zeros((self.n_kperp, self.n_omega), dtype=bool)  # N_0 that is screened now
        self.was_screened = np.zeros_like(self.waiting)
        self.n0_screened = 0.0      # expected number of vacuum branchings that had to wait
        if self.kt_min < vacuum_shower.KT_FLOOR:
            raise ValueError(f"N0_KT_MIN must be at least {vacuum_shower.KT_FLOOR} GeV.")
        self.tau0 = float(tau0) if tau0 is not None else 0.0
        self.birth = (particle.t_0, particle.x_0, particle.y_0, particle.z_0)
        self.pid = int(particle.id)
        self.angular_ordering = bool(s.N0_ANGULAR_ORDERING)

        # Limits from the parton's origin: Pythia's scale, and the angle for angular ordering. Its own emissions do not change them. A parton
        # emitted by the shells is a new GLV emitter with its full N_0 (claude_docs/tauf_vacuum_shower.md, section 4).
        self.kt_max = float(particle.kt_max)
        self.theta_max = float(np.arccos(np.clip(1.0 - particle.xi_max, -1.0, 1.0)))

        # Channels: gluon emission, and g -> q qbar for each flavour
        pairs = self.is_gluon and s.N0_GTOQQ
        self.channels = [("g", 21)] + ([("qq", f) for f in vacuum_shower.FLAVOURS] if pairs else [])
        E, ao = self.E_birth, self.angular_ordering
        self.n0 = self._fill(E, True, ao)  # (channel, k_perp, omega)

        # What the limits removed
        no_ao = self._fill(E, True, False) if ao else self.n0
        free = self._fill(E, False, False) if np.isfinite(self.kt_max) else no_ao
        self.n0_filled = float(self.n0.sum())
        self.n0_removed_ao = float(no_ao.sum()) - self.n0_filled
        self.n0_removed_source = float(free.sum() - no_ao.sum())
        self.n0_missing = free[0] - self.n0[0]  # gluons, (k_perp, omega)

        self.neg_source = 0.0       # |negative N_1| clipped only because N_0 was reduced

    def _fill(self, E, source, angular_ordering):
        """vacuum_counts for every channel. d and u quarks have the same mass, so they share one evaluation."""
        done = {}
        for channel, flavour in self.channels:
            key = (channel, vacuum_shower.MASSES[flavour])
            if key not in done:
                done[key] = self.vacuum_counts(E, channel, flavour, source, angular_ordering)
        return np.array([done[c, vacuum_shower.MASSES[f]] for c, f in self.channels])

    def vacuum_kt2_max(self, omega, E, channel, flavour, source, angular_ordering):
        """
        Upper limit on k_perp^2 for vacuum radiation at gluon (or quark) energy omega off a parton with energy E: the
        smallest of the kinematic edge, the scale handed over by Pythia, angular ordering, and the seam.
        source=False drops Pythia's scale. Negative or zero where nothing is allowed.

        The kinematic edge k_perp < min(x, 1 - x) E keeps emissions in the parton's forward hemisphere, which depends on the
        frame. It is taken in the frame where the parton has rapidity 0: E -> p_T. N_0 is then the same at every rapidity.
        """
        x = omega / E
        _, _, _, k2, ok = kinematic_domain(x, E * self.sin_theta, self.kt_min, u_perp=0.0)
        k2 = np.where(ok, k2, 0.0)
        if source:
            k2 = np.minimum(k2, self.kt_max ** 2)
        if angular_ordering:
            k2 = np.minimum(k2, (x * (1.0 - x) * E * self.theta_max) ** 2)
        m_b, m_c = self.channel_masses(channel, flavour)
        return np.minimum(k2, formation.seam_kt2_max(x, E, self.e_z, self.birth, self.tau0, self.c1, m_b, m_c,
                                                         self.source_frame))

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

    def vacuum_counts(self, E, channel, flavour, source, angular_ordering, n_nodes=8):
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
                           self.vacuum_kt2_max(omega, E, channel, flavour, source, angular_ordering))
        k2_lo = np.maximum(self.k_edges[:-1, None, None] ** 2, self.vacuum_kt2_min(omega, E, channel, flavour))
        integral = np.where(k2_hi > k2_lo, vacuum_shower.alpha_s_integral(np.maximum(k2_hi, k2_lo))
                            - vacuum_shower.alpha_s_integral(k2_lo), 0.0)
        kernel = vacuum_shower.x_kernel(omega / E, self.is_gluon, channel)
        out[:, cols] = (kernel * integral).sum(axis=2) * dl / (2.0 * np.pi)
        return out

    def vacuum_allowed(self, omega, kperp, E, channel, flavour):
        """Whether a vacuum branching (omega, k_perp) lies inside the region allowed for energy E."""
        w_min, w_max = self.vacuum_omega_range(E, channel)
        if not w_min < omega < w_max:
            return False
        return bool(self.vacuum_kt2_min(omega, E, channel, flavour) < kperp ** 2
                    < self.vacuum_kt2_max(omega, E, channel, flavour, True, self.angular_ordering))

    def sample_vacuum(self, ik, iphi, iw, channel, flavour):
        """Draw (omega, phi, k_perp) from the vacuum spectrum that was filled into shell (ik, iphi, iw) at birth."""
        E = self.E_birth
        w_min, w_max = self.vacuum_omega_range(E, channel)
        w_lo, w_hi = max(self.w_edges[iw], w_min), min(self.w_edges[iw + 1], w_max)
        k_lo, k_hi = max(self.k_edges[ik], self.kt_min), min(self.k_edges[ik + 1], 0.5 * E)
        if w_hi <= w_lo or k_hi <= k_lo:
            return None
        bound = vacuum_shower.x_kernel_bound(self.is_gluon, channel) * vacuum_shower.alpha_s(k_lo ** 2)
        for n in (32, 512, 4096, 65536):  # Nearly all shells succeed in the first batch
            omega = np.exp(self.rng.uniform(np.log(w_lo), np.log(w_hi), n))
            k2 = np.exp(2.0 * self.rng.uniform(np.log(k_lo), np.log(k_hi), n))
            density = vacuum_shower.x_kernel(omega / E, self.is_gluon, channel) * vacuum_shower.alpha_s(k2)
            ok = ((self.rng.random(n) * bound < density)
                  & (k2 < self.vacuum_kt2_max(omega, E, channel, flavour, True, self.angular_ordering))
                  & (k2 > self.vacuum_kt2_min(omega, E, channel, flavour)))
            if ok.any():
                i = int(np.argmax(ok))
                return float(omega[i]), float(self.rng.uniform(self.phi_edges[iphi], self.phi_edges[iphi + 1])), float(np.sqrt(k2[i]))
        return None

    #############
    # Screening #
    #############
    def lower_limit(self, mu):
        """Lowest k_perp in the medium, the same for N_0 and N_1. The Debye mass alone if there is no vacuum radiation."""
        return max(mu, self.kt_min) if self.vacuum else mu

    def screen(self, mu, t):
        """
        N_0 where the Debye mass is mu, at time t [fm]. The clock of a shell with k_perp < mu stops if its gluons have not formed yet,
        c_1 tau_f after it started. It starts again, from zero, once mu is below k_perp. Then the shell also gets a new window, together
        with the N_1 that it holds. The phase of N_1 is not changed: it belongs to l = k - q, not to k.
        """
        L = t - self.t_birth
        screened = self.k_screened[:, None] < mu
        stop = screened & ~self.waiting & (self.n0.sum(axis=0) > 0.0) & (L - self.opened < self.c1 * self.tauf)
        self.n0_screened += float(self.n0[:, stop & ~self.was_screened].sum())
        self.was_screened |= stop
        lifted = self.waiting & ~screened
        self.waiting = (self.waiting | stop) & screened
        self.clock[lifted] = self.opened[lifted] = L
        self.next_release[lifted] = L + self.window[lifted]

    def cell_rule(self, E, E_rest, mu, sin_theta=None):
        """
        Quadrature rule that maps the spectrum to expected counts per shell for one step.

        Each shell is split into N_KSUB slices in k_perp^2 and N_WSUB slices in log(omega), the latter spanning
        only the allowed omega range of the shell (x_min < x < x_max, at the energy E_rest in the fluid's rest frame, and x < x_end).
        The density is evaluated at each slice midpoint and multiplied by the slice volume and by the exactly
        allowed k_perp^2 fraction mu^2 < k^2 < min(kmax^2(x, E_rest), (x p_T)^2), with mu the lowest k_perp (lower_limit), averaged over 4 nodes in the omega
        slice. This resolves the hard kinematic edges, where the spectrum is largest. k < x p_T keeps the gluon on shell in
        the frame where the parton has rapidity 0, and therefore also in the lab. sin_theta: p_T / E, by default the one at birth.

        Returns (cols, x_eval, weight):
            cols    omega shells with a non-empty allowed range, (n_cols,)
            x_eval  x values for the spectrum, (n_cols * n_wsub,), ordered (col, wslice)
            weight  (n_k, n_ksub, n_cols * n_wsub) -- multiply dN/(dx d^2k) by this, sum over the
                    k_perp slices and the omega slices of each column, and by dphi per phi bin
        """
        sin_theta = self.sin_theta if sin_theta is None else sin_theta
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
        k2_hi_allowed = np.where(ok, np.minimum(kmax2, (w_nodes * sin_theta) ** 2), -np.inf)  # (4, n_cols, nw)
        lo2 = np.maximum(self.ks2_lo, mu ** 2)[:, :, None, None]
        hi2 = np.minimum(self.ks2_hi[:, :, None, None], k2_hi_allowed[:, None, None, :, :])
        frac = np.maximum(hi2 - lo2, 0.0).mean(axis=0) / (self.ks2_hi - self.ks2_lo)[:, :, None, None]
        # (n_k, n_ksub, n_cols, nw)

        weight = frac * (self.kdk / self.n_ksub)[:, None, None, None] * (dw / E)[None, None, :, :]
        return cols, (w_mid / E).ravel(), weight.reshape(self.n_kperp, self.n_ksub, cols.size * nw)

    ##############
    # Accumulate #
    ##############
    def _local_medium(self, particle, medium):
        """
        What the spectrum of a step needs, at the parton's position: its energy and direction, the temperature, the Debye mass, the fluid's velocity across
        and along the parton, the angle of u_perp in the basis at birth turned with the parton (phi = 0 of the spectrum), and p . u.
        """
        point = particle.coords_milne
        temp = medium.temp(point).item()
        if np.isnan(temp):
            raise NoMedium()
        if temp < config.jet.T_HRG:
            raise HadronGas()
        mu = mu_DeBye(T=temp)
        self.last_mu = mu
        if self.vacuum:
            self.screen(mu, particle.t)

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
        _, (e_x, e_y), _ = self._axes(p_hat)
        psi = float(np.arctan2(np.dot(u_perp_vec, e_y), np.dot(u_perp_vec, e_x))) if uperp > 0.0 else 0.0

        # Kinematic window at the parton's energy in the fluid's rest frame, as in radiation.py
        boost = rest_frame_boost(uperp, uz)
        self.max_boost = max(self.max_boost, boost)
        return E, p_hat, temp, mu, uperp, uz, psi, boost * E

    def _add_centres(self, t, dt, temp, boost):
        """Note the scattering centres of a step that starts at time t [fm]: density in the fluid's rest frame times p . u / E, the flux of centres that the parton meets."""
        middle, weight = t - self.t_birth + 0.5 * dt, scattering_density(temp) * boost * dt
        n, first = self.centre_sums[-1]
        self.centre_t.append(middle)
        self.centre_sums.append((n + weight, first + weight * middle))

    def _source(self, opened, share):
        """
        Time since birth [fm] from which a gluon counts its formation, in a window that opened at `opened`: N_0 is made at the opening, N_1 at its scattering
        centres, on average at their centre of mass within the window. A gluon belongs to both spectra: the mean of the two, share = N_1 / (N_0 + N_1).
        """
        n0, first0 = self.centre_sums[bisect.bisect_right(self.centre_t, opened)]
        n, first = self.centre_sums[-1]
        return float(opened + share * ((first - first0) / (n - n0) - opened)) if n > n0 else float(opened)

    def accumulate(self, particle, medium, dt):
        """Add this step's spectrum [z, z + dt] to every shell. Call BEFORE propagating the particle."""
        E, _, temp, mu, uperp, uz, psi, E_rest = self._local_medium(particle, medium)
        cols, x_eval, weight = self.cell_rule(E, E_rest, self.lower_limit(mu))
        if cols.size == 0:
            return
        self._add_centres(particle.t, dt, temp, E_rest / E)

        dist = aniso_rad_dist(E=E, temp=temp, t=particle.t - self.t_birth, uperp=uperp, uz=uz,
                              x_values=x_eval, k_perp_values=self.ks.ravel(), phi_values=self.phi - psi,
                              dt=dt, CR=_casimir(particle))  # dN/(dx d^2k) over this step, (k, phi, x)

        # Expected number per shell: sum over k_perp and omega sub-slices of density x slice weight, times dphi
        dist = dist.reshape(self.n_kperp, self.n_ksub, self.n_phi, x_eval.size)
        binned = (dist * weight[:, :, None, :]).sum(axis=1).reshape(self.n_kperp, self.n_phi, cols.size, self.n_wsub)
        added = sum(binned[..., i] for i in range(self.n_wsub)) * self.dphi
        self.counts[:, :, cols] += added
        size = np.abs(added).sum(axis=1)
        self.filled[:, cols] += size
        self.filled_E[:, cols] += E * size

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
        self.opened[due] = self.clock[due] + np.floor((L - self.clock[due]) / self.window[due]) * self.window[due]
        self.next_release[due] = self.opened[due] + self.window[due]
        return released

    def release_all(self, particle):
        """Flush every shell at medium exit. What was screened until now starts to form here."""
        if self.vacuum:
            self.screen(0.0, particle.t)
        return self._release(np.ones((self.n_kperp, self.n_omega), dtype=bool), particle, at_exit=True)

    def _axes(self, direction):
        """
        The basis at birth, turned with the parton to `direction` (minimal rotation in the rest frame of the hard scattering, as in _momentum):
        its three axes in that frame as rows, the two transverse axes in the lab, and the parton's energy in that frame over the one in the lab.
        A boost adds a multiple of the parton's four-momentum to a transverse vector. That is taken out of the lab axes.
        """
        if self._last_axes is not None and np.array_equal(direction, self._last_axes[0]):
            return self._last_axes[1]
        v = self.source_frame
        axis = boost_momentum(direction, v)
        ratio = float(np.linalg.norm(axis))
        axis = axis / ratio
        turn = _rotation_between(self.source_basis[2], axis)
        gamma = 1.0 / np.sqrt(1.0 - v @ v)
        rows, lab = [turn @ e for e in self.source_basis[:2]], []
        for e in rows:
            lab.append(e + gamma ** 2 / (gamma + 1.0) * (e @ v) * v - gamma * (e @ v) * direction)
        self._last_axes = np.array(direction, dtype=float), (np.array([*rows, axis]), lab, ratio)
        return self._last_axes[1]

    def _momentum(self, omega, phi, kperp, direction=None):
        """
        Lab momentum of an emission around the parton's direction at birth, or around the given one, turned by the minimal rotation.
        k_perp is relative to that axis in the rest frame of the hard scattering, and the energy there is the fraction omega / E of
        the parton's. So N_0 is the same whatever the velocity of the hard scattering, and every emission can be afforded in its frame.
        If it is at rest, omega and k_perp are those in the lab.
        """
        e_x, e_y, e_z = self.source_basis
        ratio = self.energy_ratio
        if direction is not None:
            axis = boost_momentum(direction, self.source_frame)
            ratio = float(np.linalg.norm(axis))
        w = max(omega * ratio, kperp)
        k = kperp * np.cos(phi) * e_x + kperp * np.sin(phi) * e_y + np.sqrt(w ** 2 - kperp ** 2) * e_z
        if direction is not None:
            k = _rotation_between(e_z, axis / ratio) @ k
        return boost_momentum(k, -self.source_frame)

    def _emission_time(self, ik, iw, k, share, m_b=0.0, m_c=0.0):
        """
        Time [fm] at which an emission with momentum k (from _momentum) from the current window of shell (ik, iw) appears: c_1 tau_f
        after its source, see _source. The rule is the same for N_0 and N_1. Nothing appears before the shells start: with a seam, that region
        belongs to Pythia. m_b, m_c: channel_masses, for the seam.
        """
        return max(self.t_birth + self._source(self.opened[ik, iw], share) + self._formation_time(k, self.e_z, m_b, m_c), float(self.path.x[0][0]))

    def _formation_time(self, k, direction, m_b=0.0, m_c=0.0):
        """
        c_1 tau_f [fm] of an emission with momentum k from a parton that moves in the given direction. tau_f = 2 omega / k_perp^2 is the inverse of _phase_rate: one
        formation time for the LPM phase, the windows and the position. With a seam, it is the one of the seam instead, 2 E x (1 - x) / k_perp^2 with the energy at birth,
        so that everything from N_0 appears after tau_0 and follows on Pythia's emissions.
        """
        if not self.seam:
            k, axis = boost_momentum(k, self.source_frame), boost_momentum(direction, self.source_frame)
            ratio, w = np.linalg.norm(axis), np.linalg.norm(k)
            along = k @ axis / ratio
            k2 = w ** 2 - along ** 2 if along > 0.0 else w ** 2
            return float(self.c1 * 2.0 * w / ratio * _HBARC / max(k2, 1e-12))
        E = max(self.E_birth, np.linalg.norm(k))  # elastic scattering in a flowing medium can give a parton more energy than at birth
        b, c = formation.daughters(E * direction, k, self.source_frame, m_b, m_c)
        return formation.formation_point((0.0, 0.0, 0.0, 0.0), b, c, self.c1)[0]

    def _filled_at(self, mask2d):
        """
        The parton's mean energy when N_1 was added to each (k_perp, omega) shell, which sets the region that its expected number
        stands for. Forgets it for the given shells, which are being released.
        """
        E = np.where(self.filled > 0.0, self.filled_E / np.maximum(self.filled, 1e-300), self.E_birth)
        self.filled[mask2d] = self.filled_E[mask2d] = 0.0
        return E

    def _medium_omega_range(self, E, mu):
        """
        Allowed range of omega for medium-induced radiation off a parton with energy E: leaves it at least sqrt(2) mu in the fluid's
        rest frame, and a gluon at least half of its energy. Empty (inf, 0) if nothing is allowed.
        """
        x_lo, x_hi, _, _, ok = kinematic_domain(0.5, E * (self.max_boost if self.max_boost > 0.0 else 1.0), mu, u_perp=0.0)
        return (float(x_lo) * E, min(float(x_hi), self.x_end) * E) if ok else (np.inf, 0.0)

    def _medium_kt2_range(self, omega, E, mu):
        """The same for k_perp^2 at the gluon energy omega."""
        boost = self.max_boost if self.max_boost > 0.0 else 1.0
        _, _, k_min, k2_max, ok = kinematic_domain(omega / E, E * boost, mu, u_perp=0.0)
        return (float(k_min) ** 2, min(float(k2_max), (omega * self.sin_theta) ** 2)) if ok else (np.inf, 0.0)

    def _sample_medium(self, ik, iphi, iw, E, mu):
        """
        Sample (omega, phi, k_perp) within a shell of the medium-induced spectrum: log-uniform in omega, then uniform in
        k_perp^2 (d^2k measure), uniform in phi, over the part of the shell that is allowed at the energy E of the parton when the
        shell was filled. Returns None if that is empty.
        """
        w_lo, w_hi = self._medium_omega_range(E, mu)
        w_lo, w_hi = max(self.w_edges[iw], w_lo), min(self.w_edges[iw + 1], w_hi)
        if w_hi <= w_lo:
            return None
        omega = float(np.exp(self.rng.uniform(np.log(w_lo), np.log(w_hi))))
        phi = float(self.rng.uniform(self.phi_edges[iphi], self.phi_edges[iphi + 1]))
        k2_lo, k2_hi = self._medium_kt2_range(omega, E, mu)
        k2_lo, k2_hi = max(self.k_edges[ik] ** 2, k2_lo), min(self.k_edges[ik + 1] ** 2, k2_hi)
        if k2_hi <= k2_lo:
            return None
        return omega, phi, float(np.sqrt(self.rng.uniform(k2_lo, k2_hi)))

    def _medium_allowed(self, omega, kperp, E, mu):
        """Whether a parton with energy E can still make the medium-induced emission (omega, k_perp)."""
        w_lo, w_hi = self._medium_omega_range(E, mu)
        if not w_lo < omega < w_hi:
            return False
        k2_lo, k2_hi = self._medium_kt2_range(omega, E, mu)
        return k2_lo < kperp ** 2 < k2_hi

    def _flow_at(self, t):
        """Velocity of the fluid where the parton was at time t, or the nearest one that it has seen."""
        if not self.flow:
            return np.zeros(3)
        return self.flow[max(bisect.bisect_right(self.flow, t, key=lambda f: f[0]) - 1, 0)][1]

    @staticmethod
    def _can_afford(momenta, k, frame, k_min):
        """
        Whether the emission of k leaves a parton with any of the momenta, shape (n, 3), at least sqrt(2) k_min in the frame that
        takes up the recoil. k_min is the lowest k_perp of the spectrum: the Debye mass, or N0_KT_MIN in vacuum. The sampling has
        the same limit, but neglects the angles between p, k and the frame.
        """
        p_dot_u = lambda p: np.linalg.norm(p, axis=-1) - p @ frame
        left = (p_dot_u(momenta) - p_dot_u(k)) / np.sqrt(1.0 - frame @ frame)
        return bool(left.min() >= np.sqrt(2.0) * k_min * (1.0 - 1e-9))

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
        E_filled = self._filled_at(mask2d)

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

        draws = []
        for a, b, c in zip(ik, iphi, iw):
            drawn = self._sample_medium(a, b, c, E_filled[a, c], mu)
            if drawn is None:
                self.n_kin_lost += 1
                continue
            k = self._momentum(*drawn)
            draws.append((self._emission_time(a, c, k, 1.0), drawn))
        draws.sort(key=lambda d: d[0])

        emissions = []
        for t_em, (omega, phi, kperp) in draws:
            if not self._medium_allowed(omega, kperp, float(np.linalg.norm(particle.p3)), mu):
                self.n_kin_lost += 1
                continue
            x_em, p_em = self.path.at(t_em)
            k = self._momentum(omega, phi, kperp, p_em / np.linalg.norm(p_em))
            u = self._flow_at(t_em)
            if not self._can_afford(self.path.momenta_since(t_em), k, u, mu):
                self.n_kin_lost += 1
                continue
            self._recoil(particle, t_em, lambda q: medium_recoil(q, k, u))
            emissions.append({"k": np.asarray(k, dtype=float), "x": x_em})

        return emissions

    def _release_vacuum(self, mask2d, particle, at_exit):
        """
        Release N_0 + N_1 from the given shells, in order of emission time: every emission changes the kinematics of the
        next one. The hard scattering and the fluid take up the recoil together, see recoil_frame.

        Each branching uses the parton's momentum at the time of the emission. The momentum between then and now is corrected
        for the recoil (self.path). A g -> q qbar ends the parton in the past: the caller has to drop what it emitted later.

        Returns a list of dicts: "k" (3-momentum), "x" (position), "id", "first" (first of the two quarks of a
        splitting), "vacuum" (drawn from N_0), and "xi_max" of the new parton.
        """
        n1 = np.where(mask2d[:, None, :], self.counts, 0.0)
        of_n0 = mask2d & ~self.waiting  # Screened N_0 stays, without a share in this window
        n0 = np.where(of_n0[None, :, :], self.n0, 0.0)
        self.counts = np.where(mask2d[:, None, :], 0.0, self.counts)
        E_filled = self._filled_at(mask2d)
        self.n0 = np.where(of_n0[None, :, :], 0.0, self.n0)
        missing = np.where(of_n0, self.n0_missing, 0.0)
        self.n0_missing = np.where(of_n0, 0.0, self.n0_missing)

        # Gluon channel: the two spectra interfere, so only their sum has to be positive
        total = n1 + n0[0][:, None, :] / self.n_phi
        pos, neg = np.clip(total, 0.0, None), -np.clip(total, None, 0.0)
        neg_source = float(np.minimum(neg, missing[:, None, :] / self.n_phi).sum())
        self.neg_source += neg_source
        if at_exit:
            self.N_exit += float(pos.sum())
            self.neg_exit += float(neg.sum()) - neg_source
        else:
            self.N_released += float(pos.sum())
            self.neg_clipped += float(neg.sum()) - neg_source

        # Draw the emissions, see _emit. The sampling fails only in shells with a vanishing allowed sliver; that emission is lost.
        mu = self.lower_limit(self.last_mu if np.isfinite(self.last_mu) else mu_DeBye(T=config.jet.T_HRG))
        draws = []
        n = int(self.rng.poisson(pos.sum()))
        if n:
            idx = self.rng.choice(pos.size, size=n, p=(pos / pos.sum()).ravel())
            for ik, iphi, iw in zip(*np.unravel_index(idx, pos.shape)):
                a, b = n0[0, ik, iw] / self.n_phi, max(n1[ik, iphi, iw], 0.0)
                from_vacuum = self.rng.random() * (a + b) < a
                if from_vacuum:
                    drawn = self.sample_vacuum(ik, iphi, iw, *self.channels[0])
                else:
                    drawn = self._sample_medium(ik, iphi, iw, E_filled[ik, iw], mu)
                if drawn is None:
                    self.n_kin_lost += 1
                    continue
                t_em = self._emission_time(ik, iw, self._momentum(*drawn), b / (a + b), *self.channel_masses(*self.channels[0]))
                draws.append((t_em, 0, from_vacuum, b / (a + b), *(self._from_n0(drawn, 0) if from_vacuum else self._from_n1(drawn, mu))))
        qq = n0[1:]
        n = int(self.rng.poisson(qq.sum())) if qq.size else 0
        if n:
            idx = self.rng.choice(qq.size, size=n, p=(qq / qq.sum()).ravel())
            for ic, ik, iw in zip(*np.unravel_index(idx, qq.shape)):
                drawn = self.sample_vacuum(ik, int(self.rng.integers(self.n_phi)), iw, *self.channels[ic + 1])
                if drawn is None:
                    self.n_kin_lost += 1
                    continue
                t_em = self._emission_time(ik, iw, self._momentum(*drawn), 0.0, *self.channel_masses(*self.channels[ic + 1]))
                draws.append((t_em, ic + 1, True, 0.0, *self._from_n0(drawn, ic + 1)))
        return self._emit(draws, particle, mu)

    def _from_n0(self, drawn, ic):
        """For _emit: a vacuum emission is allowed at the energy E or not, and is always emitted around the parton's direction at the emission."""
        omega, phi, kperp = drawn
        return lambda E: self.vacuum_allowed(omega, kperp, E, *self.channels[ic]), lambda t, direction: self._momentum(omega, phi, kperp, direction)

    def _from_n1(self, drawn, mu):
        """The same for a medium-induced one."""
        omega, phi, kperp = drawn
        return lambda E: self._medium_allowed(omega, kperp, E, mu), lambda t, direction: self._momentum(omega, phi, kperp, direction)

    def _emit(self, draws, particle, mu):
        """
        Make the emissions that were drawn, in order of time, with their recoils. draws: tuples (emission time, channel index, whether from N_0, N_1's
        share, allowed, momentum). allowed(E) is the probability that a parton with energy E can still make the emission, momentum(t, direction) the
        lab momentum if the parton has that direction at the emission time t. Returns what _release_vacuum returns.
        """
        draws.sort(key=lambda d: d[0])
        emissions = []
        for t_em, ic, from_vacuum, share, allowed, momentum in draws:
            x_em, p = self.path.at(t_em)
            E = float(np.linalg.norm(p))
            channel, flavour = self.channels[ic]
            # The parton has to be able to afford the emission when it happens, and still now, after what was released
            # before. A parton that ends at t_em has no "now".
            energies = [E] if channel == "qq" else [E, float(np.linalg.norm(particle.p3))]
            # The number of emissions was set by the region allowed when the shell was filled. Where recoil has closed part of it
            # since, that part of the number has to go too.
            chance = min(allowed(e) for e in energies)
            if chance <= 0.0 or (chance < 1.0 and self.rng.random() >= chance):
                self.n_kin_lost += 1
                continue
            # N_0 is emitted around the parent's direction after the recoils of all earlier emissions, at the emission or, with FRAME "birth", when it
            # formed: its k_perp sets the virtuality of the branching, which an axis from before those recoils would spoil.
            k = momentum(t_em, p / E)

            frame = recoil_frame(self.source_frame, self._flow_at(t_em), share)
            held = p[None] if channel == "qq" else self.path.momenta_since(t_em)
            if not self._can_afford(held, k, frame, self.kt_min if from_vacuum else mu):
                self.n_kin_lost += 1
                continue
            recoil = lambda q: medium_recoil(q, k, frame)

            # Opening angle of the pair, for angular ordering
            rest = recoil(p)
            w, E_rest = float(np.linalg.norm(k)), float(np.linalg.norm(rest))
            xi_split = 1.0 - float(np.dot(k, rest)) / max(w * E_rest, 1e-12)
            new = {"k": k, "x": x_em, "id": flavour, "first": True, "vacuum": bool(from_vacuum), "xi_max": xi_split}
            emissions.append(new)
            if channel == "qq":  # The gluon ends here, with whatever it had left in its shells
                emissions.append(dict(new, k=rest, id=-flavour, first=False))
                self.split = True
                break
            self._recoil(particle, t_em, recoil)
        return emissions

    def _left(self):
        """Expected number of gluons in every cell that has not been released."""
        return self.counts + self.n0[0][:, None, :] / self.n_phi if self.vacuum else self.counts

    def finalize(self, particle, discarded=False):
        """Write diagnostics to the particle. If discarded (thermalized, or ended in g -> q qbar), remaining positive probability is lost."""
        if discarded:
            particle.rad_N_discarded = float(np.clip(self._left(), 0.0, None).sum())
        particle.rad_N_released = float(self.N_released)
        particle.rad_N_exit = float(self.N_exit)
        particle.rad_neg_clipped = float(self.neg_clipped)
        particle.rad_neg_exit = float(self.neg_exit)
        particle.rad_n_kin_lost = int(self.n_kin_lost)
        particle.rad_turn_angle = float(self.turn_angle)
        if self.vacuum:
            particle.rad_n0_filled = float(self.n0_filled)
            particle.rad_n0_removed_source = float(self.n0_removed_source)
            particle.rad_n0_removed_ao = float(self.n0_removed_ao)
            particle.rad_n0_screened = float(self.n0_screened)
            particle.rad_neg_source = float(self.neg_source)


r"""
Shells fixed in the lab (jet.tauf.FRAME "birth").

A gluon has one momentum in the lab. What a turning parton adds to the probability of that gluon comes from another k_perp and phi relative to the parton in
every step. So the contributions of a window are added up in cells that do not turn, around the parton's direction at birth: radiation follows the
emitter until it forms, and is fixed in the lab from then on.

N_1. The spectrum of a step is evaluated around the parton's direction in that step, as for the shells that turn, and every point of the quadrature is
turned into the fixed cells, with its sign. Destructive interference then takes away gluons in the direction where it occurs. The step's density, Debye mass,
flow and energy are in what it adds.

N_0. It is the radiation of the hard scattering, and builds up around the direction in which the parton moves until it forms: it turns with
the parton. When a shell (k_perp, omega relative to the parton) has formed, c_1 tau_f after its clock started, it enters the fixed cells around the
direction at that time. Its number does not change. N_1 has no scatterings of the emitter, so their effect on N_0 is not counted twice. In orders of the opacity, N_0
stays on the axis of the hard scattering, and N_1 moves what has not formed: claude_docs/turning_emitter.md.

Windows. Every cell has its own clock, the LPM phase that its gluon has collected relative to the turning emitter,
    phase = int dt k_perp(t)^2 / (2 omega),
and is released whenever that crosses a multiple of RELEASE_PHASE: the whole window contributes to every emission. For a parton that does not turn, this is
every RELEASE_PHASE * tau_f.

Emissions. The number is Poisson, with the mean of the signed sum N_0 + N_1 in the cell. The momentum of an N_1 gluon is drawn within the cell from the signed
sum of the steps of its window at that very momentum, so the size of the cells does not smear it. The gluon appears where its own phase, since its
source, has reached the one of formation: c_1 tau_f after the source if the parton does not turn. The source is that of all shells (_source), between the opening of the
window and the centre of its scattering centres. An N_0 gluon keeps the direction that it had when it formed.

A recoil changes the parton's direction from the time of an emission on, but steps up to its release did not know of it. An N_1 gluon that appears in between is
turned with the parton.
"""


class LabShellAccumulator(ShellAccumulator):
    """
    Cumulative spectrum of a single parton in cells that are fixed in the lab. See the block comment above.

    `counts` (N_1) and `n0_cells` (N_0 that has formed; one entry per channel, and one for what Pythia's shower has made) have the shape
    (n_kperp + 2, 2 n_phi, n_omega), and k_perp, phi and omega are relative to the direction at birth. The last two rows of k_perp are what is outside of the grid of the
    spectrum, above and below. The second half of phi is the backward hemisphere. `n0` holds the N_0 that has not formed, relative to the parton.
    """

    N_TRIAL = (64, 1024, 8192)  # points within a cell from which the momentum of a gluon is drawn. More only if none of them is allowed

    def __init__(self, particle, **kw):
        super().__init__(particle, **kw)
        k_top = 1.001 * max(self.w_edges[-1] * self.energy_ratio, self.k_edges[-1])
        self.row_lo = np.concatenate([self.k_edges[:-1], [self.k_edges[-1], 0.0]])
        self.row_hi = np.concatenate([self.k_edges[1:], [k_top, self.k_edges[0]]])
        self.row_k = np.concatenate([self.k, [np.sqrt(self.k_edges[-1] * k_top), 0.5 * self.k_edges[0]]])
        self.row_edges2 = np.concatenate([[0.0], self.k_edges, [k_top]]) ** 2
        shape = (self.n_kperp + 2, 2 * self.n_phi, self.n_omega)
        self.counts = np.zeros(shape)
        self.basis = np.array(self.source_basis)  # rows: axes at birth, in the rest frame of the hard scattering

        # Momenta of the cells' centres in that frame and basis
        k, w = self.row_k[:, None, None], self.w[None, None, :] * self.energy_ratio
        phi = np.tile(self.phi, 2)[None, :, None]
        side = np.where(np.arange(2 * self.n_phi) < self.n_phi, 1.0, -1.0)[None, :, None]
        self.centre = np.stack(np.broadcast_arrays(k * np.cos(phi), k * np.sin(phi), side * np.sqrt(np.maximum(w ** 2 - k ** 2, 0.0))))
        self.centre2 = np.broadcast_to(np.maximum(w, k) ** 2, shape)
        self.straight2 = np.where(side > 0, np.broadcast_to(k ** 2, shape), self.centre2)

        # Clock of every cell: phase in the current window, and time since birth at which that opened. The parton came straight here.
        self.L = particle.t - self.t_birth
        self.live = [(-np.inf, self.e_z)]  # (time, direction from then on), as the steps have seen it: without the recoils applied later
        rate = self._phase_rate(self.e_z)
        self.phase = np.mod(rate * self.L, self.release_phase)
        self.opened = self.L - self.phase / rate

        self.steps = []         # what _density needs of every step in the medium
        self.first_step = np.zeros(shape, dtype=int)  # index of the first step in the open window of every cell
        if not self.vacuum:
            self.kt_min = 0.0
            self.channels = [("g", 21)]
            self.n0, self.n0_missing, self.neg_source = np.zeros((1, self.n_kperp, self.n_omega)), np.zeros((self.n_kperp, self.n_omega)), 0.0
            self.waiting = np.zeros((self.n_kperp, self.n_omega), dtype=bool)
        self.pending = self.n0.sum(axis=0) + self.n0_missing > 0.0  # N_0 that has not formed
        self.n0_cells = np.zeros((len(self.channels) + 1, *shape))
        # Where the N_0 in the cells came from, one entry per piece of a shell: cell, channel, k_perp shell, start and width in phi, expected number
        self.pieces = np.zeros((0, 6))

    ############
    # Geometry #
    ############
    def _turned(self, direction):
        """
        The parton's axes in the given direction as seen from the birth basis (columns: x, y, z of the parton), or None if it has not turned,
        and the factor from the omega of the cells to the one that the spectrum has for this direction. That is not 1 if the hard scattering moves.
        """
        if np.abs(direction - self.e_z).max() < 1e-12:
            return None, 1.0
        rows, _, ratio = self._axes(direction)
        return self.basis @ rows.T, self.energy_ratio / ratio

    def _phase_rate(self, direction):
        """k_perp^2 / (2 omega) [1/fm] of every cell's gluon relative to a parton that moves in this direction. In its backward hemisphere: with |k| for k_perp."""
        turned, scale = self._turned(direction)
        if turned is None:
            k2 = self.straight2
        else:
            along = np.tensordot(turned[:, 2], self.centre, axes=1)
            k2 = np.where(along > 0.0, np.maximum(self.centre2 - along ** 2, 0.0), self.centre2)
        return np.maximum(k2, 1e-12) / (2.0 * self.w * scale * _HBARC)

    def _cell(self, k, iw):
        """Flat index of the cells of momenta k, shape (3, ...), given in the birth basis, in the omega shells iw."""
        ik = np.clip(np.searchsorted(self.row_edges2, k[0] ** 2 + k[1] ** 2, side="right") - 1, 0, self.n_kperp + 1)
        iphi = np.minimum((np.mod(np.arctan2(k[1], k[0]), 2.0 * np.pi) / self.dphi).astype(int), self.n_phi - 1) + self.n_phi * (k[2] < 0.0)
        return (((ik - 1) % (self.n_kperp + 2)) * 2 * self.n_phi + iphi) * self.n_omega + iw  # below the grid is the last row

    ##############
    # Accumulate #
    ##############
    def screen(self, mu, t):
        """
        N_0 where the Debye mass is mu, at time t [fm], as for the shells that turn: the clock of a shell with k_perp < mu stops if it has not formed yet. It starts again,
        from zero, once mu is below k_perp. Cells that such a shell would fill now then get a new window, together with the N_1 that they hold.
        """
        L = t - self.t_birth
        screened = self.k_screened[:, None] < mu
        stop = screened & ~self.waiting & self.pending & (self.n0.sum(axis=0) > 0.0)
        self.n0_screened += float(self.n0[:, stop & ~self.was_screened].sum())
        self.was_screened |= stop
        lifted = self.waiting & ~screened
        self.waiting = (self.waiting | stop) & screened
        if lifted.any():
            self.clock[lifted] = L
            k2 = self._phase_rate(self.live[-1][1]) * 2.0 * self.w * _HBARC
            ik = np.searchsorted(self.k_edges ** 2, k2 * (1.0 + 1e-9)) - 1
            inside = (ik >= 0) & (ik < self.n_kperp)
            restart = inside & lifted[np.where(inside, ik, 0), np.arange(self.n_omega)[None, None, :]]
            self.phase[restart], self.opened[restart] = 0.0, L

    def accumulate(self, particle, medium, dt):
        """Add this step's spectrum [z, z + dt], turned into the fixed cells. Call BEFORE propagating the particle."""
        E, direction, temp, mu, uperp, uz, psi, E_rest = self._local_medium(particle, medium)
        turned, scale = self._turned(direction)
        # omega of the cells is scale^-1 times the one of the spectrum. The rule takes x = omega / E and the edge k_perp < omega p_T / E.
        sin_theta = self.sin_theta if turned is None else min(max(float(np.hypot(*direction[:2])), 1e-6), self.energy_ratio / scale)
        limit = self.lower_limit(mu)
        cols, x_eval, weight = self.cell_rule(E / scale, E_rest, limit, sin_theta * scale)
        if cols.size == 0:
            return
        self._add_centres(particle.t, dt, temp, E_rest / E)

        # Harmonics in phi of the spectrum, from three angles: (harmonic, k_perp slice, x)
        kperp = self.ks.ravel()
        d = aniso_rad_dist(E=E, temp=temp, t=particle.t - self.t_birth, uperp=uperp, uz=uz, x_values=x_eval, k_perp_values=kperp,
                           phi_values=np.array([0.0, 0.5 * np.pi, np.pi]), dt=dt, CR=_casimir(particle))
        even = 0.5 * (d[:, 0] + d[:, 2])
        A = np.stack([0.5 * (even + d[:, 1]), 0.5 * (d[:, 0] - d[:, 2]), 0.5 * (even - d[:, 1])])
        added = A * weight.reshape(kperp.size, x_eval.size)
        n_phi = self.n_phi if turned is None else 2 * self.n_phi
        dphi = 2.0 * np.pi / n_phi
        phi = (np.arange(n_phi) + 0.5) * dphi
        harmonics = np.stack([np.ones(n_phi), np.cos(phi - psi), np.cos(2.0 * (phi - psi))]) * dphi
        if turned is None:
            shells = added.reshape(3, self.n_kperp, self.n_ksub, cols.size, self.n_wsub).sum(axis=(2, 4))
            self.counts[:self.n_kperp, :self.n_phi, cols] += np.einsum("nkw,np->kpw", shells, harmonics)
        else:
            i, j = np.nonzero(np.any(added != 0.0, axis=0))
            iw = cols[j // self.n_wsub]
            k = self._around(turned, kperp[i, None], phi[None, :], self.w[iw, None] * self.energy_ratio)
            self.counts += np.bincount(self._cell(k, iw[:, None]).ravel(), (added[:, i, j].T @ harmonics).ravel(),
                                       self.counts.size).reshape(self.counts.shape)

        # For the density at any momentum: k_perp^2 A, continued over the kinematic edges, which are applied there
        filled = np.any(A != 0.0, axis=0)
        nodes = np.where(filled, np.arange(kperp.size)[:, None], -1)
        below = np.maximum.accumulate(nodes, axis=0)
        first = np.argmax(filled, axis=0)
        nodes = np.where(below >= 0, below, first)
        smooth = np.take_along_axis(A * kperp[None, :, None] ** 2, nodes[None], axis=1)
        self.steps.append(dict(turned=turned, scale=scale, E=E, E_rest=E_rest, limit=limit, sin_theta=sin_theta, psi=psi, x=x_eval,
                               column=np.repeat(cols, self.n_wsub), A=smooth.astype(np.float32)))

    @staticmethod
    def _around(turned, kperp, phi, omega):
        """Momenta (3, ...) in the birth basis with k_perp and phi relative to the parton's axes, see _turned. omega in the rest frame of the hard scattering."""
        z = np.sqrt(np.maximum(omega ** 2 - kperp ** 2, 0.0))
        x, y = kperp * np.cos(phi), kperp * np.sin(phi)
        return np.stack([turned[i, 0] * x + turned[i, 1] * y + turned[i, 2] * z for i in range(3)])

    def _form(self, mask, direction):
        """Move the N_0 of these shells (k_perp, omega), which has formed, into the cells around the parton's direction."""
        mask = mask & self.pending
        if not mask.any():
            return
        self.pending = self.pending & ~mask
        ik, iw = np.nonzero(mask)
        numbers = np.concatenate([self.n0, self.n0_missing[None]])[:, ik, iw]  # (channel, shell)
        self.n0, self.n0_missing = np.where(mask, 0.0, self.n0), np.where(mask, 0.0, self.n0_missing)
        turned, _ = self._turned(direction)
        n_k, n_phi = (1, self.n_phi) if turned is None else (3, 2 * self.n_phi)  # pieces of a shell
        start = np.arange(n_phi) * 2.0 * np.pi / n_phi
        if turned is None:
            cell = (ik[:, None] * 2 * self.n_phi + np.arange(n_phi)) * self.n_omega + iw[:, None]
        else:
            low = np.maximum(self.k_edges[ik], min(self.kt_min, 0.999 * self.k_edges[-1]))
            low = np.minimum(low, 0.999 * self.k_edges[ik + 1])
            kperp = low[:, None] * (self.k_edges[ik + 1] / low)[:, None] ** ((np.arange(n_k) + 0.5) / n_k)
            k = self._around(turned, kperp[:, :, None], start + np.pi / n_phi, self.w[iw, None, None] * self.energy_ratio)
            cell = self._cell(k, iw[:, None, None]).reshape(ik.size, -1)
        n = cell.shape[1]
        for channel, number in enumerate(numbers):
            piece = np.repeat(number / n, n)
            self.n0_cells[channel] += np.bincount(cell.ravel(), piece, self.counts.size).reshape(self.counts.shape)
            if channel < len(self.channels) and number.any():
                rows = np.column_stack([cell.ravel(), np.full(cell.size, channel), np.repeat(ik, n), np.tile(start, cell.size // n_phi),
                                        np.full(cell.size, 2.0 * np.pi / n_phi), piece])
                self.pieces = np.concatenate([self.pieces, rows[piece > 0.0]])

    ###########
    # Release #
    ###########
    def release_due(self, particle):
        """Release every cell whose window closed by the particle's current time. Call AFTER propagating."""
        L = particle.t - self.t_birth
        direction = self.path.p[-1] / np.linalg.norm(self.path.p[-1])  # during the step that has just ended
        self.path.update(particle)
        rate = self._phase_rate(direction)
        self.phase += rate * (L - self.L)
        self.L = L
        self._form(~self.waiting & (L >= self.clock + self.c1 * self.tauf), direction)

        due = self.phase >= self.release_phase * (1.0 - 1e-12)
        released = self._release(due, particle, at_exit=False) if due.any() else []
        self.phase[due] = np.maximum(self.phase[due] - np.floor(self.phase[due] / self.release_phase * (1.0 + 1e-12)) * self.release_phase, 0.0)
        self.opened[due] = L - self.phase[due] / rate[due]
        self._see(particle)
        return released

    def release_all(self, particle):
        """Flush every cell at medium exit. The parton goes straight on, and what has not formed until now forms around that direction."""
        self.path.update(particle)
        if self.vacuum:
            self.screen(0.0, particle.t)
        self._form(self.pending, self.path.p[-1] / np.linalg.norm(self.path.p[-1]))
        return self._release(np.ones(self.counts.shape, dtype=bool), particle, at_exit=True)

    def _see(self, particle):
        """Note the direction in which the parton goes on, for the steps from now on."""
        p = np.asarray(particle.p3, dtype=float)
        direction = p / np.linalg.norm(p)
        if np.abs(direction - self.live[-1][1]).max() > 1e-12:
            self.live.append((particle.t, direction))

    def _release(self, mask, particle, at_exit):
        """Release the given cells, N_0 and N_1 together, and apply the recoils to the particle. Returns what _release_vacuum returns."""
        n1, n0 = np.where(mask, self.counts, 0.0), np.where(mask, self.n0_cells, 0.0)
        self.counts, self.n0_cells = np.where(mask, 0.0, self.counts), np.where(mask, 0.0, self.n0_cells)
        first = self.first_step.copy()
        self.first_step[mask] = len(self.steps)
        taken = mask.ravel()[self.pieces[:, 0].astype(int)]
        pieces, self.pieces = self.pieces[taken], self.pieces[~taken]

        # Gluon channel: the two spectra interfere, so only their sum has to be positive
        total = n1 + n0[0]
        pos, neg = np.clip(total, 0.0, None), -np.clip(total, None, 0.0)
        neg_source = float(np.minimum(neg, n0[-1]).sum())
        self.neg_source += neg_source
        if at_exit:
            self.N_exit += float(pos.sum())
            self.neg_exit += float(neg.sum()) - neg_source
        else:
            self.N_released += float(pos.sum())
            self.neg_clipped += float(neg.sum()) - neg_source

        mu = self.lower_limit(self.last_mu if np.isfinite(self.last_mu) else mu_DeBye(T=config.jet.T_HRG))
        draws = []
        n = int(self.rng.poisson(pos.sum()))
        for cell in self.rng.choice(pos.size, size=n, p=(pos / pos.sum()).ravel()) if n else ():
            a, b = float(n0[0].flat[cell]), max(float(n1.flat[cell]), 0.0)
            if self.rng.random() * (a + b) < a:
                draws.append(self._draw_vacuum(pieces, cell, 0, b / (a + b)))
            else:
                draws.append(self._draw_medium(cell, first, b / (a + b), mu))
        for channel in range(1, len(self.channels)):
            number = n0[channel]
            n = int(self.rng.poisson(number.sum()))
            for cell in self.rng.choice(number.size, size=n, p=(number / number.sum()).ravel()) if n else ():
                draws.append(self._draw_vacuum(pieces, cell, channel, 0.0))
        self.n_kin_lost += sum(d is None for d in draws)  # only in cells with a vanishing allowed sliver
        return self._emit([d for d in draws if d is not None], particle, mu)

    def _draw_vacuum(self, pieces, cell, channel, share):
        """
        A vacuum emission from a cell, for _emit: from one of the pieces of the shells that have formed there. It has the parton's direction from its own
        formation time after the clock of its shell started, and is fixed in the lab from then on. With N_1 in the cell, it appears later than that, see _source.
        """
        here = pieces[(pieces[:, 0] == cell) & (pieces[:, 1] == channel)]
        _, _, ik, start, width, _ = here[self.rng.choice(len(here), p=here[:, 5] / here[:, 5].sum())]
        ik, iw = int(ik), int(cell % self.n_omega)
        drawn = self.sample_vacuum(ik, 0, iw, *self.channels[channel])
        if drawn is None:
            return None
        drawn = drawn[0], float(start + width * self.rng.random()), drawn[2]
        wait = self._formation_time(self._momentum(*drawn), self.e_z, *self.channel_masses(*self.channels[channel]))
        clock = float(self.clock[ik, iw])
        formed = max(self.t_birth + clock + wait, float(self.path.x[0][0]))
        delay = share * max(self._source(self.opened.flat[cell], 1.0) - clock, 0.0)

        def momentum(t, direction):
            p = self.path.at(formed)[1]
            return self._momentum(*drawn, p / np.linalg.norm(p))

        return formed + delay, channel, True, share, self._from_n0(drawn, channel)[0], momentum

    def _draw_medium(self, cell, first, share, mu):
        """A medium-induced emission from a cell, for _emit. first: index of the first step in the window of every cell."""
        ik, iphi, iw = np.unravel_index(cell, self.counts.shape)
        steps = self.steps[first[ik, iphi, iw]:]
        for n in self.N_TRIAL if steps else ():
            omega = np.exp(self.rng.uniform(np.log(self.w_edges[iw]), np.log(self.w_edges[iw + 1]), n))
            kperp = np.sqrt(self.rng.uniform(self.row_lo[ik] ** 2, self.row_hi[ik] ** 2, n))
            phi = self.phi_edges[iphi % self.n_phi] + self.dphi * self.rng.random(n)
            back = iphi >= self.n_phi
            density, k2 = np.array([self._density(step, iw, omega, kperp, phi, back) for step in steps]).transpose(1, 0, 2)
            total = np.clip(density.sum(axis=0), 0.0, None)
            if total.any():
                break
        else:
            return None
        i = self.rng.choice(n, p=total / total.sum())
        omega, kperp, phi = float(omega[i]), float(kperp[i]), float(phi[i])
        k = self._momentum(omega, phi, kperp)
        if back:  # mirrored at the plane across the direction at birth, in the frame of _momentum
            k = boost_momentum(k, self.source_frame)
            k = boost_momentum(k - 2.0 * (k @ self.basis[2]) * self.basis[2], -self.source_frame)

        weight, q = np.clip(density[:, i], 0.0, None), np.sqrt(k2[:, i])  # q: k_perp relative to the parton in every step
        weight /= weight.sum()
        scales = np.array([step["scale"] for step in steps])

        def allowed(E):  # The part of the window that the parton could still add at the energy E
            w_lo, w_hi = self._medium_omega_range(E, mu)
            _, _, k_lo, k2_hi, ok = kinematic_domain(omega * scales / E, E * max(self.max_boost, 1e-9), mu, u_perp=0.0)
            return float(weight[ok & (w_lo < omega * scales) & (omega * scales < w_hi) & (k_lo < q) & (q ** 2 < k2_hi)].sum())

        def momentum(t, direction):
            seen = self.live[bisect.bisect_right(self.live, t, key=lambda x: x[0]) - 1][1]
            return k if np.abs(direction - seen).max() < 1e-12 else _rotation_between(seen, direction) @ k

        return self._phase_time(k, omega, self._source(self.opened[ik, iphi, iw], share)), 0, False, share, allowed, momentum

    def _density(self, step, iw, omega, kperp, phi, back):
        """
        What a step adds at momenta in the fixed cells of omega shell iw, per ln(omega), k_perp^2 and phi of the cells, up to a common factor, and their k_perp^2
        relative to the parton in that step.
        """
        x = omega * step["scale"] / step["E"]
        w = omega * self.energy_ratio
        kz = np.sqrt(np.maximum(w ** 2 - kperp ** 2, 0.0))
        if step["turned"] is None:
            k2, angle, along, jacobian = kperp ** 2, phi - step["psi"], np.full(kperp.shape, -1.0 if back else 1.0), 1.0
        else:
            a, b, along = step["turned"].T @ np.stack([kperp * np.cos(phi), kperp * np.sin(phi), -kz if back else kz])
            k2, angle = a ** 2 + b ** 2, np.arctan2(b, a) - step["psi"]
            jacobian = np.abs(along) / np.maximum(kz, 1e-3 * w)  # d^2k_perp around the two axes, at fixed omega
        x_lo, x_hi, _, k2_max, valid = kinematic_domain(x, step["E_rest"], step["limit"], u_perp=0.0)
        ok = (valid & (x < self.x_end) & (kperp <= w) & (along > 0.0) & (k2 > step["limit"] ** 2)
              & (k2 < np.minimum(k2_max, (x * step["E"] * step["sin_theta"]) ** 2)))
        columns = np.flatnonzero(step["column"] == iw)
        out = np.zeros(kperp.shape)
        if columns.size == 0 or not ok.any():
            return out, k2
        x, k2_ok, angle = x[ok], k2[ok], angle[ok]
        ix = columns[np.argmin(np.abs(np.log(x[:, None] / step["x"][columns])), axis=1)]
        nodes = self.log_ks
        i = np.clip(np.searchsorted(nodes, 0.5 * np.log(k2_ok)) - 1, 0, nodes.size - 2)
        f = np.clip((0.5 * np.log(k2_ok) - nodes[i]) / (nodes[i + 1] - nodes[i]), 0.0, 1.0)
        A = (1.0 - f) * step["A"][:, i, ix] + f * step["A"][:, i + 1, ix]
        density = (A[0] + A[1] * np.cos(angle) + A[2] * np.cos(2.0 * angle)) / k2_ok * step["x"][ix]
        out[ok] = density * (jacobian if np.isscalar(jacobian) else jacobian[ok])
        return out, k2

    def _phase_time(self, k, omega, source):
        """
        Time [fm] at which a gluon with lab momentum k forms, whose source is at the given time since birth: where its phase relative to the turning parton
        reaches that of formation. For a parton that does not turn, _formation_time after the source. Never before the shells start.
        """
        longest = self.c1 * 2.0 * omega * _HBARC / max(self.kt_min, self.k_edges[0]) ** 2  # parallel to the parton, a gluon would never form
        t, missing = self.t_birth + source, 1.0
        i = max(bisect.bisect_right(self.live, t, key=lambda x: x[0]) - 1, 0)
        while True:
            wait = min(self._formation_time(k, self.live[i][1]), longest)
            end = self.live[i + 1][0] if i + 1 < len(self.live) else np.inf
            if t + missing * wait <= end:
                return max(float(t + missing * wait), float(self.path.x[0][0]))
            missing -= (end - t) / wait
            t, i = end, i + 1

    def _left(self):
        left = self.counts + self.n0_cells[0]
        left[:self.n_kperp, :self.n_phi] += self.n0[0][:, None, :] / self.n_phi
        return left


def radiation_shells(particle, **kw):
    """The shells of a parton for RAD_MODEL "tauf_aniso_nn", as jet.tauf.FRAME says."""
    kinds = {"birth": LabShellAccumulator, "current": ShellAccumulator}
    if config.jet.tauf.FRAME not in kinds:
        raise ValueError(f"Unknown jet.tauf.FRAME '{config.jet.tauf.FRAME}'. Use 'birth' or 'current'.")
    return kinds[config.jet.tauf.FRAME](particle, **kw)
