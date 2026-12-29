import inspect
import logging
import os
import tempfile
import weakref
from collections import Counter
from functools import lru_cache

import pythia8
import numpy as np
import fastjet
import pyhepmc

import config
import coupling
import hard_particles
import vacuum_shower
from formation import formation_point, proper_time


def opening_angle(a, b):
    """Angle (rad) between two 3-vectors."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b)))


def color_partner_angle(partons, i):
    """
    Angle between parton i and its color partner: the dipole that radiates coherently. For a gluon, the wider of its two.
    pi if there is no partner among the partons (e.g. a junction).
    """
    p = partons[i]
    angles = []
    for tag, other in ((p.col, "acol"), (p.acol, "col")):
        if tag:
            partner = next((q for q in partons if q is not p and q.status > 0 and getattr(q, other) == tag), None)
            angles.append(np.pi if partner is None else opening_angle(p.p3, partner.p3))
    return max(angles, default=np.pi)


class ApeUserHooks(pythia8.UserHooks):
    """
    Process-level rapidity cuts, plus an optional formation-time veto on final-state radiation.

    fsr_mode:
      None       no FSR hook at all (Pythia's own shower)
      "veto"     veto every emission (hard system and MPI, all flavours) that forms at proper time > tau0
      "monitor"  track and classify emissions as "veto" would, but never veto
    keep_gqq: never veto g -> q qbar. Diagnostic only, used by tests/validate_fsr_veto_pp.py.
    log: if True, append a dict per FSR emission to `emissions` (cleared for every event).

    `births` maps event-record indices of accepted FSR daughters to their birth points. The emitted parton is born at the
    formation point. The continuing parton (the quark in q -> q g, the harder gluon in g -> g g) KEEPS its birth point.
    That is a modelling choice, made to match the radiation shells, where emission never resets the parent's clock.
    Both quarks of g -> q qbar are new. `starts` does the same for the limits on the vacuum shells (see shower_start).
    """

    def __init__(self, y_min=0.0, y_max=np.inf, boost_min=0.0, boost_max=np.inf,
                 fsr_mode=None, tau0=None, c1=config.jet.tauf.C1, origin=(0.0, 0.0, 0.0, 0.0), keep_gqq=False, log=False):
        pythia8.UserHooks.__init__(self)
        if fsr_mode not in (None, "veto", "monitor"):
            raise ValueError(f"Unknown fsr_mode '{fsr_mode}'.")
        if fsr_mode is not None and tau0 is None:
            raise ValueError("The FSR formation-time veto needs tau0, the medium's initial proper time.")
        self.y_min, self.y_max = y_min, y_max
        self.boost_min, self.boost_max = boost_min, boost_max
        self.fsr_mode = fsr_mode
        self.tau0 = tau0
        self.c1 = float(c1)
        self.origin = tuple(float(a) for a in origin)
        self.keep_gqq = keep_gqq
        self.log = log
        self.births = {}
        self.starts = {}
        self.fsr_counts = Counter()
        self.emissions = []
        self._pythia = None  # weak reference, set by attach(): Pythia already owns a reference to its hooks

    def attach(self, pythia_process):
        self._pythia = weakref.ref(pythia_process)
        return pythia_process.setUserHooksPtr(self)

    #################
    # Process level #
    #################
    # Allow process cross section to be modified...
    def canModifySigma(self):
        return True

    # ...which gives access to the event at the trial level, before selection.
    def multiplySigmaBy(self, sigmaProcessPtr, phaseSpacePtr, inEvent):

        # All events should be 2 -> 2, kill them if not.
        if sigmaProcessPtr.nFinal() != 2: return 0.

        # Here we do not modify 2 -> 2 cross sections.
        return 1.

    # Allow a veto after process selection.
    def canVetoProcessLevel(self):
        return True

    # Veto events that do not fit the desired requirements
    def doVetoProcessLevel(self, process):
        # New hard process: forget the previous event's shower
        self.births.clear()
        self.starts.clear()
        self.fsr_counts.clear()
        self.emissions.clear()

        # Get info
        """
        This is information about the partonic hard scattering... y() here, for example, is the boost
        """
        info = self._pythia().infoPython()

        # Ditch anything that threw an error:
        if info.getAbortPartonLevel():
            logging.warning("Pythia aborted parton level!")
            return True
        if info.tooLowPTmin():
            logging.warning("Pythia pTmin too low error!")
            return True

        # Rapidity is additive under boosts -- that's the point. Final hard scattering plane lab frame rapidity is
        # y_{lab} ~= y_{CM} +/- y_{hard}
        # where y_{CM} is the rapidity of the partonic hard scattering relative to the CM frame
        # and y_{hard} is partonic hard scattering plane boost relative in the partonic frame.

        # Get only events where the hard scattering is not strongly boosted -- cuts on y_{CM}
        abs_boost_y = np.abs(info.y())
        if abs_boost_y > self.boost_max:  # and np.abs(chosen_pt -np.abs(info.pTHat())) < pt_hat_res:
            return True  # Veto the event
        elif abs_boost_y < self.boost_min:
            return True  # Veto the event

        # Get only events where the hard scattering plane is close to mid-rapidity  -- cuts on y_{CM} +/- y_{hard}
        max_y = 0
        ids = []
        for i in range(process.size()):
            p = process[i]
            abs_y = np.abs(p.y())
            if p.isFinal():
                ids.append(p.id())
                max_y = max(max_y, abs_y)
                if abs_y > self.y_max:
                    return True  # veto
                elif abs_y < self.y_min:
                    return True  # veto
        # logging.info(f"Hard scattering boost rapidity = {info.y()}")
        selected_pThat = info.pTHat()
        final_ids_string = " + ".join(map(str, ids))
        logging.info(f"{info.id1()} + {info.id2()} to {final_ids_string}")
        logging.info(f"Hard scattering plane rapidity = {max_y}")
        logging.info(f"Hard scattering pThat = {selected_pThat}")
        return False  # accept

    #########################
    # Final-state radiation #
    #########################
    def canVetoFSREmission(self):
        return self.fsr_mode is not None

    @staticmethod
    def _origin_of(event, i):
        """
        Walk entry i back through recoil/shift copies to where the parton came from. Returns (index, kind), with kind
        "fsr" (an FSR branching), "hard" (hard process, ISR, MPI) or "decay" (a shower inside a hadron decay, which has
        no place in the parton-level lineage).
        """
        while i > 0:
            p = event[i]
            status = abs(p.status())
            if status == 51:
                return i, "fsr"
            if status > 90:
                return i, "decay"
            m1, m2 = p.mother1(), p.mother2()
            is_copy = m1 > 0 and m2 in (0, m1) and status not in (23, 33, 43) and event[m1].id() == p.id()
            if not is_copy:
                break
            i = m1
        return i, "hard"

    def birth_point(self, event, i):
        """
        Birth point (t, x, y, z) of entry i. Partons from the hard process, ISR and MPI are born at the hard vertex.
        Returns None for showers inside hadron decays.
        """
        i, kind = self._origin_of(event, i)
        if kind == "fsr":
            return self.births.get(i)
        return None if kind == "decay" else self.origin

    def shower_start(self, event, i):
        """
        Where the shower of entry i started: (scale [GeV], opening angle or None, source). The shells refill what the
        veto removed from this parton only below that scale.

        scale: the pT of the branching that made the parton, or its production scale if there was none. This is NOT
        event[i].scale(), which Pythia lowers at every accepted emission: harder emissions that were vetoed before that
        would lie above it, and nothing would refill them (11-13% of all vetoed emissions).
        angle: opening angle of the branching that made the parton, None if there was none.
        """
        i, kind = self._origin_of(event, i)
        if kind == "fsr" and i in self.starts:
            return self.starts[i]
        return event[i].scale(), None, "hard"

    def doVetoFSREmission(self, sizeOld, event, iSys, inResonance=False):
        # The daughters of the branching are the first two new entries. The third is the recoiler.
        ib, ic = sizeOld, sizeOld + 1
        b, c = event[ib], event[ic]
        birth = self.birth_point(event, b.mother1())
        if birth is None:  # Shower inside a hadron decay: leave it alone
            self.births.pop(ib, None)
            self.births.pop(ic, None)
            self.starts.pop(ib, None)
            self.starts.pop(ic, None)
            return False

        p_b = (b.e(), b.px(), b.py(), b.pz())
        p_c = (c.e(), c.px(), c.py(), c.pz())
        point = formation_point(birth, p_b, p_c, self.c1)
        b_is_boson, c_is_boson = b.id() in (21, 22), c.id() in (21, 22)
        if not (b_is_boson or c_is_boson):
            kind = "qqbar"
        else:
            kind = "photon" if 22 in (b.id(), c.id()) else "gluon"

        late = proper_time(point) > self.tau0
        if kind == "qqbar" and self.keep_gqq:
            late = False
        veto = late and self.fsr_mode == "veto"
        self.fsr_counts[("late_" if late else "early_") + kind] += 1

        if self.log:
            P = tuple(u + v for u, v in zip(p_b, p_c))
            cross = np.cross(p_b[1:], p_c[1:])
            self.emissions.append({
                "iSys": iSys, "kind": kind, "late": late, "tau": proper_time(point),
                "x": min(p_b[0], p_c[0]) / P[0],
                "kperp": float(np.linalg.norm(cross) / np.linalg.norm(P[1:])),
            })
        if veto:
            return True

        # Accepted. The emitted parton is new, the continuing one keeps its clock (modelling choice, see docstring).
        self.births[ib] = self.births[ic] = point
        mother_start = self.shower_start(event, b.mother1())
        self.starts[ib] = self.starts[ic] = (b.scale(), opening_angle(p_b[1:], p_c[1:]), "pythia_scale")
        if kind != "qqbar":
            if b_is_boson and c_is_boson:
                continuing = ib if p_b[0] >= p_c[0] else ic
            else:
                continuing = ic if b_is_boson else ib
            self.births[continuing] = birth
            self.starts[continuing] = mother_start
        return False


# Function to set up (but not initialise) a Pythia instance for the pp hard scattering
def make_hard_pythia(hooks, pThatmin=config.jet.pythia.PTHATMIN, pThatmax=config.jet.pythia.PTHATMAX,
                     do_shower=config.jet.pythia.SHOWER, type=config.jet.pythia.TYPE,
                     selection_power=config.jet.pythia.BIAS_POWER, quiet=True, seed=0,
                     isr=config.jet.pythia.ISR, mpi=config.jet.pythia.MPI, biased=True):
    """
    The only definition of the hard process: the events and their cross section (cross_section_counts) both use it, so that they
    cannot differ. biased: draw pTHat with the power selection_power, for the events. The cross section is taken without.
    """
    #################
    # Set up Pythia #
    #################
    pythia_process = pythia8.Pythia("", False)  # Print header = False
    if quiet:
        pythia_process.readString("Print:quiet = on")  # Don't print anything but the basics
        pythia_process.readString("Print:init = off")  # Don't print all of the initialization business.
        pythia_process.readString("Print:next = off")  # Don't print all of the event business when we run a new event.
    else:
        pass

    # Use seed based on time by default (0), or a specific seed as passed in the parameter
    pythia_process.readString("Random:setSeed = on")
    pythia_process.readString(f"Random:seed = {seed}")

    # # Set beam energy - in GeV
    pythia_process.readString("Beams:eCM = {}".format(config.constants.ROOT_S))

    # Set particles in each beam - defaults to proton (2212), if nothing set
    pythia_process.readString("Beams:idA = 2212")
    pythia_process.readString("Beams:idB = 2212")

    # Do the hard scattering process level stuff
    pythia_process.readString("ProcessLevel:all = on")

    # # Choose what mode for the results
    if do_shower:
        # Enable parton-level interactions -- things will happen after the hard scattering.
        pythia_process.readString("PartonLevel:all = on")
        if not isr:
            pythia_process.readString("PartonLevel:ISR = off")
        if not mpi:
            pythia_process.readString("PartonLevel:MPI = off")
        # No heavy quarks: g -> q qbar of the final-state shower has the flavours of the shells, so that veto and fill agree, and ISR and
        # MPI take no others from the proton. MPI can still make heavy pairs and onia: scattering() rejects those events.
        n_flavours = len(vacuum_shower.FLAVOURS)
        for setting in ("TimeShower:nGluonToQuark", "SpaceShower:nQuarkIn", "MultipartonInteractions:nQuarkIn"):
            pythia_process.readString(f"{setting} = {n_flavours}")
        if config.constants.ALPHA_S != "one_loop":  # The final-state shower has the coupling and the cutoff of the shells (coupling.py). ISR and MPI keep theirs
            pythia_process.readString(f"TimeShower:alphaSvalue = {coupling.RUNNING.alpha_mz}")
            pythia_process.readString(f"TimeShower:alphaSorder = {coupling.RUNNING.loops}")
            pythia_process.readString(f"TimeShower:pTmin = {config.jet.tauf.N0_KT_MIN}")
    else:
        pythia_process.readString("PartonLevel:all = off")

    # Only parton-level results, no hadronization
    pythia_process.readString("HadronLevel:all = off")

    # Choose appropriate hard processes
    if type == "dijet":  # Light quark and gluon dijets
        # Processes that yield light quarks and gluons
        pythia_process.readString("HardQCD:gg2gg = on")
        pythia_process.readString("HardQCD:gg2qqbar = on")
        pythia_process.readString("HardQCD:qg2qg = on")
        pythia_process.readString("HardQCD:qq2qq = on")
        pythia_process.readString("HardQCD:qqbar2gg = on")
        pythia_process.readString("HardQCD:qqbar2qqbarNew = on")

        # Turn off heavy-flavor
        pythia_process.readString("HardQCD:gg2ccbar = off")
        pythia_process.readString("HardQCD:qqbar2ccbar = off")
        pythia_process.readString("HardQCD:hardccbar = off")
        pythia_process.readString("HardQCD:gg2bbbar = off")
        pythia_process.readString("HardQCD:qqbar2bbbar = off")
        pythia_process.readString("HardQCD:hardbbbar = off")

    elif type == "gamma-jet":
        pythia_process.readString("PromptPhoton:qg2qgamma = on")
        pythia_process.readString("PromptPhoton:qqbar2ggamma = on")
        pythia_process.readString("PromptPhoton:gg2ggamma = on")
        # pythia_process.readString("WeakBosonAndParton:qqbar2gmZg = on")
        # pythia_process.readString("WeakBosonAndParton:qg2gmZq = on")

    # There are some other process types we should consider for other purposes.
    # pythia_process.readString("HardQCD:3parton = on")  # 3 parton kinds of processes...
    # pythia_process.readString("HardQCD:gg2ccbar = on")  # heavy quark kinds of processes...

    # Set a phase space cut for particle pT.
    '''
    The HardQCD 2->2 processes are divergent as pT -> 0, so we need some cut here.
    Note that this parton-level cut does not necessarily put a cut on jet phase space.
    intermediate parton showers, MPIs, hadronization effects, and jet finders will distort the original simple process
    '''
    pythia_process.readString("PhaseSpace:pTHatMin = {}".format(pThatmin))  # Phase space cuts are on hard process pTHat
    pythia_process.readString("PhaseSpace:pTHatMax = {}".format(pThatmax))

    # Here we bias the selection of pTHat for the process by a given power of pTHat (Here pTHat^4).
    # This is more or less equivalent to sampling from a uniform distribution in pTHat
    # and recording an appropriate true pTHat-dependent weight from a known weight distribution.
    if biased:
        pythia_process.readString("PhaseSpace:bias2Selection = on")
        pythia_process.readString(f"PhaseSpace:bias2SelectionPow = {selection_power}")

    # Set up to do a user veto and send it in.
    hooks.attach(pythia_process)

    return pythia_process


def scattering_of(event, i):
    """
    The 2 -> 2 scattering, hard or MPI, that entry i belongs to: (index of its first outgoing parton, whether i descends from an
    outgoing parton). Partons from ISR belong to the scattering that the emitting parton goes into, and are not its descendants.
    (None, False) for beam remnants. Found from the mothers, because Pythia's partonSystems is not available in Python.
    """
    while True:
        i, kind = ApeUserHooks._origin_of(event, i)
        if kind != "fsr":
            break
        i = event[i].mother1()
    status = event[i].statusAbs()
    if status in (23, 33):
        return event[event[i].mother1()].daughter1(), True
    if status == 43:
        j, passed = event[i].mother1(), set()
        while j not in passed:  # follow the incoming parton into the scattering
            if event[j].statusAbs() in (21, 31):
                return event[j].daughter1(), False
            passed.add(j)
            j = next((d for d in reversed(event[j].daughterList()) if event[d].status() < 0 and event[d].statusAbs() != 43), j)
    return None, False


def source_frames(event):
    """
    Velocity of the rest frame of the scattering that every final entry comes from, {index: (v_x, v_y, v_z)}: that of the total
    momentum of all that its two outgoing partons have become. Zero, the lab, for beam remnants.
    """
    scatterings = {i: scattering_of(event, i) for i in range(event.size()) if event[i].status() > 0}
    totals = {}
    for i, (key, outgoing) in scatterings.items():
        if outgoing:
            p = event[i]
            totals[key] = totals.get(key, 0.0) + np.array([p.e(), p.px(), p.py(), p.pz()])
    return {i: tuple(float(v) for v in totals[key][1:] / totals[key][0]) if key in totals else (0.0, 0.0, 0.0)
            for i, (key, _) in scatterings.items()}


def disallowed(record):
    """PID of the first entry of the event record that a hard event may not have (hard_particles.allowed_in_event), or None."""
    return next((p.id() for p in record if not hard_particles.allowed_in_event(p.id(), p.status())), None)


def ape_partons(record, hooks, origin):
    """
    Convert a Pythia event record to a list of hard_particles.Particle, one per entry. With the formation-time veto on,
    each parton starts at its birth point and carries the limits for its vacuum shells (see ApeUserHooks.shower_start) and the
    frame of its scattering.
    """
    veto = hooks.fsr_mode == "veto"
    frames = source_frames(record) if veto else {}
    particles = []
    for i in range(record.size()):
        # Release time of Pythia's emissions: their formation point, at c1 * tau_f after the parent's birth.
        # TODO: provisional choice, may change (see claude_docs/tauf_vacuum_shower.md).
        birth = (hooks.birth_point(record, i) if veto else None) or origin
        p = hard_particles.Particle.from_pythia(record[i], t=birth[0], x=birth[1], y=birth[2], z=birth[3], tag=i)
        if veto and p.status > 0:
            p.kt_max, angle, p.ceiling_source = hooks.shower_start(record, i)
            p.source_frame = frames[i]
            p.xi_max = np.nan if angle is None else 1.0 - np.cos(angle)
        particles.append(p)
    for i, p in enumerate(particles):  # No Pythia branching: angular ordering starts from the color partner
        if np.isnan(p.xi_max):
            p.xi_max = 1.0 - np.cos(color_partner_angle(particles, i))
    return particles


def rotate_to_axis(process, record, hooks, phi_axis):
    """
    Rotate a whole event about the beam, in place, so that the axis of its hard scattering has the azimuth phi_axis: record, the
    event record that is used, and the birth points in hooks. Returns the angle of the rotation.

    The axis is that of the two outgoing partons of the hard process, which are back to back: before recoil from initial-state
    radiation, primordial k_T and the shower, so later partons and jets are spread around it. Its two ends are equivalent, and the
    rotation is the smaller of the two that are possible, at most pi / 2. So Pythia's random azimuth still decides which parton
    goes which way, and neither is preferred.
    """
    outgoing = next(i for i in range(process.size()) if process[i].isFinal())
    angle = float(np.remainder(phi_axis - process[outgoing].phi() + np.pi / 2, np.pi) - np.pi / 2)
    record.rot(0.0, angle)
    cos, sin = np.cos(angle), np.sin(angle)
    _, x0, y0, _ = hooks.origin
    for i, (t, x, y, z) in hooks.births.items():
        dx, dy = x - x0, y - y0
        hooks.births[i] = (t, float(x0 + cos * dx - sin * dy), float(y0 + sin * dx + cos * dy), z)
    return angle


def make_hard_hooks(y_min=config.jet.pythia.RAP_MIN, y_max=config.jet.pythia.RAP_MAX,
                    boost_min=config.jet.pythia.BOOST_MIN, boost_max=config.jet.pythia.BOOST_MAX,
                    fsr_tauf_veto=config.jet.pythia.FSR_TAUF_VETO, fsr_tauf_c1=config.jet.tauf.C1, tau0=None):
    """The hooks of the hard scattering: its cuts, and the veto on final-state radiation that forms later than tau0 [fm]."""
    return ApeUserHooks(y_min=y_min, y_max=y_max, boost_min=boost_min, boost_max=boost_max,
                        fsr_mode="veto" if fsr_tauf_veto else None, tau0=tau0, c1=fsr_tauf_c1)


HOOK_SETTINGS = frozenset(inspect.signature(make_hard_hooks).parameters)


def hard_pythia(seed=config.mode.SEED, **process):
    """
    A Pythia for the hard scattering, not initialized, and its hooks. process: the arguments of make_hard_hooks and
    make_hard_pythia that differ from the configuration.
    """
    hooks = make_hard_hooks(**{k: v for k, v in process.items() if k in HOOK_SETTINGS})
    return make_hard_pythia(hooks, seed=seed, **{k: v for k, v in process.items() if k not in HOOK_SETTINGS}), hooks


@lru_cache(maxsize=None)
def _initialized_hard_pythia(**process):
    """
    An initialized hard_pythia. Initialization takes much longer than an event, so there is only one per choice of settings, and
    scattering() sets the seed of every event. Returned events refer to it: never discard it.
    """
    pythia_process, hooks = hard_pythia(**process)
    pythia_process.init()
    return pythia_process, hooks


def next_hard_event(pythia_process):
    """
    The next event that passes the cuts of the hooks: (event record, PID of an entry that a hard event may not have, or None).
    Events with such an entry are to be left out, by scattering() and in the cross section alike.
    """
    while not pythia_process.next():
        pass
    # The event record is empty without the parton level: then the process record
    record = pythia_process.event if pythia_process.event.size() else pythia_process.process
    return record, disallowed(record)


def _with_tau0(process):
    """Without Pythia's shower there is nothing to veto, so its tau0 does not matter: any value, if there is none."""
    return process if process.get("do_shower", config.jet.pythia.SHOWER) else {"tau0": 0.0, **process}


# Settings without influence on the cross section
_NOT_PROCESS_SETTINGS = ("Random:", "Print:", "Init:show", "Next:number", "PhaseSpace:bias2Selection")


def process_settings(**process):
    """
    What defines the hard process and its cross section, as a dict: all settings of Pythia that are not its defaults, its version, the
    cuts of the hooks and the species that are allowed. Not the seed and the bias of pTHat, which have no influence. Without Pythia's shower, its veto is
    left out too. A cross section is only valid for events with the same settings (cross_section.py).
    """
    pythia_process, hooks = hard_pythia(**_with_tau0(process))
    handle, path = tempfile.mkstemp(suffix=".cmnd")
    os.close(handle)
    try:
        if not pythia_process.settings.writeFile(path, False):  # only what was changed
            raise RuntimeError("Pythia could not write its settings.")
        with open(path) as f:
            lines = [line.split("=", 1) for line in f if "=" in line and not line.lstrip().startswith("!")]
    finally:
        os.unlink(path)
    settings = {k.strip(): v.strip() for k, v in lines if not k.strip().startswith(_NOT_PROCESS_SETTINGS)}
    settings["version"] = f"{pythia_process.settings.parm('Pythia:versionNumber'):.3f}"
    settings["cuts"] = {k: str(float(getattr(hooks, k))) for k in ("y_min", "y_max", "boost_min", "boost_max")}
    settings["species"] = sorted(hard_particles._PARTICLE_SPECIES)
    if pythia_process.settings.flag("PartonLevel:all") and hooks.fsr_mode is not None:
        settings["fsr_veto"] = {"tau0": str(float(hooks.tau0)), "c1": str(hooks.c1)}
    return settings


def cross_section_counts(n_accepted, seed, n_total=None, **process):
    """
    One independent piece of the cross section of the hard process, a dict of sums for cross_section.combine:
        tried, sigma_total, sigma_total_err   phase-space points, and Pythia's cross section [mb] without the cuts of the hooks from them
        selected, accepted, allowed           scatterings selected without cuts, those that pass the cuts, and those that scattering() would return
    from n_total events without cuts (default 10 n_accepted) and n_accepted events with them. process: as in scattering().

    Without the bias of pTHat, unlike the events. sigmaGen of a biased Pythia is wrong with cuts in the hooks: it is the cross section without them times
    accepted / selected, where the events are counted without their weights. The bias favours high pTHat, which passes the
    cuts on rapidity more often, so sigmaGen comes out too large, by up to a factor 10 (claude_docs/production_analysis_notes.md).
    """
    # The cross section before the cuts does not depend on Pythia's shower
    total, _ = hard_pythia(seed=seed, **{**process, "y_min": 0.0, "y_max": np.inf, "boost_min": 0.0, "boost_max": np.inf,
                                         "do_shower": False, "biased": False, "tau0": 0.0})
    total.init()
    for _ in range(n_total or 10 * n_accepted):
        next_hard_event(total)
    info = total.infoPython()
    counts = {"tried": info.nTried(), "sigma_total": info.sigmaGen(), "sigma_total_err": info.sigmaErr()}

    pythia_process, _ = hard_pythia(seed=seed % 900_000_000 + 1, **{**_with_tau0(process), "biased": False})
    pythia_process.init()
    allowed = sum(next_hard_event(pythia_process)[1] is None for _ in range(n_accepted))
    info = pythia_process.infoPython()  # a copy: only valid for the events so far
    return {**counts, "selected": info.nSelected(), "accepted": n_accepted, "allowed": allowed}


# Function to generate a pp hard scattering
def scattering(t=config.soft_transport.all.TAU_FS, x=0, y=0, z=0, pythia_event=False, seed=0, phi_axis=None, **process):
    """
    process: settings of the hard process that differ from the configuration, the arguments of make_hard_hooks and make_hard_pythia.

    With fsr_tauf_veto, FSR that forms later than the medium's initial proper time tau0 [fm] is vetoed, and each parton
    starts at its own birth point instead of the hard vertex (t, x, y, z). See ApeUserHooks.

    phi_axis: azimuth [rad] of the axis of the hard scattering, in the lab. The event of the same seed is rotated as a whole, see
    rotate_to_axis. None: as Pythia made it, with a random azimuth.
    """
    pythia_process, hooks = _initialized_hard_pythia(**process)
    hooks.origin = tuple(float(a) for a in (t, x, y, z))
    if seed != 0:  # 0: go on with the random numbers of the last event
        pythia_process.rndm.init(int(seed))

    # Iterate until getting a satisfactory hard process: only particles we can handle. Incoming and intermediate ones too: all become Particles
    while True:
        record, bad = next_hard_event(pythia_process)
        if bad is None:
            break
        logging.debug(f"Disallowed particle: {bad}, skipping the event.")

    ################################
    # Package and output particles #
    ################################
    # pythia_process.event.list()  # List the event that we accepted
    weight = pythia_process.infoPython().weight()

    # Shut down if we failed to produce any particles
    if record.size() == 0:
        raise Exception("No particles found in event!")

    if phi_axis is not None:
        rotate_to_axis(pythia_process.process, record, hooks, phi_axis)

    # Create a list of ape hard_particles.Particle objects
    output_particles = ape_partons(record, hooks, origin=(t, x, y, z))

    # Make an ape hard_particles.EventRecord object
    info = pythia_process.infoPython()
    # Not Pythia's sigmaGen, which is wrong for a biased process with cuts: the cross section comes from cross_section.py
    metadata = {"pTHat": info.pTHat()}
    if hooks.fsr_mode == "veto":
        metadata["fsr_tauf_counts"] = dict(hooks.fsr_counts)  # "early_*" emissions were kept, "late_*" vetoed
    ape_event = hard_particles.EventRecord(particles=output_particles, weight=weight, meta=metadata,
                                           event_tau0=t, event_x0=x, event_y0=y, event_etas0=z)

    if pythia_event:
        return ape_event, weight, pythia8.Event(record)  # a copy: the next event overwrites the record
    else:
        return ape_event, weight


# Function to take a list of particles and rotate the entire group by a random angle phi.
def phi_sample_embed(particles, weight):
    # Rotate the entire group by a random angle phi

    return particles, weight


@lru_cache(maxsize=None)
def _initialized_hadronizer(quiet):
    """A Pythia that only hadronizes. Initialized once, see _initialized_hard_pythia."""
    pythia_had = pythia8.Pythia("", False)  # Print header = False
    if quiet:
        pythia_had.readString("Print:quiet = on")  # Don't print anything but the basics
        pythia_had.readString("Print:init = off")  # Don't print all of the initialization business.
        pythia_had.readString("Print:next = off")  # Don't print all of the event business when we hadronize.

    # Use seed based on time
    pythia_had.readString("Random:setSeed = on")
    pythia_had.readString("Random:seed = 0")

    # Only do the hadron level stuff
    pythia_had.readString("ProcessLevel:all = off")
    pythia_had.readString("PartonLevel:all = off")
    pythia_had.readString("HadronLevel:all = on")

    # Don't allow pi^0 to decay:
    # pythia_had.readString("111:mayDecay = off")

    # Allow color reconnection in hadronization
    # pythia_had.readString("ColourReconnection:forceHadronLevelCR = on")

    # Event checks that enforce conservation of momentum and such in the event
    pythia_had.readString("Check:event = off")

    # Event checks that ensure mothers and daughters match
    pythia_had.readString("Check:history = off")

    # Tell Pythia to "do the thing" (run with the configurations above)
    pythia_had.init()
    return pythia_had


def _partons_to_pythia(ape_event: hard_particles.EventRecord, seed, quiet):
    """
    The hadronizer, with its seed set unless it is 0 (then it goes on with the random numbers of the last event), and the
    partons of ape_event as a Pythia event, a copy. Colors must already be assigned.
    """
    pythia_had = _initialized_hadronizer(quiet)  # first seed based on time
    if seed != 0:
        pythia_had.rndm.init(int(seed))

    pythia_had.event.clear()  # Completely clears the event record, including the 0th "event as a whole" particle
    for p in ape_event.particles:  # Includes the 0th "event as a whole" particle
        scalein = 0.0 if p.scalein is None else float(p.scalein)
        pythia_had.event.append(
            id=int(p.id),
            status=int(p.status),  # typical: outgoing parton for hadronization input
            col=int(p.col),
            acol=int(p.acol),
            px=float(p.px),
            py=float(p.py),
            pz=float(p.pz),
            e=float(p.E0),  # uses on-shell energy with Pythia mass
            m=float(p.m0),  # uses Pythia's masses
            scaleIn=scalein,
            mother1=int(p.mother1),  # The particle's previous index, or the emitter's index
            mother2=int(p.mother2),
            daughter1=int(p.daughter1),
            daughter2=int(p.daughter2)
        )
    return pythia_had, pythia8.Event(pythia_had.event)


def hadronizations(ape_event: hard_particles.EventRecord, seed=0, quiet=True):
    """
    Hadronize the partons of ape_event again and again: yields (success, event) for every attempt. Every attempt starts from
    the partons. The event record is built only once, which takes longer than a hadronization.

    The event is the hadronizer's own and is overwritten by the next attempt: copy it to keep it, pythia8.Event(event).
    seed: of the first attempt, see _partons_to_pythia.
    """
    pythia_had, partons = _partons_to_pythia(ape_event, seed, quiet)
    while True:
        pythia_had.event = partons  # copies
        yield pythia_had.next(), pythia_had.event


# Function to hadronize a list of particles already including colors and anticolors and get pythia event
def ape_to_pythia(ape_event: hard_particles.EventRecord,
                  seed=0, hadronize=True, quiet=True, max_attempts=1000):
    """
    String hadronization of the partons of ape_event: returns (hadrons, success), after up to max_attempts attempts.
    With hadronize=False, returns the partons as a Pythia event. Returned events are copies.
    """
    logging.info('Preparing final state Pythia event...')
    if not hadronize:
        logging.info('Skipping Pythia string hadronization...')
        return _partons_to_pythia(ape_event, seed, quiet)[1]

    logging.info('Running Pythia string hadronization...')
    for _, (event_success, event) in zip(range(max_attempts), hadronizations(ape_event, seed, quiet)):
        if event_success:
            break
    logging.debug("Hadronization Event Check Success: {}".format(event_success))
    logging.info('Hadronization complete.')
    return pythia8.Event(event), event_success  # a copy: the next call overwrites the event


def pythia_to_fastjet(pythia_had: pythia8.Event, rap_max: float=1.5, R: float=0.4, pTmin: float=0.0):
    """
    Function to convert a pythia event to a group of fastjet pseudojets.

    Parameters
    ----------
    pythia_had : pythia8.Event to pull particles from
    rap_max : maximum absolute value of rapidity to consider
    R : Jet radius to consider
    pTmin : minimum pT to consider
    """
    # Collect particles fitting cuts as fastjet.PseudoJet objects
    particles = []
    for p in pythia_had.particles():
        # Filter
        if not p.isFinal(): continue  # Only consider final state particles
        # if not p.isCharged(): continue  # Only consider charged particles
        if np.abs(p.y()) > rap_max: continue  # Rapidity cut
        if p.pT() < pTmin: continue  # Particle pT cut

        # Append
        particles.append(fastjet.PseudoJet(p.px(), p.py(), p.pz(), p.e()))  # px, py, pz, E

    # Jet algorithm definition
    jet_def = fastjet.JetDefinition(fastjet.antikt_algorithm, R)
    logging.info("Jetfinding using FastJet algorithm: {}".format(jet_def))

    # Find jets
    jets = jet_def(particles)

    return jets


def pythia_to_hepmc(pythia_event: pythia8.Event, event_no=0, vx=None, vy=None, vz=None, vt=None, weight=1.0,
                    run_info=None):
    """
    Function to convert a pythia event to a HepMC3 event, preserving parentage, using pyhepmc.

    This function manually creates vertices from mother-daughter relationships to avoid
    vertex counting bugs in pyhepmc.from_hepevt().

    Parameters
    ----------
    pythia_event : pythia8.Event
        The Pythia event record to convert
    event_no : int
        Event number for the HepMC event
    vx, vy, vz, vt : float, optional
        Vertex position (x, y, z, t) for all particles, in mm (HepMC3's unit; Pythia's too). If None, origin is used.
    weight : float
        The event's weight, named "pythia".
    run_info : pyhepmc.GenRunInfo, optional
        Shared by the events of one file, so that it is written once. It must name the weight "pythia". Default: a new one.

    Returns
    -------
    pyhepmc.GenEvent
        HepMC3 event with proper vertex structure
    """
    # Get a list of the particles
    particles = pythia_event.particles()

    # Create HepMC3 event
    hepmc_event = pyhepmc.GenEvent()
    hepmc_event.event_number = event_no

    # Set event info properties
    event_info_object = pyhepmc.GenEventData()
    event_info_object.event_pos = pyhepmc.FourVector(t=vt, x=vx, y=vy, z=vz)
    # read_data sets the units too, by default MeV: Pythia's momenta are in GeV, its positions in mm.
    event_info_object.momentum_unit = pyhepmc.Units.GEV
    event_info_object.length_unit = pyhepmc.Units.MM
    hepmc_event.read_data(event_info_object)

    # Set run info properties
    if run_info is None:
        run_info_object = pyhepmc.GenRunInfo()
        run_info_object.weight_names = ["pythia"]
    else:
        run_info_object = run_info

    # Attach to event object
    hepmc_event.run_info = run_info_object

    # Set weight
    hepmc_event.set_weight(name=str('pythia'), value=float(weight))

    # First pass: create all HepMC particles
    hepmc_particles = []
    for pythia_idx, p in enumerate(particles):

        # Skip the first element (represents event as a whole)
        if pythia_idx == 0: continue

        # Create HepMC particle
        hepmc_particle = pyhepmc.GenParticle()
        hepmc_particle.pid = p.id()
        hepmc_particle.momentum = pyhepmc.FourVector(p.px(), p.py(), p.pz(), p.e())
        hepmc_particle.status = p.statusHepMC()
        hepmc_particle.generated_mass = p.m0()

        # Append to list of particles for later access
        hepmc_particles.append(hepmc_particle)

    # Track which vertices have been created for each mother pair in a dictionary, with the keys as (mother1, mother2)
    # Each key corresponds to a vertex object
    mother_pair_to_vertex = {}

    # Second pass: build vertices from mother-daughter relationships
    for pythia_idx, p in enumerate(particles):
        # Skip the first element (represents event as a whole)
        if pythia_idx == 0: continue

        mother1 = int(p.mother1())
        mother2 = int(p.mother2())

        # Normalize mother pair (always order them consistently)
        if mother1 == 0 and mother2 == 0:
            mother_pair = (0, 0)  # Primary vertex
        elif mother1 == 0:
            mother_pair = (0, mother2)
        elif mother2 == 0:
            mother_pair = (mother1, 0)
        else:
            mother_pair = (min(mother1, mother2), max(mother1, mother2))

        # Create vertex if it doesn't exist
        if mother_pair not in mother_pair_to_vertex:


            # Add mothers as incoming particles to this vertex
            if mother_pair == (0, 0):
                pass  # No vertex that generates the beam particles
            else:
                decay_vertex = pyhepmc.GenVertex()
                # decay_vertex.position = pyhepmc.FourVector(vx, vy, vz, vt)
                decay_vertex.status = 0 if mother_pair == (0, 0) else 1  # 0 for primary, 1 for decay
                hepmc_event.add_vertex(decay_vertex)
                mother_pair_to_vertex[mother_pair] = decay_vertex

                # Add actual mothers for decay vertices
                if mother1 > 0:
                    mother1_particle = hepmc_particles[mother1 - 1]  # bump one for Pythia indexing
                    decay_vertex.add_particle_in(mother1_particle)

                # Now treat other mothers according to cases
                # see Pythia docs (https://pythia.org//latest-manual/ParticleProperties.html):

                # Recoil effect or something
                if mother1 > 0 and mother1 == mother2:
                    pass  # Already handled above

                # A string fragmentation
                elif (mother2 > 0 and mother2 != mother1
                      and p.statusAbs() in [81, 82, 83, 84, 85, 86, 101, 102, 103, 104, 105, 106]):
                    for index in range(mother1 + 1, mother2 + 1):  # This is the start and stop index
                        mother2_particle = hepmc_particles[index - 1]  # bump one for Pythia indexing
                        decay_vertex.add_particle_in(mother2_particle)

                # Two truly different mothers
                elif mother2 > 0 and mother2 != mother1:
                    mother2_particle = hepmc_particles[mother2 - 1]  # bump one for Pythia indexing
                    decay_vertex.add_particle_in(mother2_particle)

        # Add this particle as outgoing from the vertex
        if mother_pair != (0, 0):
            decay_vertex = mother_pair_to_vertex[mother_pair]
            decay_vertex.add_particle_out(hepmc_particles[pythia_idx - 1])

    return hepmc_event


