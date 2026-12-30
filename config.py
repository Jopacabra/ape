import ast
import math
import operator
import yaml
import os
import logging
import warnings

from run_setup import PLOTS as _PLOTS

############################################################
# See config.yml for descriptions of configuration options #
############################################################
# Get location of config.py and config.yml
project_path = os.path.dirname(os.path.realpath(__file__))

class StopConfiguring(Exception):
    """ Raise to stop configuring """

# Read config file and parse settings. The environment variable APE_CONFIG overrides the usual places, for workflows that bring their
# own fixed configuration (coupling_fit/).
try:
    with open(os.environ.get('APE_CONFIG') or '/srv/scratch/user_config.yml', 'r') as ymlfile:  # New location where htcondor will put input files
        logging.info('Using user edited config file')
        # Note the usage of yaml.safe_load()
        # Using yaml.load() exposes the system to running any Python commands in the config file.
        cfg = yaml.safe_load(ymlfile)
        CONFIG_PATH = os.path.abspath(ymlfile.name)  # The file read: evolve_jet.py copies it to the run directory
except:
    if os.environ.get('APE_CONFIG'):
        raise  # Never fall back to another configuration than the one asked for
    try:
        with open(project_path + '/user_config.yml', 'r') as ymlfile:
            logging.info('Using user edited config file')
            # Note the usage of yaml.safe_load()
            # Using yaml.load() exposes the system to running any Python commands in the config file.
            cfg = yaml.safe_load(ymlfile)
            CONFIG_PATH = os.path.abspath(ymlfile.name)
    except:
        logging.error("No config file. Please provide user_config.yml.")
        print("No config file. Please provide user_config.yml.")

        raise StopConfiguring("No config file. Please provide user_config.yml. Ending run...")


def angle(value):
    """
    An angle [rad] of the config file: a number, or an arithmetic expression of numbers and pi such as 3.14/2 or -3*pi/4, which
    YAML reads as a string. None (or "None") stays None. Raises ValueError for anything else.
    """
    if value is None or value == 'None':
        return None
    operators = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
                 ast.UAdd: operator.pos, ast.USub: operator.neg}

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.Name) and node.id == 'pi':
            return math.pi
        if isinstance(node, ast.BinOp) and type(node.op) in operators:
            return operators[type(node.op)](evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in operators:
            return operators[type(node.op)](evaluate(node.operand))
        raise ValueError("not a number, pi, or + - * / of them")

    try:
        result = float(evaluate(ast.parse(str(value).strip(), mode='eval').body))
        if not math.isfinite(result):
            raise ValueError("not finite")
    except (ValueError, SyntaxError, ArithmeticError) as error:
        raise ValueError(f"{value!r} is not an angle in radians. Use a number or an expression such as 3.14/2 or pi/4.") from error
    return result


# Mode configuration
class mode:
    try:
        SEED = int(cfg['mode']['SEED'])
        SEED_SET = True
    except:
        logging.info("No seed provided. Using random seed.")
        import random
        SEED = random.randint(0, 900000000)  # 900 million seeds -- pythia limitation
        SEED_SET = False  # evolve_jet.py then takes the seed of a SLURM job array, see run_setup.run_seed

    VARY_POINT = bool(cfg['mode']['VARY_POINT'])
    HARD_AXIS = angle(cfg['mode'].get('HARD_AXIS', None))  # Optional. [rad] Azimuth of the hard scattering's axis in the lab. None: random
    KEEP_EVENT = bool(cfg['mode']['KEEP_EVENT'])
    WRITE_DATAFRAME = bool(cfg['mode']['WRITE_DATAFRAME'])
    EVENT = str(cfg['mode']['EVENT'])
    NUM_HARD = int(cfg['mode']['NUM_HARD'])
    MAX_WORKERS = int(cfg['mode']['MAX_WORKERS'])
    PARALLEL_EVENTS = bool(cfg['mode'].get('PARALLEL_EVENTS', False))  # Optional
    WRITE_HEPMC = bool(cfg['mode']['WRITE_HEPMC'])
    HEPMC_GZIP = bool(cfg['mode'].get('HEPMC_GZIP', False))  # Optional
    class BRICK:
        # The medium of EVENT "brick" and "BI-brick". Optional block -- defaults apply if absent from user_config.yml.
        _c = cfg['mode'].get('BRICK', None) or {}
        T = None if _c.get('T') is None else float(_c['T'])  # [GeV] None: 0.5 for "brick", 0.4 for "BI-brick"
        RMAX = float(_c.get('RMAX', 5.0))  # [fm]
        U = float(_c.get('U', 0.0))
        TAU0 = float(_c.get('TAU0', 0.5))  # [fm]
        RESOLUTION = int(_c.get('RESOLUTION', 10))
    class PLOTS:
        # Plots of the hard events. Optional block -- defaults apply if absent from user_config.yml. The command line of evolve_jet.py replaces them.
        _c = cfg['mode'].get('PLOTS', None) or {}
        SHOW = _c.get('SHOW', None) or ()
        SAVE = _c.get('SAVE', None) or ()
        SHOW, SAVE = ((plots,) if isinstance(plots, str) else tuple(plots) for plots in (SHOW, SAVE))
        if not {*SHOW, *SAVE} <= {*_PLOTS}:
            raise ValueError(f"mode.PLOTS.SHOW and SAVE must be lists of {', '.join(_PLOTS)}, not {_c.get('SHOW')!r} and {_c.get('SAVE')!r}.")
        MAX_SAVED = int(_c.get('MAX_SAVED', 100))
        if MAX_SAVED < 0:
            raise ValueError(f"mode.PLOTS.MAX_SAVED must be 0 or more, not {MAX_SAVED}.")
    LOG_LEVEL = str(cfg['mode']['LOG_LEVEL'])
    if LOG_LEVEL == "INFO":
        LOG_LEVEL = logging.INFO
    elif LOG_LEVEL == "DEBUG":
        LOG_LEVEL = logging.DEBUG

# Soft sector transport model configuration
class soft_transport:
    class all:
        GRID_STEP = float(cfg['soft_transport']['all']['GRID_STEP'])
        GRID_MAX = float(cfg['soft_transport']['all']['GRID_MAX'])
        TIME_STEP = float(cfg['soft_transport']['all']['TIME_STEP'])
        TAU_FS = float(cfg['soft_transport']['all']['TAU_FS'])

    class trento:
        NORM = float(cfg['soft_transport']['trento']['NORM'])
        PROJ1 = str(cfg['soft_transport']['trento']['PROJ1'])
        PROJ2 = str(cfg['soft_transport']['trento']['PROJ2'])
        NUCLEON_WIDTH = float(cfg['soft_transport']['trento']['NUCLEON_WIDTH'])
        CROSS_SECTION = float(cfg['soft_transport']['trento']['CROSS_SECTION'])
        P = float(cfg['soft_transport']['trento']['P'])
        K = float(cfg['soft_transport']['trento']['K'])
        V = float(cfg['soft_transport']['trento']['V'])
        NC = int(cfg['soft_transport']['trento']['NC'])
        DMIN = float(cfg['soft_transport']['trento']['DMIN'])

        try:
            BMIN = float(cfg['soft_transport']['trento']['BMIN'])
        except ValueError:
            BMIN = None
        try:
            BMAX = float(cfg['soft_transport']['trento']['BMAX'])
        except ValueError:
            BMAX = None

    class hydro:
        T_SWITCH = float(cfg['soft_transport']['hydro']['T_SWITCH'])
        ETAS_MIN = float(cfg['soft_transport']['hydro']['ETAS_MIN'])
        ETAS_SLOPE = float(cfg['soft_transport']['hydro']['ETAS_SLOPE'])
        ETAS_CURV = float(cfg['soft_transport']['hydro']['ETAS_CURV'])
        ZETAS_MAX = float(cfg['soft_transport']['hydro']['ZETAS_MAX'])
        ZETAS_WIDTH = float(cfg['soft_transport']['hydro']['ZETAS_WIDTH'])
        ZETAS_T0 = float(cfg['soft_transport']['hydro']['ZETAS_T0'])

    class frzout:
        MIN_SAMPLES = int(cfg['soft_transport']['frzout']['MIN_SAMPLES'])
        MAX_SAMPLES = int(cfg['soft_transport']['frzout']['MAX_SAMPLES'])
        MIN_PARTICLES = int(cfg['soft_transport']['frzout']['MIN_PARTICLES'])


# Running coupling (coupling.py), and the lowest infrared cutoff of N_0 [GeV] it allows. The poles are at 0.33 and 0.38 GeV. At two loops, Pythia's shower
# finds 0.60 GeV too low and accepts 0.65; below, ape's hook would reject every event.
_ALPHA_S = str(cfg['global_constants'].get('ALPHA_S', 'two_loop'))
_N0_KT_FLOORS = {'one_loop': 0.4, 'two_loop': 0.65}
if _ALPHA_S not in _N0_KT_FLOORS:
    raise ValueError(f"Unknown global_constants.ALPHA_S '{_ALPHA_S}'. Use 'one_loop' or 'two_loop'.")


# Jet configuration
class jet:
    TAU_PROD = float(cfg['jet']['TAU_PROD'])
    class pythia:
        TYPE = str(cfg['jet']['pythia']['TYPE'])
        PTHATMIN = float(cfg['jet']['pythia']['PTHATMIN'])
        PTHATMAX = float(cfg['jet']['pythia']['PTHATMAX'])
        BIAS_POWER = int(cfg['jet']['pythia']['BIAS_POWER'])
        SHOWER = bool(cfg['jet']['pythia']['SHOWER'])
        ISR = bool(cfg['jet']['pythia'].get('ISR', True))  # Optional. Initial-state radiation, only with SHOWER
        MPI = bool(cfg['jet']['pythia'].get('MPI', True))  # Optional. Multiparton interactions, only with SHOWER
        RAP_MIN = float(cfg['jet']['pythia']['RAP_MIN'])
        RAP_MAX = float(cfg['jet']['pythia']['RAP_MAX'])
        BOOST_MIN = float(cfg['jet']['pythia']['BOOST_MIN'])
        BOOST_MAX = float(cfg['jet']['pythia']['BOOST_MAX'])
        # Formation-time veto on final-state radiation. Optional -- defaults apply if absent from user_config.yml.
        FSR_TAUF_VETO = bool(cfg['jet']['pythia'].get('FSR_TAUF_VETO', False))
        if 'FSR_TAUF_C1' in cfg['jet']['pythia']:
            warnings.warn("jet.pythia.FSR_TAUF_C1 was removed and is ignored: jet.tauf.C1 (default 0.6) now also sets the seam with Pythia's shower.")
    DT = float(cfg['jet']['DT'])
    T_HRG = float(cfg['jet']['T_HRG'])
    K_F_DRIFT = float(cfg['jet']['K_F_DRIFT'])
    RAP_MAX_EVOLVE = float(cfg['jet']['RAP_MAX_EVOLVE'])
    class thermalization:
        # Optional block -- defaults apply if absent from user_config.yml.
        _c = cfg['jet'].get('thermalization', None) or {}
        # On by default with the elastic models that are expanded in q / E, which are not valid for soft partons
        ENABLED = bool(_c.get('ENABLED', str(cfg['jet']['COL_MODEL']) in ('flow', 'flow_sampled')))
        PU_OVER_MU = float(_c.get('PU_OVER_MU', 3.0))
        # Controls for the flow that thermalized partons pick up: also write every event with other directions of these partons
        CONTROLS = tuple(_c.get('CONTROLS', None) or ())
        if isinstance(_c.get('CONTROLS'), str) or len(set(CONTROLS)) != len(CONTROLS) or not set(CONTROLS) <= {'uniform', 'keep'}:
            raise ValueError(f"jet.thermalization.CONTROLS must be a list of 'uniform' and 'keep', not {_c['CONTROLS']!r}.")
        if CONTROLS and not ENABLED:
            raise ValueError("jet.thermalization.CONTROLS needs jet.thermalization.ENABLED.")
        if 'EMIN' in _c:
            warnings.warn("jet.thermalization.EMIN and MED were removed and are ignored. See config.yml for the new options.")
    RAD_MODEL = str(cfg['jet']['RAD_MODEL'])
    COL_MODEL = str(cfg['jet']['COL_MODEL'])
    for _name, _model, _known in (("RAD_MODEL", RAD_MODEL, ("tauf_aniso", "None")),
                                  ("COL_MODEL", COL_MODEL, ("flow_sampled", "flow_sampled_exact", "flow", "None"))):
        if _model not in _known:
            raise ValueError(f"Unknown jet.{_name} '{_model}'. Use one of {', '.join(_known)}. "
                             "('iso_analytic' and 'flow_lla' were removed on 2026-12-23, 'aniso_NN' on 2026-12-28, when 'tauf_aniso_nn' was renamed to 'tauf_aniso'.)")
    # The fluid's velocity in radiation and elastic scattering, see plasma_interaction.fluid_velocity. "none" also takes the transverse flow from
    # thermalized partons (plasma_interaction.medium_velocity). Optional.
    FLOW = str(cfg['jet'].get('FLOW', 'full'))
    if FLOW not in ('full', 'isotropic', 'none'):
        raise ValueError(f"Unknown jet.FLOW '{FLOW}'. Use 'full', 'isotropic' or 'none'.")
    # Generations that radiate: partons of generation < RAD_GENS radiate (the partons of the hard event are generation 0, what
    # they emit generation 1, ...). Later generations still scatter elastically (COL_MODEL). null: no limit.
    RAD_GENS = cfg['jet']['RAD_GENS']
    if RAD_GENS is None:
        RAD_GENS = float('inf')
    elif isinstance(RAD_GENS, bool) or not isinstance(RAD_GENS, int) or RAD_GENS < 0:
        raise ValueError(f"jet.RAD_GENS must be a whole number >= 0, or null for no limit, not {RAD_GENS!r}.")
    class elastic:
        # Optional block -- defaults apply if absent from user_config.yml. Both options apply to the integral over the momentum
        # transfer in the radiation too, see plasma_interaction.momentum_transfer_cutoff.
        _c = cfg['jet'].get('elastic', None) or {}
        # Cutoff Q^2 = Q_FACTOR * energy * mu. With "lab", e^2 would make the sampled mean drift equal its leading log,
        # (1/2) ln(E/mu): the exact moment is (1/2)[ln(xi) - 2 + O(1/xi)], xi = Q^2/mu^2.
        Q_FACTOR = float(_c.get('Q_FACTOR', 3.0))
        CUTOFF_FRAME = str(_c.get('CUTOFF_FRAME', 'rest'))  # energy is 'rest': p . u, 'lab': E
        if CUTOFF_FRAME not in ('rest', 'lab'):
            raise ValueError(f"Unknown jet.elastic.CUTOFF_FRAME '{CUTOFF_FRAME}'. Use 'rest' or 'lab'.")
    if COL_MODEL == "flow_sampled_exact" and K_F_DRIFT != 1:
        raise ValueError("jet.K_F_DRIFT has to be 1 with COL_MODEL 'flow_sampled_exact': there, the flow drift follows from a boost.")
    if COL_MODEL == "flow_sampled" and not thermalization.ENABLED:
        warnings.warn("COL_MODEL 'flow_sampled' without jet.thermalization.ENABLED: its expansion in q / E heats partons below ~3 mu.")
    class tauf:
        # Settings for RAD_MODEL "tauf_aniso". Optional block -- defaults apply if absent from user_config.yml.
        _c = cfg['jet'].get('tauf', None) or {}
        RELEASE_PHASE = float(_c.get('RELEASE_PHASE', 6.283185307179586))  # release window in units of tau_f
        # Gluons form C1 * tau_f after their source. The only c_1: also that of the veto of Pythia's emissions, their position, and the seam of the shells
        C1 = float(_c.get('C1', 0.6))
        if not 0.0 < C1 <= RELEASE_PHASE:
            raise ValueError(f"jet.tauf.C1 must be above 0 and at most RELEASE_PHASE, not {C1}.")
        N_KPERP = int(_c.get('N_KPERP', 12))
        N_PHI = int(_c.get('N_PHI', 16))
        N_OMEGA = int(_c.get('N_OMEGA', 20))
        N_KSUB = int(_c.get('N_KSUB', 3))  # k_perp sub-slices per shell for evaluating the spectrum
        N_WSUB = int(_c.get('N_WSUB', 2))  # omega sub-slices per shell for evaluating the spectrum
        MU_FLOOR = float(_c.get('MU_FLOOR', 0.15))  # [GeV] lower edge of the k_perp grid (and sqrt(2)x of omega)
        FRAME = str(_c.get('FRAME', 'birth'))  # radiation of a parton that turns: 'birth' (summed in a fixed frame) or 'current' (kept relative to it)
        if FRAME not in ('birth', 'current'):
            raise ValueError(f"Unknown jet.tauf.FRAME '{FRAME}'. Use 'birth' or 'current'.")
        EXIT_RELEASE = bool(_c.get('EXIT_RELEASE', True))  # flush positive part of unreleased shells at exit
        RECOIL = bool(_c.get('RECOIL', True))  # False: the emitter keeps its momentum. For comparisons with a fixed emitter only
        # Vacuum radiation (N_0) in the shells, refilling what jet.pythia.FSR_TAUF_VETO removes. See
        # claude_docs/tauf_vacuum_shower.md.
        VACUUM = bool(_c.get('VACUUM', False))
        # [GeV] infrared cutoff, matched to Pythia's TimeShower:pTmin
        N0_KT_MIN = float(_c.get('N0_KT_MIN', 0.65 if _ALPHA_S == 'two_loop' else 0.5))
        if N0_KT_MIN < _N0_KT_FLOORS[_ALPHA_S]:
            raise ValueError(f"jet.tauf.N0_KT_MIN must be at least {_N0_KT_FLOORS[_ALPHA_S]} GeV with global_constants.ALPHA_S '{_ALPHA_S}', not {N0_KT_MIN}. "
                             "A config from before 2026-12-23 without ALPHA_S meant 'one_loop'.")
        N0_ANGULAR_ORDERING = bool(_c.get('N0_ANGULAR_ORDERING', False))  # soft-gluon coherence for N_0
        N0_GTOQQ = bool(_c.get('N0_GTOQQ', True))  # g -> q qbar in N_0. False: these branchings are left out, also those the veto removes
        # N_0 in the soft limit, P(x) = 2 C_R / x, like N_1. g -> q qbar vanishes in it. Not with Pythia's shower, which has the full splitting functions
        N0_SOFT = bool(_c.get('N0_SOFT', False))
        if N0_SOFT:
            N0_GTOQQ = False
        if 'N0_KAPPA' in _c:
            warnings.warn("jet.tauf.N0_KAPPA was removed and is ignored: N_0 of a daughter has no virtuality ceiling any more.")
    # Without SHOWER, the veto has nothing to do but still hands over the scale of the hard process, below which the shells radiate
    if tauf.VACUUM and not (pythia.FSR_TAUF_VETO and RAD_MODEL == "tauf_aniso"):
        raise ValueError("jet.tauf.VACUUM needs jet.pythia.FSR_TAUF_VETO (else radiation is double-counted), "
                         "and RAD_MODEL 'tauf_aniso'.")
    if tauf.N0_SOFT and tauf.VACUUM and pythia.SHOWER:
        raise ValueError("jet.tauf.N0_SOFT needs jet.pythia.SHOWER False: Pythia's shower has the full splitting functions, so the radiation before "
                         "tau0 would be another approximation than the one after it.")
    if 'SPAWN_THERMAL' in cfg['jet']:
        warnings.warn("jet.SPAWN_THERMAL was removed and is ignored: partons beyond RAD_GENS are kept and only stop radiating.")
    class hadronization:
        FRAG = bool(cfg['jet']['hadronization']['FRAG'])
        STRING = bool(cfg['jet']['hadronization']['STRING'])
        COLOR_FLOW = bool(cfg['jet']['hadronization']['COLOR_FLOW'])
        REPEAT = int(cfg['jet']['hadronization'].get('REPEAT', 1))  # Optional
        if REPEAT < 1:
            raise ValueError("jet.hadronization.REPEAT must be at least 1.")


# Global constants
class constants:
    if 'G' in cfg['global_constants']:
        raise ValueError("global_constants.G, the fixed in-medium coupling, was replaced by global_constants.ALPHA_MAX, the value at which the "
                         "running coupling of the medium's scatterings freezes. It has no equivalent: G^2 / (4 pi) is NOT the new value. "
                         "See config.yml and claude_docs/running_coupling.md.")
    ALPHA_S = _ALPHA_S
    N0_KT_FLOOR = _N0_KT_FLOORS[_ALPHA_S]
    ALPHA_MAX = float(cfg['global_constants']['ALPHA_MAX'])
    if not ALPHA_MAX > 0.0:
        raise ValueError(f"global_constants.ALPHA_MAX must be positive, not {ALPHA_MAX}.")
    ROOT_S = float(cfg['global_constants']['ROOT_S'])
