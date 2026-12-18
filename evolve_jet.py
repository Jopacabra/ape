
import logging
import logging.handlers
import signal
import sys
import os
import json
import timeit
from pathlib import Path
import tempfile
import inspect
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

import numpy as np
import matplotlib.pyplot as plt
import pythia8
import pyhepmc as hp
# from particle import literals as lp
from IPython.display import display

import config
import pythia
import plasma
import collision
import plotting
import event_dataset
import event_pipeline
import utilities


############
# Settings #
############
# Visualization options
visualize = False
visualize_2D = True
visualize_3Dz = False
visualize_3Detas = False

# Event options
num_hard_events = config.mode.NUM_HARD
event_type = config.mode.EVENT
seed = config.mode.SEED

#############################
# Logging and File Handling #
#############################
# File paths
# Set running location as current directory - whatever the pwd was when running the script
project_path = os.path.dirname(os.path.realpath(__file__))  # Gets directory the EBE.py script is located in
home_path = os.getcwd()  # Gets working directory when script was run - results directory will be placed here
results_path = os.path.join(home_path, "results")  # Absolute path of dir where results files will live
os.makedirs(results_path, exist_ok=True)  # Make results directory

# Create result folders, if necessary
Path(os.path.join(project_path, "results/hepmc/m")).mkdir(parents=True, exist_ok=True)
Path(os.path.join(project_path, "results/hepmc/v")).mkdir(parents=True, exist_ok=True)

# Clear any existing logging handlers
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)

# Create log file & configure logging to be handled into the file AND stderr
logging.basicConfig(
    level=config.mode.LOG_LEVEL,
    handlers=[
        logging.StreamHandler(sys.stderr),
        logging.FileHandler(os.path.join(project_path, "results/log.log"))
    ],
    force=True
)

# Ignore obnoxious font-search problems
logging.getLogger('matplotlib.font_manager').disabled = True
logging.getLogger('matplotlib.ticker').disabled = True

# Copy config file to the results directory
config_file_path = os.path.join(project_path, 'user_config.yml')
config_file_dest = os.path.join(results_path, "hepmc", 'user_config.yml')
if not os.path.exists(config_file_dest):
    logging.info(f"Copying {config_file_path} to {config_file_dest}")
    os.system(f"cp {config_file_path} {config_file_dest}")

# Create event folders, if necessary
next_event_ii = 0
if config.mode.KEEP_EVENT:
    if event_type == "Duke_avg" or event_type == "Duke":
        # Make the storage directory, if not present
        Path(f"stored_events/{event_type}").mkdir(parents=True, exist_ok=True)
        dir_path = Path(f"stored_events/{event_type}")

        # Get all subdirectories matching the pattern event_xx
        used_numbers = set()
        for subdir in dir_path.iterdir():
            if subdir.is_dir() and subdir.name.startswith("event_"):
                try:
                    # Extract the number part after "event_"
                    num_str = subdir.name[6:]  # Skip "event_"
                    num = int(num_str)
                    if 0 <= num <= 99:  # Only consider valid two-digit numbers
                        used_numbers.add(num)
                except ValueError:
                    # Skip directories that don't match the expected format
                    pass

        # Find the lowest unused number
        for i in range(100):
            if i not in used_numbers:
                next_event_ii = i
                break

        logging.info(f"Event saving as event_{next_event_ii:02d}.")

        # Create event directory
        event_dir = os.path.join(project_path, f"stored_events/{event_type}/event_{next_event_ii:02d}/")
        Path(event_dir).mkdir(parents=True, exist_ok=False)
else:
    temp_dir_obj = tempfile.TemporaryDirectory()
    event_dir = temp_dir_obj.name

########################
# Soft Event Evolution #
########################

"""
Select an event type and generate a plasma object.
"""
# Create a ws optical glauber plasma.
if event_type == "ws":
    logging.info('Creating ws optical glauber plasma...')
    plasma_object = collision.woods_saxon_plasma(b=5.5, T0=0.30, A=208, a=0.546, alpha=1, name=None,
                           resolution=5, rmax=10, tmin=0.5, tmax=None, umax=1, return_grids=False)

# Create a gaussian optical glauber plasma.
elif event_type == "gaussian":
    logging.info('Creating gaussian optical glauber plasma...')
    plasma_object = collision.gaussian_plasma(b=5, T0=0.39, A=208, alpha=0.2, name=None,
                           resolution=5, rmax=10, tmin=0.5, tmax=None, umax=0.75, return_grids=False)

# Create a sampled realistic DukeQCD generator event.
elif event_type == "Duke":
    logging.info('Generating new Duke event...')

    # Run event generation using config setttings
    # Note that we need write permissions in the working directory
    plasma_object = collision.generate_event(working_dir=event_dir, IC_type="Duke", seed=seed)

# Create a sampled realistic DukeQCD generator event with averaged initial conditions
elif event_type == "Duke_avg":
    logging.info('Generating new averaged Duke event...')

    # Run event generation using config setttings
    # Note that we need write permissions in the working directory
    plasma_object = collision.generate_event(working_dir=event_dir, IC_type="Duke_avg", seed=seed)

# Create a brick of static plasma
elif event_type == "brick":
    logging.info("Generating brick...")
    T = 0.5
    rmax = 5

    def temp_func(t, x, y, etas):
        return np.where(np.sqrt(x ** 2 + y ** 2) < rmax, T, 0.0)
    def x_vel_func(t, x, y, etas):
        return 0.0
    def y_vel_func(t, x, y, etas):
        return 0.0
    def z_vel_func(t, x, y, etas):
        return 0.0

    plasma_object = plasma.functional_plasma_3_1D(temp_func=temp_func,
                                                  x_vel_func=x_vel_func,
                                                  y_vel_func=y_vel_func,
                                                  z_vel_func=z_vel_func,
                                                  name=None, resolution=10, xmax=1.5*rmax, time=1.5*rmax, tau0=0.5)


# Create a brick of static plasma
elif event_type == "BI-brick":
    logging.info("Generating Boost-invariant brick...")
    T = 0.4
    rmax = 5

    def temp_func(t, x, y):
        return np.where(np.sqrt(x ** 2 + y ** 2) < rmax, T, 0.0)
    def x_vel_func(t, x, y):
        return 0.0
    def y_vel_func(t, x, y):
        return 0.0

    plasma_object = plasma.functional_plasma_2_1D(temp_func=temp_func,
                                                  x_vel_func=x_vel_func,
                                                  y_vel_func=y_vel_func,
                                                  name=None, resolution=10, xmax=1.5*rmax, time=1.5*rmax, tau0=0.5)

# Create a slab of flowing plasma with flow pointing in the positive x direction
elif event_type == "slab":
    logging.info("Generating x-direction slab...")
    T = 0.350
    u = 0.25
    rmax = 5

    def temp_func(t, x, y, etas):
        return np.where(np.sqrt(x ** 2 + y ** 2) < rmax, T, 0.0)
    def x_vel_func(t, x, y, etas):
        return np.where(np.sqrt(x ** 2 + y ** 2) < rmax, u, 0.0)
    def y_vel_func(t, x, y, etas):
        return 0.0
    def z_vel_func(t, x, y, etas):
        return 0.0

    plasma_object = plasma.functional_plasma_3_1D(temp_func=temp_func,
                                                  x_vel_func=x_vel_func,
                                                  y_vel_func=y_vel_func,
                                                  z_vel_func=z_vel_func,
                                                  name=None, resolution=25, xmax=1.5*rmax, time=1.5*rmax, tau0=0.5)

# Create a slab of flowing plasma with flow and flow gradient in positive x dir.
elif event_type == "flowgradslab":
    logging.info("Generating x-direction slab...")
    T = 0.4
    u = 0.7
    gradu = 0.05
    rmax = 5

    def temp_func(t, x, y, etas):
        return np.where(np.sqrt(x ** 2 + y ** 2) < rmax, T, 0.0)
    def x_vel_func(t, x, y, etas):
        return np.where(np.sqrt(x ** 2 + y ** 2) < rmax, u + gradu*x, 0.0)
    def y_vel_func(t, x, y, etas):
        return np.where(np.sqrt(x ** 2 + y ** 2) < rmax, gradu*x, 0.0)
    def z_vel_func(t, x, y, etas):
        return np.where(np.sqrt(x ** 2 + y ** 2) < rmax, gradu*x, 0.0)

    plasma_object = plasma.functional_plasma_3_1D(temp_func=temp_func,
                                                  x_vel_func=x_vel_func,
                                                  y_vel_func=y_vel_func,
                                                  z_vel_func=z_vel_func,
                                                  name=None, resolution=10, xmax=1.5*rmax, time=1.5*rmax, tau0=0.5)

# Create a slab of flowing plasma with flow and T grad pointing in pos. x dir
elif event_type == "tempgradslab":
    logging.info("Generating x-direction slab...")
    T = 0.4
    gradT = 0.05
    u = 0.7
    rmax = 5

    def temp_func(t, x, y, etas):
        return np.where(np.sqrt(x ** 2 + y ** 2) < rmax, T + gradT*x, 0.0)
    def x_vel_func(t, x, y, etas):
        return np.where(np.sqrt(x ** 2 + y ** 2) < rmax, u, 0.0)
    def y_vel_func(t, x, y, etas):
        return 0.0
    def z_vel_func(t, x, y, etas):
        return 0.0

    plasma_object = plasma.functional_plasma_3_1D(temp_func=temp_func,
                                                  x_vel_func=x_vel_func,
                                                  y_vel_func=y_vel_func,
                                                  z_vel_func=z_vel_func,
                                                  name=None, resolution=10, xmax=1.5*rmax, time=1.5*rmax, tau0=0.5)

# Create a slab of flowing plasma with flow, flow grad, and T grad pointing in pos. x dir
elif event_type == "fullgradslab":
    logging.info("Generating x-direction slab...")
    T = 0.25
    gradT = 0.05
    u = 0.9
    gradu = -0.05
    rmax = 5

    def temp_func(t, x, y, etas):
        return np.where(np.sqrt(x ** 2 + y ** 2) < rmax, T + gradT*x, 0.0)
    def x_vel_func(t, x, y, etas):
        return np.where(np.sqrt(x ** 2 + y ** 2) < rmax, u + gradu * x, 0.0)
    def y_vel_func(t, x, y, etas):
        return np.where(np.sqrt(x ** 2 + y ** 2) < rmax, gradu * x, 0.0)
    def z_vel_func(t, x, y, etas):
        return np.where(np.sqrt(x ** 2 + y ** 2) < rmax, gradu * x, 0.0)

    plasma_object = plasma.functional_plasma_3_1D(temp_func=temp_func,
                                                  x_vel_func=x_vel_func,
                                                  y_vel_func=y_vel_func,
                                                  z_vel_func=z_vel_func,
                                                  name=None, resolution=10, xmax=1.5*rmax, time=1.5*rmax, tau0=0.5)

# Load a saved Duke event
else:
    try:
        # Load hydro data
        logging.info(f"Loading Plasma from {event_type}...")

        # Load event metadata
        try:
            with open(os.path.join(Path(event_type).parent, "observables.json"), "r") as f:  # Directory of .dat file
                soft_dict = json.load(f)
        except FileNotFoundError:
            logging.error("No metadata found for this event.")
            soft_dict = {}

        plasma_object = plasma.plasma(hydro_file_path=event_type)
        plasma_object.meta = soft_dict
        logging.debug("SS")
    except:
        logging.error("Invalid event type or path.")
        raise ValueError("Invalid event type.")

logging.info('Soft event created.')


####################
# Hard Event Setup #
####################
# Global variables that will be filled on a per-worker basis
_rng = None
_log_queue = None
_medium = None

# Particle evolution worker initializer
def _worker_init(child_seeds, worker_counter, worker_counter_lock, log_queue, medium):
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Make workers ignore keyboard interrupt
    global _rng, _log_queue, _medium
    _log_queue = log_queue
    _medium = medium

    # Remove any existing handlers and replace with QueueHandler
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(logging.handlers.QueueHandler(log_queue))
    root.setLevel(config.mode.LOG_LEVEL)

    # Assign a guaranteed-unique worker index using a shared atomic counter
    with worker_counter_lock:
        worker_id = worker_counter.value
        worker_counter.value += 1

    # Get an RNG for this worker
    # worker_id = os.getpid() % len(child_seeds)
    _rng = np.random.default_rng(child_seeds[worker_id % len(child_seeds)])

    if config.mode.PARALLEL_EVENTS:
        # Whole events run here. Without this, every worker would go on with the same copy of the module's generator
        # (production points, colors of radiated gluons), and hadronizers seeded from the clock in the same second would
        # share their random numbers.
        utilities.rng.bit_generator.state = np.random.default_rng(_rng.integers(2 ** 63)).bit_generator.state
        pythia._initialized_hadronizer(True).rndm.init(int(_rng.integers(1, 900_000_000)))

def treat_particle(particle):
    """
    Evolve particle, then return modified particle and lists of emission momenta and emission coordinates
    """
    logging.debug('Particle {}...'.format(particle.printout()))
    pT0 = particle.pT
    result = event_pipeline.evolve_parton(particle, _medium, _rng)
    logging.debug(f"pT0: {pT0}, delta pT: {particle.pT - pT0} GeV")
    return result

def run_hard_event_in_worker(i, random_label):
    """With mode.PARALLEL_EVENTS: one whole hard event in this worker, evolved in one process."""
    run_hard_event(i, random_label, _medium, _rng)

def evolve_round_in_pool(partons):
    """Evolve the partons of one round in the worker pool: yields the results as they complete."""
    futures = [executor.submit(treat_particle, p) for p in partons]
    for future in as_completed(futures):
        yield future.result()


def write_hepmc(filename, pythia_event, record, weight):
    """One event in a HepMC3 file, with the production point of the hard scattering as its vertex."""
    tau_0, etas_0 = record.event_tau0, record.event_etas0
    hepmc_event = pythia.pythia_to_hepmc(pythia_event, vt=tau_0 * np.cosh(etas_0), vx=record.event_x0, vy=record.event_y0,
                                         vz=tau_0 * np.sinh(etas_0), weight=weight)
    with hp.open(filename, "w") as f:
        f.write(hepmc_event)


def write_dataset(record, label):
    """The partons of the event in the hierarchical parquet dataset."""
    dataset_manager = event_dataset.HierarchicalEventDataset(os.path.join(results_path, "particle_dataset"))
    job_id = int(os.environ.get("CONDOR_CLUSTER_ID", "0"))  # Extract from HTC job ID

    # Get soft event property dictionary from the plasma event, if present
    soft_dict = plasma_object.meta if plasma_object.meta is not None else {}

    # Create a config dictionary
    flat_config = {}
    for name, cls in inspect.getmembers(config, inspect.isclass):
        flat_config.update(utilities.config_to_dict(cls, prefix=name))

    dataset_manager.save_job_output(
        job_id=job_id,
        hard_id=label,
        soft_event_seed=seed,
        event_record=record,
        soft_event_props=soft_dict,
        config_dict=flat_config,
    )


def run_hard_event(i, random_label, medium, rng, evolve_round=None):
    """
    Hard event number i, from the hard scattering to the output files. The steps are those of event_pipeline.py.
    rng: for everything in this process. evolve_round: see event_pipeline.evolve_in_medium.
    """
    logging.info("=" * 120)
    logging.info(f"Starting new hard scattering event {i + 1} of {num_hard_events} with label {random_label}.")
    logging.info("=" * 120)

    ##################
    # Jet Production #
    ##################
    hard_event, event_weight = event_pipeline.make_hard_event(medium, pythia_seed=seed + i, vary_point=config.mode.VARY_POINT)
    logging.info('Hard scattering done.')

    # pp reference: with jet.tauf.VACUUM showered in vacuum by the same shells. See event_pipeline.pp_reference.
    logging.info('Preparing the pp reference...')
    vacuum_event = event_pipeline.pp_reference(hard_event, medium.tau0, rng)
    vacuum_event_hadrons, pp_string_success = event_pipeline.hadronize(vacuum_event, keep_partons=config.mode.WRITE_HEPMC)
    if not pp_string_success:
        logging.error("pp event hadronization failure -- Aborting this event")
        return

    #################
    # Jet Evolution #
    #################
    event_pipeline.evolve_in_medium(hard_event, medium, rng, evolve_round=evolve_round)

    #################
    # Hadronization #
    #################
    logging.info('Hadronizing in-medium result...')
    AA_pythia_event, AA_string_success = event_pipeline.hadronize(hard_event, keep_partons=config.mode.WRITE_HEPMC)
    if not AA_string_success:
        logging.error("AA event hadronization failure -- Aborting this event")
        return
    if config.jet.hadronization.FRAG:
        logging.info('Fragmenting hard particles...')
        event_pipeline.fragment(hard_event)
        logging.info('Fragmentation of hard particles complete.')
    else:
        logging.info('Skipping fragmentation of hard particles.')

    ##########
    # Output #
    ##########
    if config.mode.WRITE_HEPMC:
        logging.info("Saving HepMC3 files...")
        write_hepmc(f"results/hepmc/m/{random_label}.dat", AA_pythia_event, hard_event, event_weight)
        write_hepmc(f"results/hepmc/v/vac_{random_label}.dat", vacuum_event_hadrons, hard_event, event_weight)

    if config.mode.WRITE_DATAFRAME:
        logging.info("Saving parquet files...")
        write_dataset(hard_event, random_label)
        logging.info("Particle dataset saved successfully")

    ##########################
    # Optional visualization #
    ##########################
    if visualize:
        logging.info('Visualizing...')

        # plotting.plot_trajectories(hard_event, z_axis=None, rap_max=1)
        if visualize_2D:
            plotting.plot_parton_hadron(hard_event=hard_event, hadrons=AA_pythia_event, plasma_object=medium,
                                        rap_max=1.5)
        if visualize_3Dz:
            plotting.plot_trajectories(hard_event, z_axis="z", rap_max=None)
        if visualize_3Detas:
            plotting.plot_trajectories(hard_event, z_axis="etas", rap_max=None)


# Try to get max workers of Slurm environment variable, else use number of cores read by os.cpu
if config.mode.MAX_WORKERS > 0:
    max_workers = config.mode.MAX_WORKERS
else:
    max_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))
logging.debug(f"Max workers: {max_workers}")

# Create manager-based shared objects ONCE, outside the loop, plus logging queue
mp_manager = multiprocessing.Manager()
log_queue = multiprocessing.Queue()

# Attach the real handlers to a QueueListener in the main process
main_handlers = logging.getLogger().handlers[:]  # file + stderr handlers
log_listener = logging.handlers.QueueListener(
    log_queue, *main_handlers, respect_handler_level=True
)

# Start listening for logs from your workers
log_listener.start()

# One seed sequence for all events
seed_sequence = np.random.SeedSequence()
child_seeds = seed_sequence.spawn(max_workers)

# Create a shared atomic counter so each worker gets a guaranteed-unique index
# Use manager-backed Value and Lock — safe across pool boundaries
worker_counter = mp_manager.Value('i', 0)
worker_counter_lock = mp_manager.Lock()

# Initialize worker pool
executor =  ProcessPoolExecutor(
                max_workers=max_workers,
                initializer=_worker_init,
                initargs=(child_seeds, worker_counter, worker_counter_lock, log_queue, plasma_object)
            )
try:  # Try-except to handle issues during the parallel processing
    ###################
    # Hard Event Loop #
    ###################
    if config.mode.PARALLEL_EVENTS:
        # Whole hard events in parallel, one per worker at a time.
        futures = {}
        for i in range(num_hard_events):
            random_label = int(utilities.rng.uniform(1000000000, 9999999999, 1)[0])
            futures[executor.submit(run_hard_event_in_worker, i, random_label)] = random_label
        for n_done, future in enumerate(as_completed(futures)):
            future.result()  # Raises what went wrong in the worker
            logging.info(f"Hard event with label {futures[future]} done, {n_done + 1} of {num_hard_events}.")
    else:
        # Process each hard event in turn, and the partons of each round of its evolution in parallel.
        for i in range(num_hard_events):
            random_label = int(utilities.rng.uniform(1000000000, 9999999999, 1)[0])
            run_hard_event(i, random_label, plasma_object, utilities.rng, evolve_round=evolve_round_in_pool)

except KeyboardInterrupt:
    logging.info("Keyboard interrupt. Have a nice day! :)")
    executor.shutdown(wait=False, cancel_futures=True)
    for p in executor._processes.values():  # private API, but commonly used for exactly this
        p.kill()
except Exception as e:
    logging.error("ACK! Something went wrong.")
    logging.exception(e)
finally:
    # Clean temp directory
    try:
        logging.debug("Cleaning up temporary event directory...")
        temp_dir_obj.cleanup()
        logging.debug("Cleanup completed.")
    except NameError:
        # No temp directory
        pass

    # Shutdown executor & log listener
    executor.shutdown(wait=False, cancel_futures=True)
    log_listener.stop()
    mp_manager.shutdown()

    logging.info("All events complete. Have a nice day! :)")


