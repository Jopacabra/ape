
import logging
import logging.handlers
import signal
import sys
import os
import tempfile
import inspect
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
import multiprocessing

import numpy as np

# The command line picks the configuration, so it is read before config is imported. See run_setup.py.
import run_setup
args = run_setup.parse_args()
if args.config is not None:
    os.environ['APE_CONFIG'] = os.path.abspath(args.config)  # for config.py, also in the workers

import config
import pythia
import event_pipeline
import event_output
import media
import utilities


############
# Settings #
############
# Plots of each hard event (run_setup.PLOTS): shown, stopping until their windows are closed, or saved in the run directory.
# The command line replaces mode.PLOTS.
show_plots = config.mode.PLOTS.SHOW if args.show_plots is None else args.show_plots
save_plots = config.mode.PLOTS.SAVE if args.save_plots is None else args.save_plots
max_plots = config.mode.PLOTS.MAX_SAVED if args.max_plots is None else args.max_plots
if show_plots or save_plots:
    import plotting  # Needs matplotlib, which is optional
    plotting.select_backend(show=bool(show_plots))  # Raises here, not after the first event, if plots cannot be shown

# Event options
num_hard_events = config.mode.NUM_HARD
event_type = config.mode.EVENT
parallel_events = config.mode.PARALLEL_EVENTS and not show_plots  # Events in the workers would not wait for each other's plots
seed, seed_source = run_setup.run_seed(config.mode.SEED, config.mode.SEED_SET)  # mode.SEED, or of a SLURM job array

#############################
# Logging and File Handling #
#############################
project_path = os.path.dirname(os.path.realpath(__file__))  # Gets directory the EBE.py script is located in

# All output of the run in one directory: <results dir>/<run name>/, see run_setup.py
run_dir = run_setup.RunDirectory(args.results_dir, args.run_name or run_setup.default_run_name(config.CONFIG_PATH), args.task)
run_dir.make()
controls = config.jet.thermalization.CONTROLS  # Medium events with other directions of the thermalized partons
control_dirs = {name: run_dir.make_control(name) for name in controls} if config.mode.WRITE_HEPMC else {}

# Clear any existing logging handlers
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)

# Create log file & configure logging to be handled into the file AND stderr
logging.basicConfig(
    level=config.mode.LOG_LEVEL,
    handlers=[
        logging.StreamHandler(sys.stderr),
        logging.FileHandler(run_dir.log)
    ],
    force=True
)

# Ignore obnoxious font-search problems
logging.getLogger('matplotlib.font_manager').disabled = True
logging.getLogger('matplotlib.ticker').disabled = True

# The configuration of the run, and what this task runs with
logging.info(f"Run {run_dir.name}, task {run_dir.task}, in {run_dir.path}, with the configuration {config.CONFIG_PATH}.")
run_dir.install_config(config.CONFIG_PATH)  # Raises if the run has another configuration
seeds = run_setup.TaskSeeds(seed, args.task, num_hard_events)
task_info = run_dir.write_task_info(seeds, config.CONFIG_PATH, project_path, seed_source,
                                    hard_process=pythia.process_settings() if not config.jet.pythia.SHOWER else None)
logging.info(f"Seed {seed} ({seed_source}), medium seed {seeds.medium_seed}, Pythia seeds {task_info['pythia_seeds']}, "
             f"git commit {task_info['git_commit']}{' with uncommitted changes' if task_info['git_dirty'] else ''}.")

if config.mode.PARALLEL_EVENTS and show_plots:
    logging.warning("mode.PARALLEL_EVENTS is ignored: plots are shown, so the hard events run one by one.")
if save_plots:
    logging.info(f"Saving plots ({', '.join(save_plots)}) in {run_dir.plots}: it has {run_dir.count_plots()} of at most {max_plots}.")

# The generators of the main process. Workers set their own, see _worker_init.
utilities.rng.bit_generator.state = seeds.module_state  # each event sets it again for its production point, see run_hard_event
pythia._initialized_hadronizer(True).rndm.init(seeds.hadronizer_seed)  # else seeded from the clock, alike in tasks started together

# Create event folders, if necessary
event_dir = None
if config.mode.KEEP_EVENT:
    if event_type == "Duke_avg" or event_type == "Duke":
        event_dir = media.new_stored_event_dir(project_path, event_type)
else:
    temp_dir_obj = tempfile.TemporaryDirectory()
    event_dir = temp_dir_obj.name

########################
# Soft Event Evolution #
########################
# An analytic medium, a new hydro event (in event_dir), or a saved one. See media.make_medium.
plasma_object = media.make_medium(event_type, working_dir=event_dir, seed=seeds.medium_seed)
logging.info('Soft event plasma object created.')

# Write a hepmc file with its soft particles from UrQMD, once for all hard events. See event_output.py.
if config.mode.WRITE_HEPMC:
    soft_particles = media.particles_file(event_type, event_dir)
    if soft_particles is not None:
        event_output.write_soft_file(str(run_dir.hepmc["s"]), soft_particles, plasma_object.meta)
        logging.info('Soft event hepmc created.')
    else:
        logging.warning("This medium has no soft particles: no soft event written.")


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

    if parallel_events:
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

class _EventLogBuffer(logging.handlers.QueueHandler):
    """Keeps the log records of one event in a list, prepared (message formatted, traceback as text) to be pickled."""
    def __init__(self):
        super().__init__(None)
        self.records = []

    def enqueue(self, record):
        self.records.append(record)

def run_hard_event_in_worker(i, random_label):
    """
    With mode.PARALLEL_EVENTS: one whole hard event in this worker, evolved in one process.
    Its log is held back and returned with whether the event failed, so that the main process writes the log of each
    event in one piece, instead of mixed with those of the events running in the other workers.
    """
    root = logging.getLogger()
    worker_handlers = root.handlers[:]
    buffer = _EventLogBuffer()
    root.handlers[:] = [buffer]
    failed = False
    try:
        run_hard_event(i, random_label, _medium, _rng)
    except Exception:
        logging.exception(f"Hard event with label {random_label} failed.")
        failed = True
    finally:
        root.handlers[:] = worker_handlers
    return buffer.records, failed

def evolve_round_in_pool(partons):
    """Evolve the partons of one round in the worker pool: yields the results as they complete."""
    futures = [executor.submit(treat_particle, p) for p in partons]
    for future in as_completed(futures):
        yield future.result()


def write_dataset(record, label):
    """The partons of the event in the hierarchical parquet dataset."""
    import event_dataset  # Needs pyarrow, which is optional
    dataset_manager = event_dataset.HierarchicalEventDataset(str(run_dir.dataset))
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
        soft_event_seed=seeds.medium_seed,
        event_record=record,
        soft_event_props=soft_dict,
        config_dict=flat_config,
    )


def plot_hard_event(record, hadrons, medium, label):
    """
    Show and save the plots asked for. Only logs an error: the event's output is written by now, so it has not failed.
    """
    try:
        save = {plot: run_dir.reserve_plot(f"{label}_{plot}.png", max_plots) for plot in save_plots}
        save = {plot: path for plot, path in save.items() if path is not None}  # None: the run has max_plots
        if show_plots:
            logging.info("Showing plots: close their windows to go on.")
        if show_plots or save:
            plotting.plot_event(record, hadrons, medium, f"Hard event {label}", show=show_plots, save=save)
        if save:
            logging.info(f"Saved plots: {', '.join(save)}. The run has {run_dir.count_plots()} of at most {max_plots}.")
    except Exception:
        logging.exception(f"Plots of the hard event with label {label} failed.")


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
    hard_event, event_weight = event_pipeline.make_hard_event(medium, pythia_seed=seeds.pythia_seed(i), vary_point=config.mode.VARY_POINT,
                                                              restart_rng=seeds.event_rng(i, "point"), phi_axis=config.mode.HARD_AXIS)
    logging.info('Hard scattering done.')

    # pp reference: with jet.tauf.VACUUM showered in vacuum by the same shells. See event_pipeline.pp_reference.
    logging.info('Preparing the pp reference...')
    vacuum_event = event_pipeline.pp_reference(hard_event, medium.tau0, seeds.event_rng(i, "pp"))
    n_hadronizations = config.jet.hadronization.REPEAT
    vacuum_hadronizations = event_pipeline.hadronize_n(vacuum_event, n_hadronizations, keep_partons=config.mode.WRITE_HEPMC)
    if config.jet.hadronization.STRING and not vacuum_hadronizations:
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
    # With controls, every version of the event starts from the same random numbers: without thermalized partons they come out alike
    control_rng = np.random.default_rng(random_label)  # its own, so that the controls do not change later events
    AA_seed = int(control_rng.integers(1, run_setup.PYTHIA_MAX_SEED + 1)) if control_dirs else 0
    AA_hadronizations = event_pipeline.hadronize_n(hard_event, n_hadronizations, keep_partons=config.mode.WRITE_HEPMC, seed=AA_seed)
    if config.jet.hadronization.STRING and not AA_hadronizations:
        logging.error("AA event hadronization failure -- Aborting this event")
        return
    control_events = {}
    for name in control_dirs:
        record = event_pipeline.thermal_direction(hard_event, name, control_rng)
        hadronizations = event_pipeline.hadronize_n(record, n_hadronizations, keep_partons=True, seed=AA_seed)
        if config.jet.hadronization.STRING and not hadronizations:  # All versions or none, so that they hold the same events
            logging.error(f"AA event hadronization failure with thermal direction '{name}' -- Aborting this event")
            return
        control_events[name] = record, hadronizations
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
        ext = event_output.extension()
        event_output.write_events(str(run_dir.hepmc["m"] / f"{random_label}{ext}"), event_output.hard_events(
            AA_hadronizations, hard_event, event_weight, medium.meta, random_label, nuclear=True))
        event_output.write_events(str(run_dir.hepmc["v"] / f"vac_{random_label}{ext}"), event_output.hard_events(
            vacuum_hadronizations, vacuum_event, event_weight, medium.meta, random_label, nuclear=False))
        for name, (record, hadronizations) in control_events.items():
            event_output.write_events(str(control_dirs[name] / f"{random_label}{ext}"), event_output.hard_events(
                hadronizations, record, event_weight, medium.meta, random_label, nuclear=True))

    if config.mode.WRITE_DATAFRAME:
        logging.info("Saving parquet files...")
        write_dataset(hard_event, random_label)
        logging.info("Particle dataset saved successfully")

    if show_plots or save_plots:
        plot_hard_event(hard_event, AA_hadronizations[0] if AA_hadronizations else None, medium, random_label)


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

# The seeds of the workers, from those of the task
child_seeds = seeds.worker_seeds(max_workers)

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
# A failed hard event is logged and skipped; too many end the task (run_setup.EventFailures). The exit status is not 0 if
# any event failed or the task ended early, so that SLURM marks the task FAILED.
failures = run_setup.EventFailures()
exit_status = 0

def record_event(label, failed):
    failures.record(failed)
    if failed:
        logging.error(f"Hard event with label {label} failed and is skipped, {failures.failed} of {failures.finished} so far.")
    else:
        logging.info(f"Hard event with label {label} done, {failures.finished} of {num_hard_events}.")
    if failures.too_many:
        raise RuntimeError(f"{failures.failed} of {failures.finished} hard events failed: ending the task.")

try:  # Try-except to handle issues during the parallel processing
    ###################
    # Hard Event Loop #
    ###################
    if parallel_events:
        # Whole hard events in parallel, one per worker at a time.
        futures = {}
        for i in range(num_hard_events):
            random_label = seeds.new_label()
            futures[executor.submit(run_hard_event_in_worker, i, random_label)] = random_label
        for future in as_completed(futures):
            records, failed = future.result()  # Raises BrokenProcessPool if a worker died (e.g. out of memory)
            for record in records:  # The log of this event, in one piece
                logging.getLogger().handle(record)
            record_event(futures[future], failed)
    else:
        # Process each hard event in turn, and the partons of each round of its evolution in parallel.
        for i in range(num_hard_events):
            random_label = seeds.new_label()
            try:
                run_hard_event(i, random_label, plasma_object, utilities.rng, evolve_round=evolve_round_in_pool)
                failed = False
            except BrokenProcessPool:
                raise  # Not this event's fault, and every later one would fail alike
            except Exception:
                logging.exception(f"Hard event with label {random_label} failed.")
                failed = True
            record_event(random_label, failed)

except KeyboardInterrupt:
    logging.info("Keyboard interrupt. Have a nice day! :)")
    exit_status = 130
    executor.shutdown(wait=False, cancel_futures=True)
    for p in executor._processes.values():  # private API, but commonly used for exactly this
        p.kill()
except Exception as e:
    logging.error("ACK! Something went wrong: the task ends here.")
    logging.exception(e)
    exit_status = 1
    try:
        for p in list((executor._processes or {}).values()):  # the events still running or queued are abandoned
            p.kill()
    except Exception:  # a broken pool may have none left
        pass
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

    if exit_status == 0 and failures.failed:
        exit_status = 1
    logging.info(f"{failures.finished} of {num_hard_events} hard events finished, {failures.failed} of them failed"
                 f"{'' if exit_status else '. Have a nice day! :)'}")
    if exit_status:
        logging.error(f"The task ends with exit status {exit_status}.")

sys.exit(exit_status)


