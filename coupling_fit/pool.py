"""
Worker processes for long jobs that get interrupted.

Unlike concurrent.futures, a crash (Pythia is C++) or a hang only costs the task it happened in, and workers never outlive the main
process, however it ends. Linux only: workers are forked, so that they share the memory of the medium.
"""
import ctypes
import multiprocessing as mp
import os
import signal
import time
import traceback
from multiprocessing.connection import wait

PR_SET_PDEATHSIG = 1


def _worker(conn, function, parent, inherited):
    for other in inherited:  # Pipe ends of the main process
        other.close()
    ctypes.CDLL(None).prctl(PR_SET_PDEATHSIG, signal.SIGKILL)  # Die with the main process
    if os.getppid() != parent:  # It died before that
        os._exit(1)
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C reaches all processes. The main one decides.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGHUP, signal.SIG_DFL)
    while True:
        try:
            task = conn.recv()
        except EOFError:
            return
        try:
            function(*task)
            conn.send(None)
        except Exception:
            conn.send(traceback.format_exc())


def run_tasks(function, tasks, n_workers, timeout, attempts=2, on_done=None, on_failed=None):
    """
    Call function(*task) for every task in worker processes. Its results have to be written to files.

    timeout [s]: kill a task that takes longer. attempts: how often to try a task before on_failed(task, reason).
    An exception in this function, such as KeyboardInterrupt, kills the workers at once.
    """
    context = mp.get_context("fork")
    queue, tried = list(tasks)[::-1], {}
    workers = {}  # connection: [process, task or None, start time]

    def start():
        ours, theirs = context.Pipe()
        process = context.Process(target=_worker, args=(theirs, function, os.getpid(), [*workers, ours]), daemon=True)
        process.start()
        theirs.close()
        workers[ours] = [process, None, 0.0]

    def stop(conn):
        process = workers.pop(conn)[0]
        process.kill()
        process.join()
        conn.close()

    def failed(task, reason):
        tried[task] = tried.get(task, 0) + 1
        if tried[task] < attempts:
            queue.insert(0, task)  # At the end: first do everything else
        elif on_failed is not None:
            on_failed(task, reason)

    try:
        while queue or any(w[1] is not None for w in workers.values()):
            while len(workers) < n_workers and len(workers) < len(queue) + sum(w[1] is not None for w in workers.values()):
                start()
            for conn, w in workers.items():
                if w[1] is None and queue:
                    w[1:] = [queue.pop(), time.monotonic()]
                    try:
                        conn.send(w[1])
                    except OSError:
                        pass  # The worker has died. Reported below.
            busy = [conn for conn, w in workers.items() if w[1] is not None]
            for conn in wait(busy, timeout=5.0):  # Also wakes up if a worker dies, because that closes its end
                task = workers[conn][1]
                try:
                    error = conn.recv()
                except (EOFError, OSError):
                    process = workers[conn][0]
                    process.join(5.0)
                    stop(conn)
                    failed(task, f"worker died with exit code {process.exitcode}")
                    continue
                workers[conn][1] = None
                if error is None:
                    if on_done is not None:
                        on_done(task)
                else:
                    failed(task, error)
            for conn in [c for c, w in workers.items() if w[1] is not None and time.monotonic() - w[2] > timeout]:
                task = workers[conn][1]
                stop(conn)
                failed(task, f"killed after {timeout:.0f} s")
    finally:
        for conn in list(workers):
            stop(conn)
