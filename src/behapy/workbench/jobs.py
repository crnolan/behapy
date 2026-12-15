"""Worker processes for the long calls of the workbench.

A ``JobPool`` keeps worker processes alive, started with ``spawn`` (as
Windows starts every process), so that numpy, pandas and behapy are
imported once per worker and not once per call. A job is one call of a
function in a worker: ``pool.submit(fn, *args, **kwargs)``. The function,
its arguments and its result go between the processes pickled: they are
functions of modules, methods of picklable objects such as ``Dataset``,
and the containers, frames and series of behapy. A function that cannot
be pickled, such as a lambda, is refused by ``submit``.

An argument given as ``PROGRESS`` is replaced in the worker by a
function ``progress(done, total, item)`` that reports to the job, for
the callbacks of behapy::

    pool.submit(extract_erts, data, events, window, fs=fs, progress=PROGRESS)

The log records of a job, at ``log_level`` and above, and its warnings
are kept in ``Job.logs``: behapy reports skipped events and left-out
event types as warnings.

Nothing runs in the background of the calling process. ``poll`` reads
what the workers sent and starts the jobs that wait; a window calls it
from a timer. ``cancel`` stops a running job by killing its worker,
which is replaced by a new one, so a cancelled call leaves no state
behind. Each worker has a pipe of its own, so killing one cannot damage
what another sends.
"""

from __future__ import annotations

import collections
import enum
import itertools
import logging
import multiprocessing
import multiprocessing.connection
import pickle
import threading
import time
import traceback
import warnings
from dataclasses import dataclass, field

__all__ = ["PROGRESS", "Job", "JobPool", "JobState", "LogEntry"]


class _Progress:
    """The type of ``PROGRESS``: one object, also after pickling."""

    def __repr__(self):
        return "PROGRESS"

    def __reduce__(self):
        return "PROGRESS"


# Stands for the progress function of a job in the arguments given to
# JobPool.submit.
PROGRESS = _Progress()


class JobState(enum.Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class LogEntry:
    """One log record of a job.

    Attributes:
        level: The level of the record, as ``logging.WARNING``.
        logger: The name of the logger; ``py.warnings`` for a warning.
        message: The message, with the traceback of an exception that
            was logged.
        created: When it was logged, as ``time.time()``.
    """

    level: int
    logger: str
    message: str
    created: float


@dataclass(eq=False)
class Job:
    """One call of a function in a worker process.

    ``JobPool.poll`` updates it; it is not changed by anything else.

    Attributes:
        id: The number of the job in its pool, from 1.
        label: What a window shows for it: the name of the function
            unless it is set.
        state: The ``JobState``.
        progress: The last ``(done, total, item)`` that the function
            reported through ``PROGRESS``, or None.
        logs: The ``LogEntry`` of each log record, in order.
        result: What the function returned, once ``state`` is ``DONE``.
        error: ``"<type>: <message>"`` of the exception that the function
            raised, or why the job failed otherwise, once ``state`` is
            ``FAILED``.
        traceback: The traceback of that exception, or None.
    """

    id: int
    label: str
    state: JobState = JobState.QUEUED
    progress: tuple | None = None
    logs: list = field(default_factory=list)
    result: object = None
    error: str | None = None
    traceback: str | None = None

    @property
    def finished(self) -> bool:
        """Whether the job is done, failed or cancelled."""
        return self.state in (JobState.DONE, JobState.FAILED, JobState.CANCELLED)


# ----------------------------------------------------------------------
# The worker process


class _JobHandler(logging.Handler):
    """Sends the log records of the running job to the pool."""

    def __init__(self, send, level):
        super().__init__(level)
        self.send = send
        self.job_id = None
        self.setFormatter(logging.Formatter("%(message)s"))

    def emit(self, record):
        job_id = self.job_id
        if job_id is None:
            return
        try:
            entry = LogEntry(record.levelno, record.name, self.format(record), record.created)
            self.send("log", job_id, entry)
        except Exception:
            self.handleError(record)


def _replaced(value, report):
    return report if value is PROGRESS else value


def _work(conn, log_level: int) -> None:
    """The loop of a worker: run each job that comes, send what happens."""
    lock = threading.Lock()

    def send(*message):
        data = pickle.dumps(message)
        with lock:
            conn.send_bytes(data)

    handler = _JobHandler(send, log_level)
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel(log_level)
    logging.captureWarnings(True)
    while True:
        try:
            job_id, payload = pickle.loads(conn.recv_bytes())
        except EOFError:
            return
        if job_id is None:
            return

        def report(done, total, item=None, job_id=job_id):
            try:
                pickle.dumps(item)
            except Exception:
                item = repr(item)
            send("progress", job_id, done, total, item)

        handler.job_id = job_id
        try:
            fn, args, kwargs = pickle.loads(payload)
            args = [_replaced(a, report) for a in args]
            kwargs = {k: _replaced(v, report) for k, v in kwargs.items()}
            # a warning is shown once per job, not once per worker
            with warnings.catch_warnings():
                warnings.simplefilter("default")
                result = fn(*args, **kwargs)
            message = pickle.dumps(("done", job_id, result))
        except BaseException as e:
            message = pickle.dumps(
                ("failed", job_id, f"{type(e).__name__}: {e}", traceback.format_exc())
            )
        handler.job_id = None
        with lock:
            conn.send_bytes(message)


# ----------------------------------------------------------------------
# The pool


class _Worker:
    def __init__(self, context, log_level):
        self.conn, child = context.Pipe()
        self.process = context.Process(
            target=_work, args=(child, log_level), daemon=True, name="behapy-workbench"
        )
        self.process.start()
        child.close()
        self.job: Job | None = None

    def stop(self) -> None:
        """End the process at once."""
        self.process.kill()
        self.process.join()
        self.conn.close()


class JobPool:
    """Worker processes that run jobs, kept alive between jobs.

    The workers are started here; each imports numpy, pandas and behapy
    as it starts, which takes a few seconds, so the first job waits for
    that. A pool is closed with ``close``, or as a context manager.

    Args:
        workers: The number of worker processes, and so of jobs that run
            at the same time.
        log_level: The lowest level of the log records that a job keeps.
    """

    def __init__(self, workers: int = 1, *, log_level: int = logging.INFO):
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
            raise ValueError(f"workers must be a whole number of at least 1, not {workers!r}.")
        self._context = multiprocessing.get_context("spawn")
        self._log_level = log_level
        self._ids = itertools.count(1)
        self._queue = collections.deque()
        self._workers = [_Worker(self._context, log_level) for _ in range(workers)]
        self._closed = False

    def __repr__(self):
        running = sum(w.job is not None for w in self._workers)
        return (
            f"JobPool({len(self._workers)} workers, {running} running, "
            f"{len(self._queue)} queued{', closed' if self._closed else ''})"
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def workers(self) -> int:
        """The number of worker processes."""
        return len(self._workers)

    def submit(self, fn, /, *args, **kwargs) -> Job:
        """Queue a call of ``fn`` with the arguments given; start it when
        a worker is free.

        An argument given as ``PROGRESS`` is the progress function of the
        job (see the module docstring).

        Returns:
            The ``Job``, queued or running.

        Raises:
            RuntimeError: If the pool is closed.
            pickle.PicklingError, TypeError, AttributeError: If the
                function or an argument cannot be pickled. Nothing is
                queued then.
        """
        if self._closed:
            raise RuntimeError("The pool is closed.")
        payload = pickle.dumps((fn, args, kwargs))
        job = Job(next(self._ids), getattr(fn, "__qualname__", repr(fn)))
        self._queue.append((job, payload))
        self._dispatch()
        return job

    def _dispatch(self) -> list:
        started = []
        for worker in self._workers:
            if not self._queue:
                break
            if worker.job is None:
                job, payload = self._queue.popleft()
                worker.conn.send_bytes(pickle.dumps((job.id, payload)))
                worker.job = job
                job.state = JobState.RUNNING
                started.append(job)
        return started

    def _replace(self, worker: _Worker) -> None:
        worker.stop()
        self._workers[self._workers.index(worker)] = _Worker(self._context, self._log_level)

    def _lost(self, worker: _Worker, changed: list) -> None:
        """The worker of a running job ended without a word."""
        worker.process.join(5)
        job = worker.job
        job.state = JobState.FAILED
        job.error = (
            f"The worker process ended (exit code {worker.process.exitcode}) "
            "while the job ran."
        )
        worker.job = None
        changed.append(job)
        self._replace(worker)

    def _read(self, worker: _Worker, changed: list) -> None:
        """Read what a worker has sent, until its job ends or it has sent
        nothing more."""
        while worker.job is not None:
            try:
                if not worker.conn.poll():
                    return
                kind, _, *rest = pickle.loads(worker.conn.recv_bytes())
            except (EOFError, OSError):
                self._lost(worker, changed)
                return
            job = worker.job
            if kind == "log":
                job.logs.append(rest[0])
            elif kind == "progress":
                job.progress = tuple(rest)
            elif kind == "done":
                job.result = rest[0]
                job.state = JobState.DONE
                worker.job = None
            else:
                job.error, job.traceback = rest
                job.state = JobState.FAILED
                worker.job = None
            if job not in changed:
                changed.append(job)

    def poll(self, timeout: float = 0.0) -> list[Job]:
        """Read what the workers have sent, and start the jobs that wait.

        Args:
            timeout: How long to wait in seconds for a worker to send
                something, when none has; 0 returns at once.

        Returns:
            The jobs that changed: that reported progress or logged,
            started, ended or failed.
        """
        if self._closed:
            return []
        changed = self._dispatch()
        busy = {w.conn: w for w in self._workers if w.job is not None}
        if busy:
            for conn in multiprocessing.connection.wait(list(busy), timeout):
                self._read(busy[conn], changed)
        for worker in list(self._workers):
            if worker.job is not None and not worker.process.is_alive():
                # what it sent before it ended, then the end
                self._read(worker, changed)
                if worker.job is not None:
                    self._lost(worker, changed)
        for job in self._dispatch():
            if job not in changed:
                changed.append(job)
        return changed

    def wait(self, job: Job, timeout: float | None = None) -> Job:
        """Poll until ``job`` has finished.

        Raises:
            TimeoutError: If it has not finished after ``timeout``
                seconds; it goes on.
        """
        end = None if timeout is None else time.monotonic() + timeout
        while not job.finished:
            if self._closed:
                raise RuntimeError("The pool is closed.")
            left = 0.1 if end is None else min(0.1, end - time.monotonic())
            if left <= 0:
                raise TimeoutError(f"Job {job.id} ({job.label}) has not finished.")
            self.poll(left)
        return job

    def cancel(self, job: Job) -> bool:
        """Cancel a job. A queued job is taken from the queue; a running
        job is stopped by killing its worker, which a new worker
        replaces.

        Returns:
            Whether the job was cancelled; False for a job that had
            finished.
        """
        for queued in self._queue:
            if queued[0] is job:
                self._queue.remove(queued)
                job.state = JobState.CANCELLED
                return True
        for worker in self._workers:
            if worker.job is job:
                worker.job = None
                job.state = JobState.CANCELLED
                self._replace(worker)
                self._dispatch()
                return True
        return False

    def close(self) -> None:
        """Cancel every job that waits or runs and end the workers."""
        if self._closed:
            return
        self._closed = True
        for job, _ in self._queue:
            job.state = JobState.CANCELLED
        self._queue.clear()
        for worker in self._workers:
            if worker.job is None:
                try:
                    worker.conn.send_bytes(pickle.dumps((None, None)))
                except OSError:
                    pass
            else:
                worker.job.state = JobState.CANCELLED
                worker.job = None
                worker.process.kill()
        for worker in self._workers:
            worker.process.join(5)
            if worker.process.is_alive():
                worker.process.kill()
                worker.process.join()
            worker.conn.close()
        self._workers = []
