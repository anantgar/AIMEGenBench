"""Cooperative run shutdown and ownership of inference subprocesses."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
from threading import Event, Lock, current_thread, main_thread
import time

from .provider import ProviderError


class RunStopped(ProviderError):
    pass


class IsolationViolation(ProviderError):
    pass


class RunControl:
    def __init__(self):
        self.stopped = Event()
        self.reason = None
        self.processes = set()
        self.lock = Lock()

    def stop(self, reason):
        # The first failure explains the stop; subsequent cancellations do not.
        with self.lock:
            if not self.stopped.is_set():
                self.reason = reason
                self.stopped.set()
            processes = list(self.processes)
        for process in processes:
            terminate(process)

    def check(self):
        if self.stopped.is_set():
            raise RunStopped(self.reason)


def request_stop(control, reason):
    # Signal handlers only request a stop; worker guards own process cleanup.
    if not control.stopped.is_set():
        control.reason = reason
        control.stopped.set()


_active = None


def check_stop():
    if _active is not None:
        _active.check()


def stop_run(reason):
    if _active is not None:
        _active.stop(reason)


@contextmanager
def controlled_run():
    """Install handlers only for the command's lifetime; never touch other runs."""
    global _active
    previous = _active
    control = RunControl()
    _active = control
    handlers = {}
    if current_thread() is main_thread():
        for signum in (signal.SIGINT, signal.SIGTERM):
            handlers[signum] = signal.getsignal(signum)
            signal.signal(
                signum,
                lambda number, frame: request_stop(
                    control, signal.Signals(number).name
                ),
            )
    try:
        yield control
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)
        _active = previous


def terminate(process):
    """Signal only a subprocess group created by this benchmark."""
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            try:
                process.terminate()
            except (ProcessLookupError, PermissionError):
                pass


def kill_and_wait(process):
    terminate(process)
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            try:
                process.kill()
            except (ProcessLookupError, PermissionError):
                pass
        process.wait()


def wait_for_process(process, timeout, stream=None, validate_event=None):
    """Observe NDJSON as it arrives; stop immediately on forbidden activity."""
    control = _active
    if control:
        with control.lock:
            control.processes.add(process)
    deadline = time.monotonic() + timeout
    reader = Path(stream).open() if stream and validate_event else None
    buffered = ""
    try:
        while True:
            check_stop()
            if reader:
                buffered += reader.read()
                lines = buffered.split("\n")
                buffered = lines.pop()
                for line in lines:
                    if line.strip():
                        try:
                            parsed = json.loads(line)
                        except (ValueError, TypeError) as error:
                            time.sleep(0.05)
                            if process.poll() is not None and process.returncode != 0:
                                break
                            stop_run("IsolationViolation")
                            raise IsolationViolation(
                                "Inference emitted a forbidden or malformed event"
                            ) from error
                        try:
                            validate_event(parsed)
                        except ProviderError as error:
                            stop_run("IsolationViolation")
                            raise IsolationViolation(
                                "Inference emitted a forbidden or malformed event"
                            ) from error
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(process.args, timeout)
            if process.poll() is not None:
                # One more pass reads data written just before process exit.
                if reader:
                    tail = buffered + reader.read()
                    for line in tail.splitlines():
                        if line.strip():
                            try:
                                parsed = json.loads(line)
                            except (ValueError, TypeError) as error:
                                if process.returncode != 0:
                                    continue
                                stop_run("IsolationViolation")
                                raise IsolationViolation(
                                    "Inference emitted a forbidden or malformed event"
                                ) from error
                            try:
                                validate_event(parsed)
                            except ProviderError as error:
                                stop_run("IsolationViolation")
                                raise IsolationViolation(
                                    "Inference emitted a forbidden or malformed event"
                                ) from error
                return process.returncode
            time.sleep(min(0.1, remaining))
    except BaseException:
        kill_and_wait(process)
        raise
    finally:
        if reader:
            reader.close()
        if control:
            with control.lock:
                control.processes.discard(process)
