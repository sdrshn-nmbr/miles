from __future__ import annotations

import contextlib
import logging
import os
import signal
import time
from collections.abc import Iterator
from dataclasses import dataclass
from types import FrameType

from miles.utils.workers.process_supervisor.supervised_process import SupervisedProcess

logger = logging.getLogger(__name__)

_DEFAULT_TERMINATION_GRACE_PERIOD_SECONDS = 30.0
_FORWARDED_SIGNALS = (signal.SIGTERM, signal.SIGINT)
_POLL_INTERVAL_SECONDS = 0.5
_SPAWN_FAILURE_EXIT_CODE = 1


class ProcessSupervisor:
    def __init__(
        self,
        *,
        command: list[str],
        num_subprocesses: int,
        termination_grace_period_seconds: float = _DEFAULT_TERMINATION_GRACE_PERIOD_SECONDS,
    ) -> None:
        self._command = command
        self._num_subprocesses = num_subprocesses
        self._termination_grace_period_seconds = termination_grace_period_seconds

        self._processes: list[SupervisedProcess] = []
        self._shutdown: _Shutdown | None = None

    def run(self) -> int:
        with _record_signals(_FORWARDED_SIGNALS) as received_signals:
            try:
                self._spawn_all()
                self._supervise(received_signals)
            finally:
                self._signal_all_process_groups(signal.SIGKILL)

        return 0 if self._shutdown is None else self._shutdown.exit_code

    def _spawn_all(self) -> None:
        for index in range(self._num_subprocesses):
            try:
                process = SupervisedProcess.spawn(command=self._command, index=index)
            except OSError:
                logger.exception("Cannot spawn subprocess index=%s, shutting down the ones already spawned", index)
                self._shut_down_on_exit(exit_code=_SPAWN_FAILURE_EXIT_CODE)
                return

            logger.info("Spawned subprocess index=%s pid=%s", process.index, process.pid)
            self._processes.append(process)

    def _supervise(self, received_signals: list[int]) -> None:
        while True:
            self._reap_exited_processes()
            self._handle_signals(received_signals)
            self._escalate_if_grace_period_expired()

            if not (self._any_process_running() or self._descendants_still_within_grace_period()):
                return
            time.sleep(_POLL_INTERVAL_SECONDS)

    def _any_process_running(self) -> bool:
        return any(process.is_running for process in self._processes)

    def _handle_signals(self, received_signals: list[int]) -> None:
        while received_signals:
            received = signal.Signals(received_signals.pop(0))
            logger.info("Received %s, forwarding it to every subprocess", received.name)
            self._shut_down_on_signal(received)

    def _reap_exited_processes(self) -> None:
        exit_codes: list[int] = []
        while True:
            try:
                pid, wait_status = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                break
            if pid == 0:
                break

            exit_code = _exit_code_from_wait_status(wait_status)
            process = self._find_running_process(pid)
            if process is None:
                logger.info("Reaped orphan process pid=%s exit_code=%s", pid, exit_code)
                continue

            process.record_exit(exit_code)
            logger.warning("Subprocess index=%s pid=%s exited with %s", process.index, pid, exit_code)
            exit_codes.append(exit_code)

        if exit_codes:
            self._shut_down_on_exit(exit_code=_first_failing_exit_code(exit_codes))

    def _find_running_process(self, pid: int) -> SupervisedProcess | None:
        return next((process for process in self._processes if process.is_running and process.pid == pid), None)

    def _escalate_if_grace_period_expired(self) -> None:
        if self._shutdown is None or self._shutdown.sigkill_sent:
            return
        if time.monotonic() < self._shutdown.kill_deadline:
            return

        self._shutdown.sigkill_sent = True
        alive = sum(1 for process in self._processes if process.is_running)
        logger.warning("Grace period expired with %s subprocesses alive, sending SIGKILL", alive)
        self._signal_all_process_groups(signal.SIGKILL)

    def _descendants_still_within_grace_period(self) -> bool:
        if self._shutdown is None or self._shutdown.sigkill_sent:
            return False

        surviving = [process for process in self._processes if process.group_exists()]
        return bool(surviving)

    def _shut_down_on_signal(self, received_signal: signal.Signals) -> None:
        self._start_shutdown(exit_code=128 + received_signal)
        self._signal_all_process_groups(received_signal)

    def _shut_down_on_exit(self, *, exit_code: int) -> None:
        if self._shutdown is not None:
            return

        self._start_shutdown(exit_code=exit_code)
        self._signal_all_process_groups(signal.SIGTERM)

    def _start_shutdown(self, *, exit_code: int) -> None:
        if self._shutdown is not None:
            return

        self._shutdown = _Shutdown(
            exit_code=exit_code,
            kill_deadline=time.monotonic() + self._termination_grace_period_seconds,
        )

    def _signal_all_process_groups(self, sent_signal: signal.Signals) -> None:
        for process in self._processes:
            process.signal_group(sent_signal)


@contextlib.contextmanager
def _record_signals(signums: tuple[signal.Signals, ...]) -> Iterator[list[int]]:
    received: list[int] = []

    def note(signum: int, frame: FrameType | None) -> None:
        received.append(signum)

    previous_handlers = {signum: signal.signal(signum, note) for signum in signums}
    try:
        yield received
    finally:
        for signum, previous_handler in previous_handlers.items():
            signal.signal(signum, previous_handler)


def _exit_code_from_wait_status(wait_status: int) -> int:
    if os.WIFSIGNALED(wait_status):
        return 128 + os.WTERMSIG(wait_status)
    return os.WEXITSTATUS(wait_status)


def _first_failing_exit_code(exit_codes: list[int]) -> int:
    return next((exit_code for exit_code in exit_codes if exit_code != 0), exit_codes[0])


@dataclass
class _Shutdown:
    exit_code: int
    kill_deadline: float
    sigkill_sent: bool = False
