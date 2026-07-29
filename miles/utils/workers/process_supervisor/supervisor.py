from __future__ import annotations

import logging
import os
import signal
import time
from types import FrameType
from typing import NamedTuple

from miles.utils.workers.process_supervisor.supervised_process import (
    SupervisedProcess,
    any_group_alive,
    find_running_process,
    running_processes,
    signal_all_groups,
)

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
        received_signals = _SignalSink.create(_FORWARDED_SIGNALS)
        try:
            self._spawn_all()
            self._supervise(received_signals)
        finally:
            signal_all_groups(self._processes, signal.SIGKILL)

        return 0 if self._shutdown is None else self._shutdown.exit_code

    def _spawn_all(self) -> None:
        for index in range(self._num_subprocesses):
            process = _spawn_one(command=self._command, index=index)
            if process is None:
                self._shut_down_on_exit(exit_code=_SPAWN_FAILURE_EXIT_CODE)
                return

            self._processes.append(process)

    def _supervise(self, received_signals: _SignalSink) -> None:
        while True:
            self._reap_exited_processes()
            self._handle_signals(received_signals)
            self._escalate_if_grace_period_expired()

            if not (running_processes(self._processes) or self._descendants_still_within_grace_period()):
                return
            time.sleep(_POLL_INTERVAL_SECONDS)

    def _handle_signals(self, received_signals: _SignalSink) -> None:
        while (received := received_signals.pop()) is not None:
            logger.info("Received %s, forwarding it to every subprocess", received.name)
            self._shut_down_on_signal(received)

    def _reap_exited_processes(self) -> None:
        exit_codes: list[int] = []
        for reaped in _reap_everything_exited():
            process = find_running_process(self._processes, pid=reaped.pid)
            if process is None:
                logger.info("Reaped orphan process pid=%s exit_code=%s", reaped.pid, reaped.exit_code)
                continue

            process.record_exit(reaped.exit_code)
            logger.warning("Subprocess index=%s pid=%s exited with %s", process.index, reaped.pid, reaped.exit_code)
            exit_codes.append(reaped.exit_code)

        if exit_codes:
            self._shut_down_on_exit(exit_code=_first_failing_exit_code(exit_codes))

    def _escalate_if_grace_period_expired(self) -> None:
        if self._shutdown is None or not self._shutdown.escalation_due():
            return

        self._shutdown.sigkill_sent = True
        alive = len(running_processes(self._processes))
        logger.warning("Grace period expired with %s subprocesses alive, sending SIGKILL", alive)
        signal_all_groups(self._processes, signal.SIGKILL)

    def _descendants_still_within_grace_period(self) -> bool:
        if self._shutdown is None or not self._shutdown.still_waits_for_descendants():
            return False

        return any_group_alive(self._processes)

    def _shut_down_on_signal(self, received_signal: signal.Signals) -> None:
        self._start_shutdown(exit_code=128 + received_signal)
        signal_all_groups(self._processes, received_signal)

    def _shut_down_on_exit(self, *, exit_code: int) -> None:
        if self._shutdown is not None:
            return

        self._start_shutdown(exit_code=exit_code)
        signal_all_groups(self._processes, signal.SIGTERM)

    def _start_shutdown(self, *, exit_code: int) -> None:
        if self._shutdown is None:
            self._shutdown = _Shutdown(
                exit_code=exit_code, grace_period_seconds=self._termination_grace_period_seconds
            )


class _Shutdown:
    def __init__(self, *, exit_code: int, grace_period_seconds: float) -> None:
        self.exit_code = exit_code
        self.kill_deadline = time.monotonic() + grace_period_seconds
        self.sigkill_sent = False

    def escalation_due(self) -> bool:
        return not self.sigkill_sent and self.kill_deadline <= time.monotonic()

    def still_waits_for_descendants(self) -> bool:
        return not self.sigkill_sent


class _SignalSink:
    @classmethod
    def create(cls, signums: tuple[signal.Signals, ...]) -> _SignalSink:
        sink = cls()
        for signum in signums:
            signal.signal(signum, sink._record)
        return sink

    def __init__(self) -> None:
        self._received: list[signal.Signals] = []

    def pop(self) -> signal.Signals | None:
        return self._received.pop(0) if self._received else None

    def _record(self, signum: int, frame: FrameType | None) -> None:
        self._received.append(signal.Signals(signum))


def _spawn_one(*, command: list[str], index: int) -> SupervisedProcess | None:
    try:
        process = SupervisedProcess.spawn(command=command, index=index)
    except OSError:
        logger.exception("Cannot spawn subprocess index=%s, shutting down the ones already spawned", index)
        return None

    logger.info("Spawned subprocess index=%s pid=%s", process.index, process.pid)
    return process


def _reap_everything_exited() -> list[_ReapedProcess]:
    reaped: list[_ReapedProcess] = []
    while True:
        try:
            pid, wait_status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return reaped
        if pid == 0:
            return reaped

        reaped.append(_ReapedProcess(pid=pid, exit_code=_exit_code_from_wait_status(wait_status)))


class _ReapedProcess(NamedTuple):
    pid: int
    exit_code: int


def _exit_code_from_wait_status(wait_status: int) -> int:
    if os.WIFSIGNALED(wait_status):
        return 128 + os.WTERMSIG(wait_status)
    return os.WEXITSTATUS(wait_status)


def _first_failing_exit_code(exit_codes: list[int]) -> int:
    return next((exit_code for exit_code in exit_codes if exit_code != 0), exit_codes[0])
