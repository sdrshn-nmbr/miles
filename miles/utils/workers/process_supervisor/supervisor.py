from __future__ import annotations

import logging
import os
import signal
import time
from dataclasses import dataclass

from miles.utils.workers.process_supervisor.child import _Child
from miles.utils.workers.process_supervisor.signal_channel import _signal_channel, _SignalChannel

logger = logging.getLogger(__name__)

_DEFAULT_TERMINATION_GRACE_PERIOD_SECONDS = 30.0
_FORWARDED_SIGNALS = (signal.SIGTERM, signal.SIGINT)
_WAKEUP_SAFETY_INTERVAL_SECONDS = 60.0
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

        self._children: list[_Child] = []
        self._shutdown: _Shutdown | None = None

    def run(self) -> int:
        with _signal_channel((*_FORWARDED_SIGNALS, signal.SIGCHLD)) as channel:
            try:
                self._spawn_all()
                self._supervise(channel)
            finally:
                self._signal_all_child_groups(signal.SIGKILL)

        return 0 if self._shutdown is None else self._shutdown.exit_code

    def _spawn_all(self) -> None:
        for index in range(self._num_subprocesses):
            try:
                child = _Child.spawn(command=self._command, index=index)
            except OSError:
                logger.exception("Cannot spawn subprocess index=%s, shutting down the ones already spawned", index)
                self._shut_down_on_exit(exit_code=_SPAWN_FAILURE_EXIT_CODE)
                return

            logger.info("Spawned subprocess index=%s pid=%s", child.index, child.pid)
            self._children.append(child)

    def _supervise(self, channel: _SignalChannel) -> None:
        while self._any_child_running() or self._descendants_still_within_grace_period():
            received_signals = channel.wait(self._wait_timeout())
            self._reap_exited_processes()
            self._handle_signals(received_signals)
            self._escalate_if_grace_period_expired()

    def _any_child_running(self) -> bool:
        return any(child.is_running for child in self._children)

    def _handle_signals(self, received_signals: list[int]) -> None:
        for signum in received_signals:
            if signum not in _FORWARDED_SIGNALS:
                continue

            logger.info("Received %s, forwarding it to every subprocess", signal.Signals(signum).name)
            self._shut_down_on_signal(signal.Signals(signum))

    def _wait_timeout(self) -> float:
        if self._shutdown is None or self._shutdown.sigkill_sent:
            return _WAKEUP_SAFETY_INTERVAL_SECONDS

        remaining_grace = max(0.0, self._shutdown.kill_deadline - time.monotonic())
        return min(_WAKEUP_SAFETY_INTERVAL_SECONDS, remaining_grace)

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
            child = self._find_running_child(pid)
            if child is None:
                logger.info("Reaped orphan process pid=%s exit_code=%s", pid, exit_code)
                continue

            child.record_exit(exit_code)
            logger.warning("Subprocess index=%s pid=%s exited with %s", child.index, pid, exit_code)
            exit_codes.append(exit_code)

        if exit_codes:
            self._shut_down_on_exit(exit_code=_first_failing_exit_code(exit_codes))

    def _find_running_child(self, pid: int) -> _Child | None:
        return next((child for child in self._children if child.is_running and child.pid == pid), None)

    def _escalate_if_grace_period_expired(self) -> None:
        if self._shutdown is None or self._shutdown.sigkill_sent:
            return
        if time.monotonic() < self._shutdown.kill_deadline:
            return

        self._shutdown.sigkill_sent = True
        alive = sum(1 for child in self._children if child.is_running)
        logger.warning("Grace period expired with %s subprocesses alive, sending SIGKILL", alive)
        self._signal_all_child_groups(signal.SIGKILL)

    def _descendants_still_within_grace_period(self) -> bool:
        if self._shutdown is None or self._shutdown.sigkill_sent:
            return False

        surviving = [child for child in self._children if child.group_exists()]
        return bool(surviving)

    def _shut_down_on_signal(self, received_signal: signal.Signals) -> None:
        self._start_shutdown(exit_code=128 + received_signal)
        self._signal_all_child_groups(received_signal)

    def _shut_down_on_exit(self, *, exit_code: int) -> None:
        if self._shutdown is not None:
            return

        self._start_shutdown(exit_code=exit_code)
        self._signal_all_child_groups(signal.SIGTERM)

    def _start_shutdown(self, *, exit_code: int) -> None:
        if self._shutdown is not None:
            return

        self._shutdown = _Shutdown(
            exit_code=exit_code,
            kill_deadline=time.monotonic() + self._termination_grace_period_seconds,
        )

    def _signal_all_child_groups(self, sent_signal: signal.Signals) -> None:
        for child in self._children:
            child.signal_group(sent_signal)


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
