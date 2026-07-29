from __future__ import annotations

import logging
import os
import signal
import sys
import time
from collections.abc import Iterable

from torch.distributed.elastic.multiprocessing import start_processes
from torch.distributed.elastic.multiprocessing.api import LogsDest, LogsSpecs, SignalException, SubprocessContext

import miles.utils.workers.process_supervisor.subprocess_entrypoint as subprocess_entrypoint

logger = logging.getLogger(__name__)

SUBPROCESS_INDEX_ENV_VAR = "MILES_SUPERVISOR_SUBPROCESS_INDEX"

_DEFAULT_TERMINATION_GRACE_PERIOD_SECONDS = 30.0
_POLL_INTERVAL_SECONDS = 0.5
_INHERITED_STREAM = ""
_SPAWN_FAILURE_EXIT_CODE = 1
_SUPERVISED_SUBPROCESS_NAME = "miles_supervised_subprocess"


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

    def run(self) -> int:
        try:
            context = self._spawn_all()
        except OSError:
            logger.exception("Cannot spawn the supervised subprocesses")
            return _SPAWN_FAILURE_EXIT_CODE
        except SignalException as received:
            logger.info("Received %s while spawning, the subprocesses are already gone", received.sigval.name)
            return 128 + received.sigval

        try:
            return self._supervise(context)
        except SignalException as received:
            return self._shut_down_on_signal(context, received_signal=received.sigval)

    def _spawn_all(self) -> SubprocessContext:
        indices = range(self._num_subprocesses)
        context = start_processes(
            name=_SUPERVISED_SUBPROCESS_NAME,
            entrypoint=sys.executable,
            args={index: self._subprocess_args() for index in indices},
            envs={index: {SUBPROCESS_INDEX_ENV_VAR: str(index)} for index in indices},
            logs_specs=_InheritedLogsSpecs(),
        )
        for index, pid in context.pids().items():
            logger.info("Spawned subprocess index=%s pid=%s", index, pid)
        return context

    def _subprocess_args(self) -> tuple[str, ...]:
        return ("-m", subprocess_entrypoint.__name__, str(os.getpid()), *self._command)

    def _supervise(self, context: SubprocessContext) -> int:
        while True:
            exit_codes = _exit_codes_of_finished_subprocesses(context)
            if exit_codes:
                return self._shut_down_on_exit(context, exit_codes=exit_codes)

            time.sleep(_POLL_INTERVAL_SECONDS)

    def _shut_down_on_exit(self, context: SubprocessContext, *, exit_codes: dict[int, int]) -> int:
        pids = context.pids()
        for index, exit_code in exit_codes.items():
            logger.warning("Subprocess index=%s pid=%s exited with %s", index, pids[index], exit_code)

        self._close(context, death_signal=signal.SIGTERM)
        return _first_failing_exit_code(list(exit_codes.values()))

    def _shut_down_on_signal(self, context: SubprocessContext, *, received_signal: signal.Signals) -> int:
        logger.info("Received %s, forwarding it to every subprocess", received_signal.name)

        self._close(context, death_signal=received_signal)
        return 128 + received_signal

    def _close(self, context: SubprocessContext, *, death_signal: signal.Signals) -> None:
        _signal_process_groups(_abandoned_process_group_ids(context), death_signal)
        context.close(death_sig=death_signal, timeout=self._termination_grace_period_seconds)
        _signal_process_groups(context.pids().values(), signal.SIGKILL)


class _InheritedLogsSpecs(LogsSpecs):
    def reify(self, envs: dict[int, dict[str, str]]) -> LogsDest:
        inherited = dict.fromkeys(envs, _INHERITED_STREAM)
        return LogsDest(
            stdouts=inherited,
            stderrs=inherited,
            error_files=dict.fromkeys(envs, os.devnull),
        )

    @property
    def root_log_dir(self) -> str:
        return os.devnull


def _exit_codes_of_finished_subprocesses(context: SubprocessContext) -> dict[int, int]:
    finished: dict[int, int] = {}
    for index, handler in context.subprocess_handlers.items():
        wait_result = handler.proc.poll()
        if wait_result is not None:
            finished[index] = _exit_code_from_wait_result(wait_result)

    return finished


def _abandoned_process_group_ids(context: SubprocessContext) -> list[int]:
    return [handler.proc.pid for handler in context.subprocess_handlers.values() if handler.proc.poll() is not None]


def _signal_process_groups(process_group_ids: Iterable[int], sent_signal: signal.Signals) -> None:
    for process_group_id in process_group_ids:
        try:
            os.killpg(process_group_id, sent_signal)
        except (ProcessLookupError, PermissionError):
            pass


def _exit_code_from_wait_result(wait_result: int) -> int:
    return 128 - wait_result if wait_result < 0 else wait_result


def _first_failing_exit_code(exit_codes: list[int]) -> int:
    return next((exit_code for exit_code in exit_codes if exit_code != 0), exit_codes[0])
