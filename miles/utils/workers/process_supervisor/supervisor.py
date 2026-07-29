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
_FORWARDED_SIGNALS = (signal.SIGTERM, signal.SIGINT)
_INHERITED_STREAM = ""
_POLL_INTERVAL_SECONDS = 0.5
_SIGNALS_TO_HANDLE_ENV_VAR = "TORCHELASTIC_SIGNALS_TO_HANDLE"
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
            logger.info("Received %s, forwarding it to every subprocess", received.sigval.name)
            return self._shut_down(context, death_signal=received.sigval, exit_code=128 + received.sigval)

    def _spawn_all(self) -> SubprocessContext:
        os.environ[_SIGNALS_TO_HANDLE_ENV_VAR] = ",".join(forwarded.name for forwarded in _FORWARDED_SIGNALS)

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
                pids = context.pids()
                for index, exit_code in exit_codes.items():
                    logger.warning("Subprocess index=%s pid=%s exited with %s", index, pids[index], exit_code)

                first_failing = _first_failing_exit_code(list(exit_codes.values()))
                return self._shut_down(context, death_signal=signal.SIGTERM, exit_code=first_failing)

            time.sleep(_POLL_INTERVAL_SECONDS)

    def _shut_down(self, context: SubprocessContext, *, death_signal: signal.Signals, exit_code: int) -> int:
        process_group_ids = list(context.pids().values())
        kill_deadline = time.monotonic() + self._termination_grace_period_seconds

        while True:
            try:
                _signal_process_groups(process_group_ids, death_signal)
                _wait_for_process_groups_to_exit(process_group_ids, kill_deadline=kill_deadline)
                break
            except SignalException as received:
                logger.info("Received %s while shutting down, forwarding it too", received.sigval.name)
                death_signal = received.sigval

        still_alive = _live_process_group_ids(process_group_ids)
        if still_alive:
            logger.warning("Grace period expired with %s process groups alive, sending SIGKILL", len(still_alive))
            _signal_process_groups(still_alive, signal.SIGKILL)

        return exit_code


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


def _wait_for_process_groups_to_exit(process_group_ids: Iterable[int], *, kill_deadline: float) -> None:
    while time.monotonic() < kill_deadline:
        if not _live_process_group_ids(process_group_ids):
            return

        time.sleep(_POLL_INTERVAL_SECONDS)


def _live_process_group_ids(process_group_ids: Iterable[int]) -> list[int]:
    return [process_group_id for process_group_id in process_group_ids if _process_group_exists(process_group_id)]


def _process_group_exists(process_group_id: int) -> bool:
    try:
        os.killpg(process_group_id, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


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
