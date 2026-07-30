from __future__ import annotations

import logging
import os
import signal
import sys

from torch.distributed.elastic.multiprocessing import start_processes
from torch.distributed.elastic.multiprocessing.api import (
    LogsDest,
    LogsSpecs,
    RunProcsResult,
    SignalException,
    SubprocessContext,
)

import miles.utils.workers.process_supervisor.subprocess_entrypoint as subprocess_entrypoint

logger = logging.getLogger(__name__)

SUBPROCESS_INDEX_ENV_VAR = "MILES_SUPERVISOR_SUBPROCESS_INDEX"

_DEFAULT_TERMINATION_GRACE_PERIOD_SECONDS = 30.0
_FORWARDED_SIGNALS = (signal.SIGTERM, signal.SIGINT)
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
            for index, pid in context.pids().items():
                logger.info("Spawned subprocess index=%s pid=%s", index, pid)
            result = context.wait()
        except SignalException as received:
            logger.info("Received %s, forwarding it to every subprocess", received.sigval.name)
            context.close(death_sig=received.sigval, timeout=self._termination_grace_period_seconds)
            return 128 + received.sigval

        assert result is not None
        return _exit_code_from_result(result)

    def _spawn_all(self) -> SubprocessContext:
        stashed_signals = os.environ.get(subprocess_entrypoint.SIGNALS_TO_HANDLE_ENV_VAR, "")
        os.environ[subprocess_entrypoint.SIGNALS_TO_HANDLE_ENV_VAR] = ",".join(
            forwarded.name for forwarded in _FORWARDED_SIGNALS
        )

        indices = range(self._num_subprocesses)
        return start_processes(
            name=_SUPERVISED_SUBPROCESS_NAME,
            entrypoint=sys.executable,
            args={index: self._subprocess_args() for index in indices},
            envs={
                index: {
                    SUBPROCESS_INDEX_ENV_VAR: str(index),
                    subprocess_entrypoint.STASHED_SIGNALS_ENV_VAR: stashed_signals,
                }
                for index in indices
            },
            logs_specs=_InheritedLogsSpecs(),
        )

    def _subprocess_args(self) -> tuple[str, ...]:
        return ("-m", subprocess_entrypoint.__name__, str(os.getpid()), *self._command)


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


def _exit_code_from_result(result: RunProcsResult) -> int:
    if not result.is_failed():
        return 0

    for index, failure in sorted(result.failures.items()):
        logger.warning("Subprocess index=%s pid=%s exited with %s", index, failure.pid, failure.exitcode)

    first_failure = min(result.failures.values(), key=lambda failure: (failure.timestamp, failure.exitcode < 0))
    return _exit_code_from_wait_result(first_failure.exitcode)


def _exit_code_from_wait_result(wait_result: int) -> int:
    return 128 - wait_result if wait_result < 0 else wait_result
