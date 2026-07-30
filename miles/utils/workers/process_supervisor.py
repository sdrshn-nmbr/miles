from __future__ import annotations

import argparse
import logging
import math
import sys

from miles.utils.workers.process_supervisor.supervisor import (
    _DEFAULT_TERMINATION_GRACE_PERIOD_SECONDS,
    SUBPROCESS_INDEX_ENV_VAR,
    supervise,
)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    parser = _build_parser()
    if "--" not in argv:
        parser.error("the supervised command must be given after '--'")

    separator_index = argv.index("--")
    args = parser.parse_args(argv[:separator_index])
    command = argv[separator_index + 1 :]
    if not command:
        parser.error("the supervised command after '--' must not be empty")
    if args.num_subprocesses < 1:
        parser.error("--num-subprocesses must be at least 1")
    if not math.isfinite(args.termination_grace_period_seconds) or args.termination_grace_period_seconds < 0:
        parser.error("--termination-grace-period-seconds must be finite and non-negative")

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [process_supervisor] %(levelname)s %(message)s",
    )

    return supervise(
        command=command,
        num_subprocesses=args.num_subprocesses,
        termination_grace_period_seconds=args.termination_grace_period_seconds,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m miles.utils.workers.process_supervisor",
        description=(
            "Run several copies of one command as the PID 1 of a container and tie their lifetimes together. "
            f"Every copy runs in its own session and gets {SUBPROCESS_INDEX_ENV_VAR} set to its index. "
            "The first copy to fail takes down all the others, and the supervisor exits with its exit code. "
            "When the supervisor itself dies, the container's PID namespace takes every remaining process with it."
        ),
    )
    parser.add_argument("--num-subprocesses", type=int, required=True, help="How many copies of the command to run")
    parser.add_argument(
        "--termination-grace-period-seconds",
        type=float,
        default=_DEFAULT_TERMINATION_GRACE_PERIOD_SECONDS,
        help="How long subprocesses may take to exit after a forwarded signal before they are SIGKILLed",
    )
    return parser
from __future__ import annotations

import logging
import os
import signal

from torch.distributed.elastic.multiprocessing import start_processes
from torch.distributed.elastic.multiprocessing.api import LogsDest, LogsSpecs, RunProcsResult, SignalException

logger = logging.getLogger(__name__)

SUBPROCESS_INDEX_ENV_VAR = "MILES_SUPERVISOR_SUBPROCESS_INDEX"

_DEFAULT_TERMINATION_GRACE_PERIOD_SECONDS = 30.0
_FORWARDED_SIGNALS = (signal.SIGTERM, signal.SIGINT)
_INHERITED_STREAM = ""
_SIGNALS_TO_HANDLE_ENV_VAR = "TORCHELASTIC_SIGNALS_TO_HANDLE"
_SUPERVISED_SUBPROCESS_NAME = "miles_supervised_subprocess"


def supervise(
    *,
    command: list[str],
    num_subprocesses: int,
    termination_grace_period_seconds: float = _DEFAULT_TERMINATION_GRACE_PERIOD_SECONDS,
) -> int:
    os.environ[_SIGNALS_TO_HANDLE_ENV_VAR] = ",".join(forwarded.name for forwarded in _FORWARDED_SIGNALS)

    indices = range(num_subprocesses)
    context = start_processes(
        name=_SUPERVISED_SUBPROCESS_NAME,
        entrypoint=command[0],
        args={index: tuple(command[1:]) for index in indices},
        envs={index: {SUBPROCESS_INDEX_ENV_VAR: str(index)} for index in indices},
        logs_specs=_InheritedLogsSpecs(),
    )

    try:
        for index, pid in context.pids().items():
            logger.info("Spawned subprocess index=%s pid=%s", index, pid)
        result = context.wait()
    except SignalException as received:
        logger.info("Received %s, forwarding it to every subprocess", received.sigval.name)
        context.close(death_sig=received.sigval, timeout=termination_grace_period_seconds)
        return 128 + received.sigval

    assert result is not None
    return _exit_code_from_result(result)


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
import sys

from miles.utils.workers.process_supervisor.cli import main

if __name__ == "__main__":
    sys.exit(main())
