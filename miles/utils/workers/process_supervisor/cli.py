from __future__ import annotations

import argparse
import logging
import math
import sys

from miles.utils.workers.process_supervisor.supervised_process import SUBPROCESS_INDEX_ENV_VAR
from miles.utils.workers.process_supervisor.supervisor import (
    _DEFAULT_TERMINATION_GRACE_PERIOD_SECONDS,
    ProcessSupervisor,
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

    supervisor = ProcessSupervisor(
        command=command,
        num_subprocesses=args.num_subprocesses,
        termination_grace_period_seconds=args.termination_grace_period_seconds,
    )
    return supervisor.run()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m miles.utils.workers.process_supervisor",
        description=(
            "Run several copies of one command inside a single container and tie their lifetimes together. "
            f"Every copy runs in its own session and gets {SUBPROCESS_INDEX_ENV_VAR} set to its index. "
            "The first copy to exit takes down all the others, and the supervisor exits with its exit code. "
            "A copy that leaves its process group by calling setsid or setpgid will not be killed."
        ),
    )
    parser.add_argument("--num-subprocesses", type=int, required=True, help="How many copies of the command to run")
    parser.add_argument(
        "--termination-grace-period-seconds",
        type=float,
        default=_DEFAULT_TERMINATION_GRACE_PERIOD_SECONDS,
        help="How long subprocesses may take to exit after SIGTERM before they are SIGKILLed",
    )
    return parser
