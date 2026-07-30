from __future__ import annotations

import os
import sys

from miles.utils.workers.process_supervisor.parent_death_signal import die_with_parent

SIGNALS_TO_HANDLE_ENV_VAR = "TORCHELASTIC_SIGNALS_TO_HANDLE"
STASHED_SIGNALS_ENV_VAR = "MILES_SUPERVISOR_STASHED_SIGNALS_TO_HANDLE"


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    supervisor_pid = int(argv[0])
    command = argv[1:]

    die_with_parent(parent_pid=supervisor_pid)
    _restore_signals_environment()

    try:
        os.execvp(command[0], command)
    except OSError as error:
        sys.exit(f"Cannot start the supervised command {command[0]!r}: {error}")


def _restore_signals_environment() -> None:
    stashed = os.environ.pop(STASHED_SIGNALS_ENV_VAR, None)
    if stashed is None:
        return

    if stashed:
        os.environ[SIGNALS_TO_HANDLE_ENV_VAR] = stashed
    else:
        os.environ.pop(SIGNALS_TO_HANDLE_ENV_VAR, None)


if __name__ == "__main__":
    main()
