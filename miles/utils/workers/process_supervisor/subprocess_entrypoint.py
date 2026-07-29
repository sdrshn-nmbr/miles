from __future__ import annotations

import os
import sys

from miles.utils.workers.process_supervisor.parent_death_signal import die_with_parent


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    supervisor_pid = int(argv[0])
    command = argv[1:]

    die_with_parent(parent_pid=supervisor_pid)

    try:
        os.execvp(command[0], command)
    except OSError as error:
        sys.exit(f"Cannot start the supervised command {command[0]!r}: {error}")


if __name__ == "__main__":
    main()
