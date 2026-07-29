from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from miles.utils.workers.process_supervisor.supervisor import ProcessSupervisor

GRACE_PERIOD_SECONDS = 5.0
_LIVE_CHILD_SOURCE = "import time\nwhile True: time.sleep(3600)"


def main() -> int:
    pid_path = Path(sys.argv[1])
    live_child = subprocess.Popen([sys.executable, "-c", _LIVE_CHILD_SOURCE], start_new_session=True)
    pid_path.write_text(str(live_child.pid))

    subprocess.Popen = _spawn_once_then_fail(live_child)
    supervisor = ProcessSupervisor(
        command=[sys.executable, "-c", "pass"],
        num_subprocesses=2,
        termination_grace_period_seconds=GRACE_PERIOD_SECONDS,
    )
    return supervisor.run()


def _spawn_once_then_fail(first_result: subprocess.Popen):
    spawned = 0

    def popen(*args, **kwargs) -> subprocess.Popen:
        nonlocal spawned
        spawned += 1
        if spawned > 1:
            raise OSError("cannot spawn")
        return first_result

    return popen


if __name__ == "__main__":
    sys.exit(main())
