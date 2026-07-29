from __future__ import annotations

import os
import signal
import subprocess

SUBPROCESS_INDEX_ENV_VAR = "MILES_SUPERVISOR_SUBPROCESS_INDEX"


class SupervisedProcess:
    def __init__(self, *, index: int, popen: subprocess.Popen) -> None:
        self.index = index
        self.popen = popen
        self._group_gone = False
        self._exit_code: int | None = None

    @classmethod
    def spawn(cls, *, command: list[str], index: int) -> SupervisedProcess:
        popen = subprocess.Popen(
            command,
            env={**os.environ, SUBPROCESS_INDEX_ENV_VAR: str(index)},
            start_new_session=True,
        )
        return cls(index=index, popen=popen)

    @property
    def pid(self) -> int:
        return self.popen.pid

    @property
    def is_running(self) -> bool:
        return self._exit_code is None

    def record_exit(self, exit_code: int) -> None:
        self._exit_code = exit_code
        self.popen.returncode = exit_code

    def signal_group(self, sent_signal: signal.Signals) -> None:
        if self._group_gone:
            return

        try:
            os.killpg(self.pid, sent_signal)
        except ProcessLookupError:
            self._group_gone = True
        except PermissionError:
            pass

    def group_exists(self) -> bool:
        if self._group_gone:
            return False

        if not _process_group_exists(self.pid):
            self._group_gone = True
        return not self._group_gone


def running_processes(processes: list[SupervisedProcess]) -> list[SupervisedProcess]:
    return [process for process in processes if process.is_running]


def find_running_process(processes: list[SupervisedProcess], *, pid: int) -> SupervisedProcess | None:
    return next((process for process in running_processes(processes) if process.pid == pid), None)


def any_group_alive(processes: list[SupervisedProcess]) -> bool:
    return any(process.group_exists() for process in processes)


def signal_all_groups(processes: list[SupervisedProcess], sent_signal: signal.Signals) -> None:
    for process in processes:
        process.signal_group(sent_signal)


def _process_group_exists(process_group_id: int) -> bool:
    try:
        os.killpg(process_group_id, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
