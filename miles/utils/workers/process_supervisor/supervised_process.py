from __future__ import annotations

import ctypes
import functools
import os
import signal
import subprocess
import sys

SUBPROCESS_INDEX_ENV_VAR = "MILES_SUPERVISOR_SUBPROCESS_INDEX"

_LIBC_NAME = "libc.so.6"
_ORPHANED_BEFORE_EXEC_EXIT_CODE = 1
_PR_SET_PDEATHSIG = 1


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
            preexec_fn=functools.partial(die_with_supervisor, supervisor_pid=os.getpid()),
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


def die_with_supervisor(*, supervisor_pid: int) -> None:
    request_parent_death_signal()

    if os.getppid() != supervisor_pid:
        os._exit(_ORPHANED_BEFORE_EXEC_EXIT_CODE)


def request_parent_death_signal() -> None:
    if not sys.platform.startswith("linux"):
        return

    libc = ctypes.CDLL(_LIBC_NAME, use_errno=True)
    if libc.prctl(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0:
        error_number = ctypes.get_errno()
        raise OSError(error_number, os.strerror(error_number))


def _process_group_exists(process_group_id: int) -> bool:
    try:
        os.killpg(process_group_id, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
