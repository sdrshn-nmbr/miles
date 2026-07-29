from __future__ import annotations

import ctypes
import os
import signal
import sys

_LIBC_NAME = "libc.so.6"
_ORPHANED_BEFORE_ARMING_EXIT_CODE = 1
_PR_SET_PDEATHSIG = 1


def die_with_parent(*, parent_pid: int) -> None:
    request_parent_death_signal()

    if os.getppid() != parent_pid:
        os._exit(_ORPHANED_BEFORE_ARMING_EXIT_CODE)


def request_parent_death_signal() -> None:
    if not sys.platform.startswith("linux"):
        return

    libc = ctypes.CDLL(_LIBC_NAME, use_errno=True)
    if libc.prctl(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0:
        error_number = ctypes.get_errno()
        raise OSError(error_number, os.strerror(error_number))
