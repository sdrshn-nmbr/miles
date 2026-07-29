from __future__ import annotations

import contextlib
import os
import select
import signal
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from types import FrameType
from typing import Any

_WAKEUP_READ_SIZE = 4096


@contextlib.contextmanager
def _signal_channel(signums: tuple[signal.Signals, ...]) -> Iterator[_SignalChannel]:
    previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, signums)
    try:
        installed = _install_signal_channel(signums)
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)

    try:
        yield installed.channel
    finally:
        installed.restore()


def _install_signal_channel(signums: tuple[signal.Signals, ...]) -> _InstalledSignalChannel:
    read_fd, write_fd = os.pipe()
    previous_wakeup_fd: int | None = None
    previous_handlers: dict[signal.Signals, Any] = {}

    def restore() -> None:
        for signum, previous_handler in previous_handlers.items():
            signal.signal(signum, previous_handler)
        if previous_wakeup_fd is not None:
            signal.set_wakeup_fd(previous_wakeup_fd)
        os.close(read_fd)
        os.close(write_fd)

    try:
        os.set_blocking(read_fd, False)
        os.set_blocking(write_fd, False)
        channel = _SignalChannel(read_fd)
        previous_wakeup_fd = signal.set_wakeup_fd(write_fd)
        for signum in signums:
            previous_handlers[signum] = signal.signal(signum, channel.note)
    except BaseException:
        restore()
        raise

    return _InstalledSignalChannel(channel=channel, restore=restore)


@dataclass
class _InstalledSignalChannel:
    channel: _SignalChannel
    restore: Callable[[], None]


class _SignalChannel:
    def __init__(self, read_fd: int) -> None:
        self._read_fd = read_fd
        self._received: list[int] = []

    def note(self, signum: int, frame: FrameType | None) -> None:
        self._received.append(signum)

    def wait(self, timeout: float) -> list[int]:
        select.select([self._read_fd], [], [], timeout)
        with contextlib.suppress(BlockingIOError):
            os.read(self._read_fd, _WAKEUP_READ_SIZE)

        received, self._received = self._received, []
        return received
