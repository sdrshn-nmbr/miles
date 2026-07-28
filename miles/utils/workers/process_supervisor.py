from __future__ import annotations

import argparse
import contextlib
import logging
import math
import os
import select
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from types import FrameType
from typing import Any

logger = logging.getLogger(__name__)

SUBPROCESS_INDEX_ENV_VAR = "MILES_SUPERVISOR_SUBPROCESS_INDEX"

_DEFAULT_TERMINATION_GRACE_PERIOD_SECONDS = 30.0
_FORWARDED_SIGNALS = (signal.SIGTERM, signal.SIGINT)
_WAKEUP_SAFETY_INTERVAL_SECONDS = 60.0
_WAKEUP_READ_SIZE = 4096
_SPAWN_FAILURE_EXIT_CODE = 1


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

        self._live_children: dict[int, _Child] = {}
        self._child_process_group_ids: list[int] = []
        self._shutdown: _Shutdown | None = None

    def run(self) -> int:
        with _signal_channel((*_FORWARDED_SIGNALS, signal.SIGCHLD)) as channel:
            try:
                self._spawn_all()
                self._supervise(channel)
            finally:
                self._signal_child_process_groups(signal.SIGKILL)

        return 0 if self._shutdown is None else self._shutdown.exit_code

    def _spawn_all(self) -> None:
        for index in range(self._num_subprocesses):
            try:
                process = subprocess.Popen(
                    self._command,
                    env={**os.environ, SUBPROCESS_INDEX_ENV_VAR: str(index)},
                    start_new_session=True,
                )
            except OSError:
                logger.exception("Cannot spawn subprocess index=%s, shutting down the ones already spawned", index)
                self._shut_down_on_exit(exit_code=_SPAWN_FAILURE_EXIT_CODE)
                return

            logger.info("Spawned subprocess index=%s pid=%s", index, process.pid)
            self._live_children[process.pid] = _Child(index=index, process=process)
            self._child_process_group_ids.append(process.pid)

    def _supervise(self, channel: _SignalChannel) -> None:
        while self._live_children or self._descendants_still_within_grace_period():
            received_signals = channel.wait(self._wait_timeout())
            self._reap_exited_processes()
            self._handle_signals(received_signals)
            self._escalate_if_grace_period_expired()

    def _handle_signals(self, received_signals: list[int]) -> None:
        for signum in received_signals:
            if signum not in _FORWARDED_SIGNALS:
                continue

            logger.info("Received %s, forwarding it to every subprocess", signal.Signals(signum).name)
            self._shut_down_on_signal(signal.Signals(signum))

    def _wait_timeout(self) -> float:
        if self._shutdown is None or self._shutdown.sigkill_sent:
            return _WAKEUP_SAFETY_INTERVAL_SECONDS

        remaining_grace = max(0.0, self._shutdown.kill_deadline - time.monotonic())
        return min(_WAKEUP_SAFETY_INTERVAL_SECONDS, remaining_grace)

    def _reap_exited_processes(self) -> None:
        exit_codes: list[int] = []
        while True:
            try:
                pid, wait_status = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                break
            if pid == 0:
                break

            exit_code = _exit_code_from_wait_status(wait_status)
            child = self._live_children.pop(pid, None)
            if child is None:
                logger.info("Reaped orphan process pid=%s exit_code=%s", pid, exit_code)
                continue

            child.process.returncode = exit_code
            logger.warning("Subprocess index=%s pid=%s exited with %s", child.index, pid, exit_code)
            exit_codes.append(exit_code)

        if exit_codes:
            self._shut_down_on_exit(exit_code=_first_failing_exit_code(exit_codes))

    def _escalate_if_grace_period_expired(self) -> None:
        if self._shutdown is None or self._shutdown.sigkill_sent:
            return
        if time.monotonic() < self._shutdown.kill_deadline:
            return

        self._shutdown.sigkill_sent = True
        logger.warning("Grace period expired with %s subprocesses alive, sending SIGKILL", len(self._live_children))
        self._signal_child_process_groups(signal.SIGKILL)

    def _descendants_still_within_grace_period(self) -> bool:
        if self._shutdown is None or self._shutdown.sigkill_sent:
            return False

        self._child_process_group_ids = [
            group_id for group_id in self._child_process_group_ids if _process_group_exists(group_id)
        ]
        return bool(self._child_process_group_ids)

    def _shut_down_on_signal(self, received_signal: signal.Signals) -> None:
        self._start_shutdown(exit_code=128 + received_signal)
        self._signal_child_process_groups(received_signal)

    def _shut_down_on_exit(self, *, exit_code: int) -> None:
        if self._shutdown is not None:
            return

        self._start_shutdown(exit_code=exit_code)
        self._signal_child_process_groups(signal.SIGTERM)

    def _start_shutdown(self, *, exit_code: int) -> None:
        if self._shutdown is not None:
            return

        self._shutdown = _Shutdown(
            exit_code=exit_code,
            kill_deadline=time.monotonic() + self._termination_grace_period_seconds,
        )

    def _signal_child_process_groups(self, sent_signal: signal.Signals) -> None:
        surviving_group_ids = []
        for group_id in self._child_process_group_ids:
            try:
                os.killpg(group_id, sent_signal)
            except ProcessLookupError:
                continue
            except PermissionError:
                pass
            surviving_group_ids.append(group_id)

        self._child_process_group_ids = surviving_group_ids


def _exit_code_from_wait_status(wait_status: int) -> int:
    if os.WIFSIGNALED(wait_status):
        return 128 + os.WTERMSIG(wait_status)
    return os.WEXITSTATUS(wait_status)


def _first_failing_exit_code(exit_codes: list[int]) -> int:
    return next((exit_code for exit_code in exit_codes if exit_code != 0), exit_codes[0])


def _process_group_exists(process_group_id: int) -> bool:
    try:
        os.killpg(process_group_id, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@dataclass
class _Child:
    index: int
    process: subprocess.Popen


@dataclass
class _Shutdown:
    exit_code: int
    kill_deadline: float
    sigkill_sent: bool = False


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


if __name__ == "__main__":
    sys.exit(main())
